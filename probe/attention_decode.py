"""gfx936 fused decode attention for DeepSeek-V4 (T=1).

Replaces the DeepseekV4Attention.forward hot path for a single decode token:
  q_a_proj / q_b_proj / kv_proj / o_a_proj / o_b_proj -> custom BF16 GEMV kernels
  q_b_norm + RoPE(q) + kv_norm + RoPE(kv) -> one qkv_norm_rope kernel
  score + mask + sink softmax + out + conjugate RoPE -> one attention_decode kernel
Prefill (S>1) and unsupported shapes fall back to the original transformers path.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from hip_extension import load_extension


class AttentionDecode:
    def __init__(self):
        self.extension = load_extension(
            "pd_v4_attention_decode",
            "bindings_attn.hip",
            "v4_attention_decode.hip",
            "bf16_gemv.hip",
            "v4_compressor_decode.hip",
        )
        self.calls = 0
        self.layers = set()
        self.compressor_calls = 0
        self.compressor_layers = set()
        self._causal_cache = {}
        self._arange_cache = {}
        self._early_index_cache = {}

    @staticmethod
    def _linear_ready(linear, expected_rows=None, expected_cols=None):
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            return False
        w = linear.weight
        if w.ndim != 2 or w.dtype != torch.bfloat16 or not w.is_contiguous():
            return False
        if expected_rows is not None and w.shape[0] != expected_rows:
            return False
        if expected_cols is not None and w.shape[1] != expected_cols:
            return False
        return w.shape[1] % 8 == 0 and w.shape[1] <= 8192

    def _linear(self, linear, x):
        rows, cols = linear.weight.shape
        if not x.is_contiguous():
            x = x.contiguous()
        y = self.extension.gemv_bf16(linear.weight, x, rows, cols, 0)
        return y.reshape(*x.shape[:-1], rows)

    def _grouped_o_a(self, module, grouped):
        weight = module.o_a_proj.weight
        groups = int(module.config.o_groups)
        rows_per_group = weight.shape[0] // groups
        rows, cols = weight.shape
        if not grouped.is_contiguous():
            grouped = grouped.contiguous()
        y = self.extension.gemv_bf16(weight, grouped, rows, cols, rows_per_group)
        return y.reshape(*grouped.shape[:-1], rows_per_group)

    @staticmethod
    def _attn_buffers(module, device):
        bufs = module.__dict__.get("_fused_attn_bufs")
        if bufs is not None and bufs[0] == device:
            return bufs
        q_rows = module.q_a_proj.weight.shape[0]
        kv_rows = module.kv_proj.weight.shape[0]
        oa_rows = module.o_a_proj.weight.shape[0]
        ob_rows = module.o_b_proj.weight.shape[0]
        qkv_out = torch.empty(q_rows + kv_rows, dtype=torch.bfloat16, device=device)
        qb_out = torch.empty(module.q_b_proj.weight.shape[0], dtype=torch.bfloat16, device=device)
        q_norm = torch.empty((module.num_heads, module.head_dim), dtype=torch.bfloat16, device=device)
        kv_norm = torch.empty((1, 1, 1, module.head_dim), dtype=torch.bfloat16, device=device)
        attn_out = torch.empty(
            (1, 1, module.num_heads, module.head_dim), dtype=torch.bfloat16, device=device
        )
        oa_out = torch.empty(oa_rows, dtype=torch.bfloat16, device=device)
        ob_out = torch.empty(ob_rows, dtype=torch.bfloat16, device=device)
        bufs = (
            device, qkv_out, qkv_out[:q_rows], qkv_out[q_rows:], qb_out,
            q_norm, kv_norm, attn_out, oa_out, ob_out, ob_out.view(1, 1, -1),
        )
        module._fused_attn_bufs = bufs
        return bufs

    def _causal_threshold(self, module, position_ids):
        device = position_ids.device
        rate = int(module.compress_rate)
        cached = self._causal_cache.get(device)
        version = position_ids._version
        if (
            cached is not None
            and cached[0] is position_ids
            and cached[1] == version
            and cached[2] == rate
        ):
            return cached[3]
        threshold = (position_ids + 1) // rate
        self._causal_cache[device] = (position_ids, version, rate, threshold)
        return threshold

    def _entry_indices(self, device, length):
        cached = self._arange_cache.get(device)
        if cached is not None and cached[0] == length:
            return cached[1]
        indices = torch.arange(length, dtype=torch.long, device=device).view(1, 1, -1)
        self._arange_cache[device] = (length, indices)
        return indices

    @staticmethod
    def _cached_f32(module, attr, tensor):
        cached = getattr(module, attr, None)
        if cached is None:
            cached = tensor.detach().float().contiguous()
            setattr(module, attr, cached)
        return cached

    @staticmethod
    def _paired_weight(module, attr, first, second):
        weight = getattr(module, attr, None)
        if (
            weight is not None
            and weight.device == first.weight.device
            and weight.dtype == first.weight.dtype
        ):
            return weight
        if first.weight.shape[1] != second.weight.shape[1]:
            return None
        weight = torch.cat([first.weight, second.weight], dim=0).contiguous()
        setattr(module, attr, weight)
        return weight

    @staticmethod
    def _sliding_state(cache_layer, device):
        if cache_layer is None:
            return None
        if not getattr(cache_layer, "is_initialized", False):
            return None
        if getattr(cache_layer, "record_past", False):
            return None
        window = getattr(cache_layer, "sliding_window", None)
        if not isinstance(window, int) or window <= 1:
            return None
        keys = getattr(cache_layer, "keys", None)
        if (
            keys is None
            or keys.dim() != 4
            or keys.shape[0] != 1
            or keys.shape[1] != 1
            or keys.shape[3] != 512
            or keys.dtype != torch.bfloat16
            or keys.device != device
        ):
            return None
        state = cache_layer.__dict__.get("_fused_sliding_state")
        if (
            state is None
            or state["last_keys"] is not keys
            or state["window"] != window
            or state["buf"].device != device
        ):
            keep_len = min(int(keys.shape[2]), window - 1)
            cap = 2 * window
            buf = torch.empty((1, 1, cap, 512), dtype=torch.bfloat16, device=device)
            if keep_len > 0:
                src = keys if keys.shape[2] == keep_len else keys[:, :, -keep_len:, :]
                buf[:, :, :keep_len, :].copy_(src)
            state = {
                "buf": buf,
                "pos": keep_len,
                "last_keys": keys,
                "window": window,
                "cap": cap,
            }
            cache_layer._fused_sliding_state = state
        pos = state["pos"]
        if pos + 1 > state["cap"]:
            keep_len = window - 1
            buf = state["buf"]
            buf[:, :, :keep_len, :].copy_(buf[:, :, pos - keep_len:pos, :])
            pos = keep_len
            state["pos"] = pos
        return state, pos

    @staticmethod
    def _sliding_commit(cache_layer, state, pos):
        buf = state["buf"]
        new_pos = pos + 1
        state["pos"] = new_pos
        cache_layer.cumulative_length += 1
        window = state["window"]
        length = min(int(cache_layer.cumulative_length), window)
        full = buf[:, :, new_pos - length:new_pos, :]
        keep = full[:, :, -(window - 1):, :]
        cache_layer.keys = keep
        cache_layer.values = keep
        state["last_keys"] = keep
        return full

    def _decode_forward(self, module, hidden_states, position_embeddings, position_ids,
                        attention_mask, past_key_values=None, **kwargs):
        if (
            hidden_states.shape != (1, 1, 4096)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
        ):
            return None
        if module.training or kwargs.get("output_attentions", False):
            return None
        if past_key_values is None or not isinstance(position_embeddings, dict):
            return None
        static = module.__dict__.get("_fused_attn_static")
        if static is None:
            ok = (
                module.num_heads == 64 and module.head_dim == 512
                and abs(float(module.q_b_norm.eps) - float(module.kv_norm.variance_epsilon)) <= 1e-12
                and self._linear_ready(module.q_a_proj, 1024, 4096)
                and self._linear_ready(module.q_b_proj, 64 * 512, 1024)
                and self._linear_ready(module.kv_proj, 512, 4096)
                and self._linear_ready(module.o_a_proj, 8192, 4096)
                and self._linear_ready(module.o_b_proj, 4096, 8192)
                and module.o_a_proj.weight.shape[0] % module.config.o_groups == 0
            )
            static = (ok, int(module.config.o_groups), float(module.q_b_norm.eps),
                      float(module.scaling))
            module._fused_attn_static = static
        ok, o_groups, q_eps, scaling = static
        if not ok:
            return None
        if attention_mask is not None:
            if attention_mask.device != hidden_states.device:
                return None
            if attention_mask.dtype not in (torch.bfloat16, torch.float32):
                return None
        cos, sin = position_embeddings[module.rope_layer_type]
        if (
            cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16
            or cos.numel() != 32 or sin.numel() != 32
        ):
            return None
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if not cos.is_contiguous():
            cos = cos.contiguous()
        if not sin.is_contiguous():
            sin = sin.contiguous()
        device = hidden_states.device
        bufs = self._attn_buffers(module, device)
        paired = module.__dict__.get("_fused_q_a_kv_weight")
        if paired is None:
            paired = self._paired_weight(
                module, "_fused_q_a_kv_weight", module.q_a_proj, module.kv_proj
            )
        if paired is not None:
            self.extension.gemv_bf16(
                paired, hidden_states, paired.shape[0], paired.shape[1], 0, bufs[1]
            )
            q_a_out = bufs[2]
            kv_out = bufs[3]
        else:
            q_a_out = self._linear(module.q_a_proj, hidden_states)
            kv_out = self._linear(module.kv_proj, hidden_states)
        q_residual = module.q_a_norm(q_a_out)
        qb_weight = module.q_b_proj.weight
        q_raw = self.extension.gemv_bf16(
            qb_weight, q_residual, qb_weight.shape[0], 1024, 0, bufs[4]
        )
        kv_weight = self._cached_f32(module, "_fused_kv_norm_weight", module.kv_norm.weight)
        cache_layer = None
        if past_key_values is not None and hasattr(past_key_values, "layers"):
            try:
                cache_layer = past_key_values.layers[module.layer_idx]
            except (IndexError, TypeError, AttributeError):
                cache_layer = None
        fast = None
        if cache_layer is not None and not getattr(past_key_values, "offloading", False):
            fast = self._sliding_state(cache_layer, hidden_states.device)
        if fast is not None:
            state, pos = fast
            dest = state["buf"][:, :, pos:pos + 1, :]
            q, _ = self.extension.qkv_norm_rope(
                q_raw, kv_out, kv_weight, cos, sin, module.num_heads, q_eps,
                bufs[5], dest,
            )
            kv = self._sliding_commit(cache_layer, state, pos)
        else:
            q, kv_new = self.extension.qkv_norm_rope(
                q_raw, kv_out, kv_weight, cos, sin, module.num_heads, q_eps,
                bufs[5], bufs[6],
            )
            kv = past_key_values.update(kv_new, kv_new, module.layer_idx)[0]
        sliding_len = kv.shape[2]
        compressed_kv = None
        compressed_len = 0
        block_bias = None
        if module.compressor is not None:
            compressed_kv, block_bias = module.compressor(
                hidden_states, q_residual, position_ids, past_key_values, module.layer_idx
            )
            compressed_len = int(compressed_kv.shape[2])
        mask_ok = attention_mask is None or (
            isinstance(attention_mask, torch.Tensor)
            and attention_mask.numel() == sliding_len
        )
        use_split = mask_ok and (attention_mask is not None or block_bias is None)
        sinks = self._cached_f32(module, "_fused_sinks", module.sinks)
        if use_split:
            if attention_mask is not None and not attention_mask.is_contiguous():
                attention_mask = attention_mask.contiguous()
            if not kv.is_contiguous():
                kv = kv.contiguous()
            if compressed_len > 0:
                k2 = compressed_kv
                mask2 = block_bias
                if mask2 is not None and not mask2.is_contiguous():
                    mask2 = mask2.contiguous()
            else:
                k2 = None
                mask2 = None
            out = self.extension.attention_decode_split(
                q, kv, kv, attention_mask,
                k2, k2, mask2, sinks, cos, sin, True,
                module.num_heads, module.head_dim, sliding_len, compressed_len,
                scaling, bufs[7],
            )
        else:
            if compressed_kv is not None:
                kv = torch.cat([kv, compressed_kv], dim=2)
            if isinstance(attention_mask, torch.Tensor) and kv.shape[2] > attention_mask.shape[-1]:
                if block_bias is not None:
                    attention_mask = torch.cat(
                        [attention_mask, block_bias.to(attention_mask.dtype)], dim=-1
                    )
                else:
                    attention_mask = F.pad(
                        attention_mask, (0, kv.shape[2] - attention_mask.shape[-1]), value=0.0
                    )
            kv_len = kv.shape[2]
            if attention_mask is not None and attention_mask.numel() != kv_len:
                raise RuntimeError(
                    f"Attention decode mask length {attention_mask.numel()} != kv length {kv_len}"
                )
            if not kv.is_contiguous():
                kv = kv.contiguous()
            if attention_mask is not None and not attention_mask.is_contiguous():
                attention_mask = attention_mask.contiguous()
            out = self.extension.attention_decode(
                q, kv, kv, attention_mask,
                sinks, cos, sin, True,
                module.num_heads, module.head_dim, kv_len, scaling,
            )
        self.calls += 1
        self.layers.add(id(module))
        oa_weight = module.o_a_proj.weight
        grouped_out = self.extension.gemv_bf16(
            oa_weight, out, oa_weight.shape[0], 4096,
            oa_weight.shape[0] // o_groups, bufs[8],
        )
        ob_weight = module.o_b_proj.weight
        self.extension.gemv_bf16(
            ob_weight, grouped_out, ob_weight.shape[0], 8192, 0, bufs[9]
        )
        return bufs[10], None

    def _maybe_fused_linear(self, linear, x):
        """Run a bf16 nn.Linear via gemv_bf16 when it is a single-token GEMV."""
        if not x.is_cuda or x.dtype != torch.bfloat16 or not x.ndim:
            return None
        weight = linear.weight
        if weight.ndim != 2 or weight.shape[0] > 65536:
            return None
        if not self._linear_ready(linear):
            return None
        rows, cols = weight.shape
        if x.shape[-1] != cols or x.numel() != cols:
            return None
        return self._linear(linear, x)

    @staticmethod
    def _compressor_cache(module, hidden_states, past_key_values, layer_idx,
                          head_dim, compress_rate, extra_attrs=()):
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.dim() != 3
            or tuple(hidden_states.shape) != (1, 1, 4096)
        ):
            return None
        cached = module.__dict__.get("_fused_cache_entry")
        if (
            cached is not None
            and cached[0] is past_key_values
            and cached[1] == layer_idx
            and cached[2] == head_dim
            and cached[3] == compress_rate
        ):
            return cached[4]
        if past_key_values is None or not hasattr(past_key_values, "layers"):
            return None
        try:
            cache_layer = past_key_values.layers[layer_idx]
        except (IndexError, TypeError, AttributeError):
            return None
        if cache_layer is None or not hasattr(cache_layer, "store_compression_weights"):
            return None
        if getattr(module, "head_dim", None) != head_dim:
            return None
        if getattr(module, "compress_rate", None) != compress_rate:
            return None
        if not hasattr(module, "kv_norm") or not hasattr(module, "rotary_emb"):
            return None
        if not hasattr(module, "position_bias"):
            return None
        if module.position_bias.device != hidden_states.device:
            return None
        if module.position_bias.dtype not in (torch.float32, torch.bfloat16):
            return None
        if module.kv_norm.weight.numel() != head_dim:
            return None
        for attr in extra_attrs:
            if not hasattr(module, attr):
                return None
        module._fused_cache_entry = (
            past_key_values, layer_idx, head_dim, compress_rate, cache_layer
        )
        return cache_layer

    def _compress_entry(self, module, chunk_kv, chunk_gate, cache_layer,
                        first_window_position, overlap, name, hidden_states):
        rank = int(module.compress_rate)
        if chunk_kv.shape[1] != rank:
            raise RuntimeError(
                f"single-token decode expected one {rank}-token compressor window, "
                f"got {chunk_kv.shape[1]}"
            )
        kv4 = chunk_kv.contiguous().view(1, 1, rank, -1)
        gate4 = chunk_gate.contiguous().view(1, 1, rank, -1) + module.position_bias
        return self._compress_views(
            module, kv4, gate4, cache_layer, first_window_position, overlap, name, hidden_states
        )

    def _compress_combined(self, module, row_buf, channels, cache_layer,
                           first_window_position, overlap, name, hidden_states):
        rank = int(module.compress_rate)
        if row_buf.shape[1] != rank:
            raise RuntimeError(
                f"single-token decode expected one {rank}-token compressor window, "
                f"got {row_buf.shape[1]}"
            )
        kv4 = row_buf[:, :, :channels].contiguous().view(1, 1, rank, channels)
        gate4 = (row_buf[:, :, channels:] + module.position_bias).view(1, 1, rank, channels)
        return self._compress_views(
            module, kv4, gate4, cache_layer, first_window_position, overlap, name, hidden_states
        )

    def _compress_views(self, module, kv4, gate4, cache_layer,
                        first_window_position, overlap, name, hidden_states):
        head_dim = int(module.head_dim)
        if overlap:
            prior_kv, prior_gate = cache_layer.update_overlap_state(name, kv4, gate4, head_dim)
            if prior_kv is not None:
                if not prior_kv.is_contiguous():
                    prior_kv = prior_kv.contiguous()
                if prior_gate.dtype != gate4.dtype:
                    prior_gate = prior_gate.to(gate4.dtype)
                if not prior_gate.is_contiguous():
                    prior_gate = prior_gate.contiguous()
            stride = 2 * head_dim
            col_offset = head_dim
        else:
            prior_kv = None
            prior_gate = None
            stride = head_dim
            col_offset = 0

        positions = torch.full(
            (1, 1), int(first_window_position), dtype=torch.long, device=hidden_states.device
        )
        cos, sin = module.rotary_emb(
            hidden_states, position_ids=positions, layer_type=module.rope_layer_type
        )
        if cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
            raise RuntimeError("compressor rotary must be bf16 for the fused decode kernel")
        if cos.numel() != 32 or sin.numel() != 32:
            raise RuntimeError(f"unexpected compressor rotary dim: {cos.numel()}")
        if not cos.is_contiguous():
            cos = cos.contiguous()
        if not sin.is_contiguous():
            sin = sin.contiguous()
        norm_weight = self._cached_f32(module, "_fused_compressor_norm_weight", module.kv_norm.weight)
        eps = float(module.kv_norm.variance_epsilon)
        compressed = self.extension.compress_window(
            kv4, gate4,
            prior_kv, prior_gate,
            norm_weight,
            cos, sin,
            int(module.compress_rate), head_dim, 1 if overlap else 0,
            stride, col_offset, stride, col_offset, eps,
        )
        self.compressor_calls += 1
        self.compressor_layers.add(id(module))
        return compressed

    def _decode_compressed_kv(self, module, hidden_states, past_key_values, layer_idx, *,
                              head_dim, compress_rate, overlap, name="compressor", extra_attrs=()):
        cache_layer = self._compressor_cache(
            module, hidden_states, past_key_values, layer_idx, head_dim, compress_rate, extra_attrs,
        )
        if cache_layer is None or (overlap and not hasattr(cache_layer, "update_overlap_state")):
            return None

        channels = 2 * head_dim if overlap else head_dim
        cols = hidden_states.shape[-1]
        paired_ok = module.__dict__.get("_fused_comp_pair_ok")
        if paired_ok is None:
            paired_ok = (
                self._linear_ready(module.kv_proj, channels, cols)
                and self._linear_ready(module.gate_proj, channels, cols)
                and module.kv_proj.weight.shape == module.gate_proj.weight.shape
            )
            module._fused_comp_pair_ok = paired_ok
        paired = None
        if paired_ok:
            paired = module.__dict__.get("_fused_kv_gate_weight")
            if paired is None:
                paired = self._paired_weight(
                    module, "_fused_kv_gate_weight", module.kv_proj, module.gate_proj
                )
        if paired is not None and getattr(cache_layer, "_fused_row_api", False):
            if not hidden_states.is_contiguous():
                hidden_input = hidden_states.contiguous()
            else:
                hidden_input = hidden_states
            row_out = cache_layer._fused_row_slot(
                name, channels, torch.bfloat16, hidden_states.device
            )
            self.extension.gemv_bf16(
                paired, hidden_input, paired.shape[0], paired.shape[1], 0, row_out
            )
            row_buf, first_window_position, full = cache_layer._fused_row_commit(name, channels)
            if full:
                compressed = self._compress_combined(
                    module, row_buf, channels, cache_layer, first_window_position,
                    overlap, name, hidden_states,
                )
            else:
                empty = module.__dict__.get("_fused_empty_compressed")
                if (
                    empty is None
                    or empty.device != hidden_states.device
                    or empty.dtype != torch.bfloat16
                    or empty.shape[-1] != head_dim
                ):
                    empty = torch.zeros(
                        (1, 0, head_dim), dtype=torch.bfloat16, device=hidden_states.device
                    )
                    module._fused_empty_compressed = empty
                compressed = empty
            return cache_layer.update_compressor_states(name, compressed)

        if paired is not None:
            if not hidden_states.is_contiguous():
                hidden_input = hidden_states.contiguous()
            else:
                hidden_input = hidden_states
            device = hidden_states.device
            bufs = module.__dict__.get("_fused_comp_bufs")
            if (
                bufs is None
                or bufs[0].device != device
                or bufs[0].numel() != 2 * channels
            ):
                y = torch.empty(2 * channels, dtype=torch.bfloat16, device=device)
                bufs = (y, y[:channels], y[channels:])
                module._fused_comp_bufs = bufs
            self.extension.gemv_bf16(
                paired, hidden_input, paired.shape[0], paired.shape[1], 0, bufs[0]
            )
            kv = bufs[1]
            gate = bufs[2]
        else:
            kv = module.kv_proj(hidden_states)
            gate = module.gate_proj(hidden_states)
        if kv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
            return None
        if kv.numel() != channels or gate.numel() != channels:
            return None

        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(name, kv, gate)
        if chunk_kv.shape[1] > 0:
            compressed = self._compress_entry(
                module, chunk_kv, chunk_gate, cache_layer, first_window_position,
                overlap, name, hidden_states,
            )
        else:
            empty = module.__dict__.get("_fused_empty_compressed")
            if (
                empty is None
                or empty.device != kv.device
                or empty.dtype != kv.dtype
                or empty.shape[-1] != head_dim
            ):
                empty = kv.new_zeros((1, 0, head_dim))
                module._fused_empty_compressed = empty
            compressed = empty
        return cache_layer.update_compressor_states(name, compressed)

    def _hca_decode_forward(self, module, hidden_states, q_residual, position_ids,
                            past_key_values, layer_idx):
        compressed = self._decode_compressed_kv(
            module, hidden_states, past_key_values, layer_idx,
            head_dim=512, compress_rate=128, overlap=False,
        )
        if compressed is None:
            return None
        return compressed.unsqueeze(1), None

    def _csa_decode_forward(self, module, hidden_states, q_residual, position_ids,
                            past_key_values, layer_idx):
        compressed = self._decode_compressed_kv(
            module, hidden_states, past_key_values, layer_idx,
            head_dim=512, compress_rate=4, overlap=True, extra_attrs=("indexer",),
        )
        if compressed is None:
            return None
        compressed_kv = compressed.unsqueeze(1)
        top_k_indices = module.indexer(
            hidden_states, q_residual, position_ids, past_key_values, layer_idx
        )
        compressed_len = compressed_kv.shape[2]
        cached = self._early_index_cache.get(hidden_states.device)
        if (
            cached is not None
            and cached[0] is position_ids
            and cached[1] == position_ids._version
            and cached[2] == compressed_len
        ):
            return compressed_kv, cached[4]
        valid = top_k_indices >= 0
        safe_indices = torch.where(
            valid, top_k_indices, torch.full_like(top_k_indices, compressed_len)
        )
        block_bias = compressed_kv.new_full((1, 1, 1, compressed_len + 1), float("-inf"))
        block_bias.scatter_(-1, safe_indices.unsqueeze(1), 0.0)
        return compressed_kv, block_bias[..., :compressed_len]

    def _indexer_decode_forward(self, module, hidden_states, q_residual, position_ids,
                                past_key_values, layer_idx):
        compressed_kv = self._decode_compressed_kv(
            module, hidden_states, past_key_values, layer_idx,
            head_dim=128, compress_rate=4, overlap=True, name="indexer",
            extra_attrs=("index_topk", "scorer", "q_b_proj", "rope_layer_type"),
        )
        if compressed_kv is None:
            return None
        compressed_len = compressed_kv.shape[1]
        device = hidden_states.device
        threshold = self._causal_threshold(module, position_ids)
        version = position_ids._version
        top_k = int(module.index_topk)
        if compressed_len <= top_k:
            cached = self._early_index_cache.get(device)
            if (
                cached is not None
                and cached[0] is position_ids
                and cached[1] == version
                and cached[2] == compressed_len
            ):
                return cached[3]
            entry_indices = self._entry_indices(device, compressed_len)
            future_mask = entry_indices >= threshold.unsqueeze(-1)
            indices = entry_indices.masked_fill(future_mask, -1)
            block_bias = torch.zeros(
                (1, 1, 1, compressed_len), dtype=compressed_kv.dtype, device=device
            )
            block_bias.masked_fill_(future_mask.unsqueeze(1), float("-inf"))
            self._early_index_cache[device] = (
                position_ids, version, compressed_len, indices, block_bias
            )
            return indices

        entry_indices = self._entry_indices(device, compressed_len)
        future_mask = entry_indices >= threshold.unsqueeze(-1)
        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling
        cos_q, sin_q = module.rotary_emb(
            hidden_states, position_ids=position_ids, layer_type=module.rope_layer_type
        )
        q = module.q_b_proj(q_residual).view(1, 1, -1, module.head_dim).transpose(1, 2)
        q = modeling.apply_rotary_pos_emb(q, cos_q, sin_q).transpose(1, 2)
        index_scores = module.scorer(q, compressed_kv, hidden_states)
        index_scores = index_scores.masked_fill(future_mask, float("-inf"))
        top_k_indices = index_scores.topk(top_k, dim=-1).indices
        return top_k_indices.masked_fill(top_k_indices >= threshold.unsqueeze(-1), -1)

    @contextmanager
    def enabled(self):
        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling

        attention_cls = modeling.DeepseekV4Attention
        original_forward = attention_cls.forward
        original_linear_forward = torch.nn.Linear.forward

        def fused_attention_forward(self_module, hidden_states, position_embeddings,
                                    position_ids, attention_mask, past_key_values=None, **kwargs):
            result = self._decode_forward(
                self_module, hidden_states, position_embeddings, position_ids,
                attention_mask, past_key_values, **kwargs
            )
            if result is not None:
                return result
            return original_forward(
                self_module, hidden_states, position_embeddings, position_ids,
                attention_mask, past_key_values=past_key_values, **kwargs
            )

        def fused_linear_forward(linear, x):
            result = self._maybe_fused_linear(linear, x)
            if result is not None:
                return result
            return original_linear_forward(linear, x)

        attention_cls.forward = fused_attention_forward
        torch.nn.Linear.forward = fused_linear_forward

        compressor_wrappers = []
        for cls_name, handler in (
            ("DeepseekV4HCACompressor", self._hca_decode_forward),
            ("DeepseekV4CSACompressor", self._csa_decode_forward),
            ("DeepseekV4Indexer", self._indexer_decode_forward),
        ):
            cls = getattr(modeling, cls_name, None)
            if cls is None:
                continue
            orig = cls.forward

            def make_wrapper(original, handler_fn):
                def wrapper(module, hidden_states, q_residual, position_ids,
                            past_key_values, layer_idx):
                    result = handler_fn(
                        module, hidden_states, q_residual, position_ids,
                        past_key_values, layer_idx,
                    )
                    if result is not None:
                        return result
                    return original(
                        module, hidden_states, q_residual, position_ids,
                        past_key_values, layer_idx,
                    )

                return wrapper

            cls.forward = make_wrapper(orig, handler)
            compressor_wrappers.append((cls, orig))

        cache_cls = modeling.DeepseekV4HCACache
        original_store = cache_cls.store_compression_weights
        original_update = cache_cls.update_compressor_states
        original_reset = cache_cls.reset

        def static_store(cache_layer, name, kv, gate):
            if not (
                kv.dim() == 1
                or (kv.dim() == 3 and kv.shape[0] == 1 and kv.shape[1] == 1)
            ) or not (
                gate.dim() == 1
                or (gate.dim() == 3 and gate.shape[0] == 1 and gate.shape[1] == 1)
            ):
                return original_store(cache_layer, name, kv, gate)
            rate = int(cache_layer.compress_rate)
            state = cache_layer.__dict__.get("_fused_buffers")
            if state is None:
                state = {}
                cache_layer._fused_buffers = state
            info = state.get(name)
            buffered_kv = cache_layer.buffer_kv.get(name)
            buffered_gate = cache_layer.buffer_gate.get(name)
            if info is not None:
                count = info["count"]
                if (
                    info["kv"].device != kv.device
                    or info["kv"].shape[-1] != kv.numel()
                    or info["gate"].shape[-1] != gate.numel()
                    or info["kv"].dtype != kv.dtype
                    or info["gate"].dtype != gate.dtype
                    or info["kv"].shape[1] != rate
                ):
                    info = None
                elif buffered_kv is None or buffered_kv.shape[1] != count:
                    info = None
                elif count > 0 and buffered_kv.data_ptr() != info["kv"][:, :count].data_ptr():
                    info = None
                elif count > 0 and (
                    buffered_gate is None
                    or buffered_gate.data_ptr() != info["gate"][:, :count].data_ptr()
                ):
                    info = None
            if info is None:
                buf_kv = torch.empty(
                    (1, rate, kv.numel()), dtype=kv.dtype, device=kv.device
                )
                buf_gate = torch.empty(
                    (1, rate, gate.numel()), dtype=gate.dtype, device=gate.device
                )
                count = 0
                if buffered_kv is not None and buffered_kv.shape[1] > 0:
                    count = int(buffered_kv.shape[1])
                    buf_kv[:, :count].copy_(buffered_kv)
                    buf_gate[:, :count].copy_(buffered_gate)
                info = {
                    "kv": buf_kv,
                    "gate": buf_gate,
                    "count": count,
                    "empty_kv": buf_kv[:, :0],
                    "empty_gate": buf_gate[:, :0],
                }
                state[name] = info
            count = info["count"]
            first_window_position = int(cache_layer.entry_count[name]) * rate
            if count + 1 >= rate:
                info["kv"][:, count:count + 1].copy_(kv)
                info["gate"][:, count:count + 1].copy_(gate)
                info["count"] = 0
                cache_layer.buffer_kv[name] = info["empty_kv"]
                cache_layer.buffer_gate[name] = info["empty_gate"]
                return info["kv"], info["gate"], first_window_position
            info["kv"][:, count:count + 1].copy_(kv)
            info["gate"][:, count:count + 1].copy_(gate)
            count += 1
            info["count"] = count
            view_kv = info["kv"][:, :count]
            view_gate = info["gate"][:, :count]
            cache_layer.buffer_kv[name] = view_kv
            cache_layer.buffer_gate[name] = view_gate
            return info["empty_kv"], info["empty_gate"], first_window_position

        def static_update(cache_layer, name, compressed):
            if compressed.shape[1] == 0:
                existing = cache_layer.compressed_kv.get(name)
                if existing is None:
                    cache_layer.compressed_kv[name] = compressed
                    return compressed
                return existing
            if not (
                compressed.dim() == 3 and compressed.shape[0] == 1
                and compressed.shape[1] == 1
            ):
                return original_update(cache_layer, name, compressed)
            device = compressed.device
            state = cache_layer.__dict__.get("_fused_compressed")
            if state is None:
                state = {}
                cache_layer._fused_compressed = state
            info = state.get(name)
            existing = cache_layer.compressed_kv.get(name)
            existing_len = 0 if existing is None else int(existing.shape[1])
            if info is not None:
                if (
                    info["buf"].device != device
                    or info["buf"].shape[-1] != compressed.shape[-1]
                    or info["buf"].dtype != compressed.dtype
                    or info["count"] != existing_len
                ):
                    info = None
                elif existing is not None and existing_len > 0 and (
                    existing.data_ptr() != info["buf"].data_ptr()
                ):
                    info = None
            if info is None:
                old = existing if existing is not None and existing_len > 0 else None
                capacity = max(8, existing_len + 1)
                if existing_len > 0:
                    capacity = max(capacity, existing_len * 2)
                buf = torch.empty(
                    (1, capacity, compressed.shape[-1]),
                    dtype=compressed.dtype, device=device,
                )
                if old is not None:
                    if not old.is_contiguous():
                        old = old.contiguous()
                    buf[:, :existing_len].copy_(old)
                info = {"buf": buf, "count": existing_len}
                state[name] = info
            if info["count"] >= info["buf"].shape[1]:
                capacity = max(info["count"] + 1, info["buf"].shape[1] * 2)
                buf = torch.empty(
                    (1, capacity, compressed.shape[-1]),
                    dtype=compressed.dtype, device=device,
                )
                buf[:, :info["count"]].copy_(info["buf"][:, :info["count"]])
                info["buf"] = buf
            pos = info["count"]
            info["buf"][:, pos:pos + 1].copy_(compressed)
            info["count"] = pos + 1
            cache_layer.entry_count[name] += 1
            view = info["buf"][:, :info["count"]]
            cache_layer.compressed_kv[name] = view
            return view

        def static_reset(cache_layer):
            original_reset(cache_layer)
            cache_layer.__dict__.pop("_fused_buffers", None)
            cache_layer.__dict__.pop("_fused_compressed", None)
            cache_layer.__dict__.pop("_fused_row_buffers", None)

        def row_slot(cache_layer, name, channels, dtype, device):
            rate = int(cache_layer.compress_rate)
            state = cache_layer.__dict__.get("_fused_row_buffers")
            if state is None:
                state = {}
                cache_layer._fused_row_buffers = state
            info = state.get(name)
            buffered_kv = cache_layer.buffer_kv.get(name)
            buffered_gate = cache_layer.buffer_gate.get(name)
            if info is not None:
                count = info["count"]
                if (
                    info["row_buf"].device != device
                    or info["row_buf"].shape[1] != rate
                    or info["row_buf"].shape[2] != 2 * channels
                    or info["row_buf"].dtype != dtype
                ):
                    info = None
                elif buffered_kv is None or buffered_kv.shape[1] != count:
                    info = None
                elif count > 0 and (
                    buffered_gate is None
                    or buffered_kv.data_ptr() != info["row_buf"].data_ptr()
                    or buffered_gate.data_ptr()
                    != info["row_buf"].data_ptr() + channels * info["row_buf"].element_size()
                ):
                    info = None
            if info is None:
                row_buf = torch.empty((1, rate, 2 * channels), dtype=dtype, device=device)
                count = 0
                if buffered_kv is not None and buffered_kv.shape[1] > 0:
                    count = int(buffered_kv.shape[1])
                    row_buf[:, :count, :channels].copy_(buffered_kv)
                    row_buf[:, :count, channels:].copy_(buffered_gate)
                info = {
                    "row_buf": row_buf,
                    "count": count,
                    "rows": [row_buf[0, index] for index in range(rate)],
                }
                state[name] = info
            return info["rows"][info["count"]]

        def row_commit(cache_layer, name, channels):
            state = cache_layer.__dict__["_fused_row_buffers"]
            info = state[name]
            row_buf = info["row_buf"]
            rate = row_buf.shape[1]
            first_window_position = int(cache_layer.entry_count[name]) * rate
            count = info["count"]
            if count + 1 >= rate:
                info["count"] = 0
                cache_layer.buffer_kv[name] = row_buf[:, :0, :channels]
                cache_layer.buffer_gate[name] = row_buf[:, :0, channels:]
                return row_buf, first_window_position, True
            count += 1
            info["count"] = count
            cache_layer.buffer_kv[name] = row_buf[:, :count, :channels]
            cache_layer.buffer_gate[name] = row_buf[:, :count, channels:]
            return None, first_window_position, False

        cache_cls.store_compression_weights = static_store
        cache_cls.update_compressor_states = static_update
        cache_cls.reset = static_reset
        cache_cls._fused_row_api = True
        cache_cls._fused_row_slot = row_slot
        cache_cls._fused_row_commit = row_commit

        try:
            yield
        finally:
            attention_cls.forward = original_forward
            torch.nn.Linear.forward = original_linear_forward
            cache_cls.store_compression_weights = original_store
            cache_cls.update_compressor_states = original_update
            cache_cls.reset = original_reset
            del cache_cls._fused_row_api
            del cache_cls._fused_row_slot
            del cache_cls._fused_row_commit
            for cls, orig in compressor_wrappers:
                cls.forward = orig
