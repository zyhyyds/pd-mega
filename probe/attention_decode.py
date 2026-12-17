"""gfx936 fused decode attention for DeepSeek-V4 (T=1).

Replaces the DeepseekV4Attention.forward hot path for a single decode token:
  q_a_proj / q_b_proj / kv_proj / o_a_proj / o_b_proj -> custom BF16 GEMV kernels
  q_b_norm + RoPE(q) + kv_norm + RoPE(kv) -> one qkv_norm_rope kernel
  score + mask + sink softmax + out + conjugate RoPE -> one attention_decode kernel
Prefill (S>1) and unsupported shapes fall back to the original transformers path.
"""

from contextlib import contextmanager

import torch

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
        self._original_forward = None

    @staticmethod
    def _linear_ready(linear, expected_rows=None, expected_cols=None):
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            return False
        w = linear.weight
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            return False
        if expected_rows is not None and w.shape[0] != expected_rows:
            return False
        if expected_cols is not None and w.shape[1] != expected_cols:
            return False
        return w.shape[1] % 8 == 0 and w.shape[1] <= 8192

    def _linear(self, linear, x):
        rows, cols = linear.weight.shape
        flat = x.contiguous().reshape(-1)
        y = self.extension.gemv_bf16(linear.weight, flat, rows, cols, 0)
        return y.reshape(*x.shape[:-1], rows)

    def _grouped_o_a(self, module, grouped):
        weight = module.o_a_proj.weight
        groups = int(module.config.o_groups)
        rows_per_group = weight.shape[0] // groups
        rows, cols = weight.shape
        flat = grouped.contiguous().reshape(-1)
        y = self.extension.gemv_bf16(weight, flat, rows, cols, rows_per_group)
        return y.reshape(*grouped.shape[:-1], rows_per_group)

    def _decode_forward(self, module, hidden_states, position_embeddings, position_ids,
                        attention_mask, past_key_values=None, **kwargs):
        import torch.nn.functional as F

        if hidden_states.shape[0] != 1 or hidden_states.shape[1] != 1:
            return None
        if module.training or kwargs.get("output_attentions", False):
            return None
        if past_key_values is None:
            return None
        if not isinstance(position_embeddings, dict):
            return None
        if module.num_heads != 64 or module.head_dim != 512:
            return None
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
            return None
        if hidden_states.shape[-1] != 4096:
            return None
        if attention_mask is not None:
            if attention_mask.device != hidden_states.device:
                return None
            if attention_mask.dtype not in (torch.bfloat16, torch.float32):
                return None
        if abs(float(module.q_b_norm.eps) - float(module.kv_norm.variance_epsilon)) > 1e-12:
            return None
        if not (
            self._linear_ready(module.q_a_proj, 1024, 4096)
            and self._linear_ready(module.q_b_proj, 64 * 512, 1024)
            and self._linear_ready(module.kv_proj, 512, 4096)
            and self._linear_ready(module.o_a_proj, 8192, 4096)
            and self._linear_ready(module.o_b_proj, 4096, 8192)
            and module.o_a_proj.weight.shape[0] % module.config.o_groups == 0
        ):
            return None

        cos, sin = position_embeddings[module.rope_layer_type]
        if cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
            return None
        if cos.numel() != 32 or sin.numel() != 32:
            return None
        cos_flat = cos.contiguous().reshape(32)
        sin_flat = sin.contiguous().reshape(32)

        input_shape = hidden_states.shape[:-1]
        q_residual = module.q_a_norm(self._linear(module.q_a_proj, hidden_states))
        q_raw = self._linear(module.q_b_proj, q_residual).reshape(module.num_heads, module.head_dim)
        kv_raw = self._linear(module.kv_proj, hidden_states).reshape(module.head_dim)
        kv_weight = module.kv_norm.weight.float().contiguous()
        q, kv_new = self.extension.qkv_norm_rope(
            q_raw.contiguous(), kv_raw.contiguous(), kv_weight,
            cos_flat, sin_flat, module.num_heads, float(module.q_b_norm.eps),
        )
        q = q.reshape(1, module.num_heads, 1, module.head_dim)
        kv_new = kv_new.reshape(1, 1, 1, module.head_dim)
        kv = past_key_values.update(kv_new, kv_new, module.layer_idx)[0]

        block_bias = None
        if module.compressor is not None:
            compressed_kv, block_bias = module.compressor(
                hidden_states, q_residual, position_ids, past_key_values, module.layer_idx
            )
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

        sinks = module.sinks.detach().float().contiguous()
        q_kernel = q.reshape(module.num_heads, module.head_dim).contiguous()
        kv_kernel = kv.reshape(kv_len, module.head_dim).contiguous()
        out = self.extension.attention_decode(
            q_kernel, kv_kernel, kv_kernel,
            attention_mask.contiguous().reshape(kv_len) if attention_mask is not None else None,
            sinks, cos_flat, sin_flat, True,
            module.num_heads, module.head_dim, kv_len, float(module.scaling),
        )
        self.calls += 1
        self.layers.add(id(module))

        o_groups = int(module.config.o_groups)
        grouped = out.reshape(*input_shape, o_groups, -1)
        grouped = self._grouped_o_a(module, grouped).flatten(2)
        output = self._linear(module.o_b_proj, grouped)
        return output.reshape(*input_shape, -1), None

    def _maybe_fused_linear(self, linear, x):
        """Run a bf16 nn.Linear via gemv_bf16 when it is a single-token GEMV."""
        weight = linear.weight
        if (
            linear.bias is not None
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.dim() != 2
        ):
            return None
        rows, cols = weight.shape
        if (
            x.shape[-1] != cols
            or x.numel() != cols
            or rows > 65536
            or cols % 8 != 0
            or cols > 8192
        ):
            return None
        y = self.extension.gemv_bf16(weight, x.contiguous().reshape(-1), rows, cols, 0)
        return y.reshape(*x.shape[:-1], rows)

    # ------------------------------------------------------------------
    # Compressor / Indexer decode fast path (T=1)
    # ------------------------------------------------------------------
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
        return cache_layer

    def _compress_entry(self, module, chunk_kv, chunk_gate, cache_layer,
                        first_window_position, overlap, name, hidden_states):
        rank = int(module.compress_rate)
        head_dim = int(module.head_dim)
        if chunk_kv.shape[1] != rank:
            raise RuntimeError(
                f"single-token decode expected one {rank}-token compressor window, "
                f"got {chunk_kv.shape[1]}"
            )
        kv4 = chunk_kv.contiguous().view(1, 1, rank, -1)
        gate4 = (chunk_gate.contiguous().view(1, 1, rank, -1) + module.position_bias)
        gate4 = gate4.contiguous()
        if overlap:
            if not hasattr(cache_layer, "update_overlap_state"):
                raise RuntimeError("overlap compressor requires CSA cache layer")
            prior_kv, prior_gate = cache_layer.update_overlap_state(name, kv4, gate4, head_dim)
            if prior_kv is not None:
                prior_kv = prior_kv.contiguous()
                prior_gate = prior_gate.to(gate4.dtype).contiguous()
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
        norm_weight = module.kv_norm.weight.detach().float().contiguous()
        eps = float(module.kv_norm.variance_epsilon)
        compressed = self.extension.compress_window(
            kv4, gate4,
            prior_kv, prior_gate,
            norm_weight,
            cos.contiguous().reshape(-1), sin.contiguous().reshape(-1),
            rank, head_dim, 1 if overlap else 0,
            stride, col_offset, stride, col_offset, eps,
        )
        self.compressor_calls += 1
        self.compressor_layers.add(id(module))
        return compressed

    def _hca_decode_forward(self, module, hidden_states, q_residual, position_ids,
                            past_key_values, layer_idx):
        cache_layer = self._compressor_cache(
            module, hidden_states, past_key_values, layer_idx, 512, 128
        )
        if cache_layer is None:
            return None
        kv = module.kv_proj(hidden_states)
        gate = module.gate_proj(hidden_states)
        if kv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
            return None
        if kv.shape[-1] != 512 or gate.shape[-1] != 512:
            return None

        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "compressor", kv, gate
        )
        if chunk_kv.shape[1] > 0:
            compressed = self._compress_entry(
                module, chunk_kv, chunk_gate, cache_layer,
                first_window_position, overlap=False, name="compressor",
                hidden_states=hidden_states,
            )
        else:
            compressed = chunk_kv.new_zeros((1, 0, 512))
        compressed = cache_layer.update_compressor_states("compressor", compressed)
        compressed_kv = compressed.unsqueeze(1)
        return compressed_kv, None

    def _csa_decode_forward(self, module, hidden_states, q_residual, position_ids,
                            past_key_values, layer_idx):
        cache_layer = self._compressor_cache(
            module, hidden_states, past_key_values, layer_idx, 512, 4,
            extra_attrs=("indexer",),
        )
        if cache_layer is None or not hasattr(cache_layer, "update_overlap_state"):
            return None
        kv = module.kv_proj(hidden_states)
        gate = module.gate_proj(hidden_states)
        if kv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
            return None
        if kv.shape[-1] != 1024 or gate.shape[-1] != 1024:
            return None

        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "compressor", kv, gate
        )
        if chunk_kv.shape[1] > 0:
            compressed = self._compress_entry(
                module, chunk_kv, chunk_gate, cache_layer,
                first_window_position, overlap=True, name="compressor",
                hidden_states=hidden_states,
            )
        else:
            compressed = chunk_kv.new_zeros((1, 0, 512))
        compressed = cache_layer.update_compressor_states("compressor", compressed)
        compressed_kv = compressed.unsqueeze(1)

        top_k_indices = module.indexer(
            hidden_states, q_residual, position_ids, past_key_values, layer_idx
        )
        compressed_len = compressed_kv.shape[2]
        valid = top_k_indices >= 0
        safe_indices = torch.where(
            valid, top_k_indices, torch.full_like(top_k_indices, compressed_len)
        )
        block_bias = compressed_kv.new_full((1, 1, 1, compressed_len + 1), float("-inf"))
        block_bias.scatter_(-1, safe_indices.unsqueeze(1), 0.0)
        return compressed_kv, block_bias[..., :compressed_len]

    def _indexer_decode_forward(self, module, hidden_states, q_residual, position_ids,
                                past_key_values, layer_idx):
        cache_layer = self._compressor_cache(
            module, hidden_states, past_key_values, layer_idx, 128, 4,
            extra_attrs=("index_topk", "scorer", "q_b_proj", "rope_layer_type"),
        )
        if cache_layer is None or not hasattr(cache_layer, "update_overlap_state"):
            return None
        kv = module.kv_proj(hidden_states)
        gate = module.gate_proj(hidden_states)
        if kv.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
            return None
        if kv.shape[-1] != 256 or gate.shape[-1] != 256:
            return None

        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "indexer", kv, gate
        )
        if chunk_kv.shape[1] > 0:
            compressed = self._compress_entry(
                module, chunk_kv, chunk_gate, cache_layer,
                first_window_position, overlap=True, name="indexer",
                hidden_states=hidden_states,
            )
        else:
            compressed = chunk_kv.new_zeros((1, 0, 128))
        compressed_kv = cache_layer.update_compressor_states("indexer", compressed)
        compressed_len = compressed_kv.shape[1]

        compress_rate = int(module.compress_rate)
        if compressed_len <= int(module.index_topk):
            causal_threshold = (position_ids + 1) // compress_rate
            entry_idx = torch.arange(
                compressed_len, device=hidden_states.device, dtype=torch.long
            ).view(1, 1, -1)
            invalid = entry_idx >= causal_threshold.unsqueeze(-1)
            return torch.where(invalid, torch.full_like(entry_idx, -1), entry_idx)

        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling
        cos_q, sin_q = module.rotary_emb(
            hidden_states, position_ids=position_ids, layer_type=module.rope_layer_type
        )
        q = module.q_b_proj(q_residual).view(1, 1, -1, module.head_dim).transpose(1, 2)
        q = modeling.apply_rotary_pos_emb(q, cos_q, sin_q).transpose(1, 2)
        index_scores = module.scorer(q, compressed_kv, hidden_states)
        top_k = min(int(module.index_topk), compressed_len)
        causal_threshold = (position_ids + 1) // compress_rate
        entry_indices = torch.arange(compressed_len, device=hidden_states.device)
        future_mask = entry_indices.view(1, 1, -1) >= causal_threshold.unsqueeze(-1)
        index_scores = index_scores.masked_fill(future_mask, float("-inf"))
        top_k_indices = index_scores.topk(top_k, dim=-1).indices
        invalid = top_k_indices >= causal_threshold.unsqueeze(-1)
        return torch.where(invalid, torch.full_like(top_k_indices, -1), top_k_indices)

    @contextmanager
    def enabled(self):
        import transformers.models.deepseek_v4.modeling_deepseek_v4 as modeling

        attention_cls = modeling.DeepseekV4Attention
        original_forward = attention_cls.forward
        original_linear_forward = torch.nn.Linear.forward
        self._original_forward = original_forward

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

        try:
            yield
        finally:
            attention_cls.forward = original_forward
            torch.nn.Linear.forward = original_linear_forward
            for cls, orig in compressor_wrappers:
                cls.forward = orig
