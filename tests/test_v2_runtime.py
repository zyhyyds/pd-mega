"""CPU regressions for indexed loading and position-preserving PD handoff."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import tempfile
import unittest

import torch
from accelerate import init_empty_weights
from safetensors.torch import save_file
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM, DynamicCache

from probe import decode_benchmark, kv_transport, v4_loader


def tiny_config():
    return DeepseekV4Config(
        vocab_size=32, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=3,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        mlp_layer_types=["moe"] * 3, n_routed_experts=4, num_experts_per_tok=2,
        num_attention_heads=4, head_dim=16, q_lora_rank=16, sliding_window=8,
        o_groups=2, o_lora_rank=16, index_n_heads=2, index_head_dim=16, index_topk=2,
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 8},
        max_position_embeddings=128, partial_rotary_factor=0.5, num_nextn_predict_layers=0,
        pad_token_id=0,
    )


class RuntimeTest(unittest.TestCase):
    def test_indexed_head_load_is_independent_of_embedding_and_shard_order(self):
        config = tiny_config()
        with init_empty_weights():
            model = DeepseekV4ForCausalLM(config)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shards = {"z.safetensors": {}, "a.safetensors": {}}
            weight_map = {}
            for index, (key, name) in enumerate(v4_loader.TOP_WEIGHTS.items(), start=1):
                parameter = model.get_parameter(name)
                shard = "z.safetensors" if index % 2 else "a.safetensors"
                weight_map[key] = shard
                shards[shard][key] = torch.full(parameter.shape, float(index), dtype=parameter.dtype)
            for name, tensors in shards.items():
                save_file(tensors, str(root / name))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

            with torch.no_grad():
                v4_loader._load_top(model, v4_loader.Checkpoint(root), config, torch.device("cpu"))
            self.assertIsNot(model.model.embed_tokens.weight, model.lm_head.weight)
            for key, name in v4_loader.TOP_WEIGHTS.items():
                torch.testing.assert_close(model.get_parameter(name), shards[weight_map[key]][key])

    @torch.no_grad()
    def test_indexed_layer_load_packs_experts(self):
        config = tiny_config()
        with init_empty_weights():
            layer = DeepseekV4ForCausalLM(config).model.layers[0]
        v4_loader._prepare_expert_weights(layer.mlp.experts)
        layer.to_empty(device="cpu")
        # Exercise shard lookup and packing with a complete miniature tensor set.
        aliases = {
            "self_attn": "attn", "input_layernorm": "attn_norm",
            "post_attention_layernorm": "ffn_norm",
        }
        tensors = {}
        for name, parameter in layer.state_dict().items():
            if name.startswith("mlp.experts."):
                continue
            first, rest = name.split(".", 1)
            key = f"layers.0.{aliases.get(first, first)}.{rest}"
            tensors[key] = torch.ones_like(parameter)
        expert = layer.mlp.experts
        for index in range(expert.num_experts):
            for projection, shape in ((1, (16, 32)), (2, (32, 16)), (3, (16, 32))):
                prefix = f"layers.0.ffn.experts.{index}.w{projection}"
                tensors[prefix + ".weight"] = torch.full(shape, float(projection)).to(v4_loader.INT8)
                tensors[prefix + ".scale"] = torch.full((shape[0], 1), index + 0.5)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_file(tensors, str(root / "layer.safetensors"))
            index = {"weight_map": dict.fromkeys(tensors, "layer.safetensors")}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            v4_loader._load_layer(layer, v4_loader.Checkpoint(root), 0)
        self.assertTrue(torch.all(expert.gate_up_proj[:, :16].float() == 1))
        self.assertTrue(torch.all(expert.gate_up_proj[:, 16:].float() == 3))
        self.assertTrue(torch.all(expert.down_proj.float() == 2))
        self.assertTrue(torch.all(expert.gate_up_scale[2] == 2.5))

    @torch.no_grad()
    def test_pd_cache_round_trip_matches_local_decode(self):
        torch.manual_seed(7)
        config = tiny_config()
        model = DeepseekV4ForCausalLM(config).eval()
        benchmark = decode_benchmark.DecodeBenchmark(model, {"eager": frozenset()})
        prompt = (torch.arange(15) % (config.vocab_size - 2) + 2).unsqueeze(0)
        local_cache, seed, _ = decode_benchmark.prefill(model, prompt, benchmark.synchronize)
        snapshot = kv_transport.dump_cache(local_cache)
        self.assertGreater(snapshot[1]["entry_count"]["indexer"], 0)
        self.assertIsNotNone(snapshot[1]["overlap_gate"]["compressor"])
        self.assertGreater(snapshot[2]["buffer_kv"]["compressor"].shape[1], 0)
        request = {"prompt_len": prompt.shape[1], "first_token_id": seed.item()}
        with ExitStack() as stack:
            sender, receiver = socket.socketpair()
            for connection in sender, receiver:
                stack.enter_context(connection)
                connection.settimeout(5)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            def send():
                with sender:
                    kv_transport.send_kv(sender, snapshot, request)

            sent = pool.submit(send)
            try:
                layers, received_request = kv_transport.recv_kv(receiver)
            finally:
                sent.result()

        self.assertEqual(request, received_request)
        self.assertEqual(kv_transport.payload_bytes(snapshot), kv_transport.payload_bytes(layers))
        remote_cache = DynamicCache(config=config)
        kv_transport.restore_cache(remote_cache, layers, lambda _: torch.device("cpu"))
        self.assertTrue(all(layer.get_seq_length() == prompt.shape[1] for layer in remote_cache.layers))
        self.assertIs(remote_cache.layers[1].keys, remote_cache.layers[1].values)
        local_metrics, local_logits = benchmark.decode(
            "eager", local_cache, seed, 5, fixed_steps=True, capture_logits=True,
        )
        remote_metrics, remote_logits = benchmark.decode(
            "eager", remote_cache, seed, 5, fixed_steps=True, capture_logits=True,
        )
        self.assertEqual(local_metrics["token_ids"], remote_metrics["token_ids"])
        torch.testing.assert_close(local_logits, remote_logits, rtol=0, atol=0)
        for local, remote in zip(local_cache.layers, remote_cache.layers):
            torch.testing.assert_close(local.keys, remote.keys)
            for name in kv_transport.COMPRESSOR_FIELDS:
                if hasattr(local, name):
                    torch.testing.assert_close(getattr(local, name), getattr(remote, name))

    def test_backend_names_are_canonical_and_unique(self):
        self.assertEqual(
            decode_benchmark.parse_backends("eager,hc+attn"),
            {"eager": frozenset(), "attn+hc": {"attn", "hc"}},
        )
        for invalid in ("", "eager,attn+hc,hc+attn", "attn+attn", "hc+"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode_benchmark.parse_backends(invalid)


if __name__ == "__main__":
    unittest.main()
