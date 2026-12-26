"""Persistent prefill service with chunked prefill and streamed KV deltas."""

import argparse
import socket
from time import perf_counter

import torch
from transformers import DynamicCache

import kv_transport as kvt
import small_model
import v4_loader


def load_model(args):
    if args.small_layers:
        indices = tuple(int(x) for x in args.small_layers.split(",") if x.strip())
        model, tokenizer, config = small_model.load_small_model(args.model_dir, indices)
    else:
        model, tokenizer, config = v4_loader.load_inference(args.model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    devices = sorted(
        {model.model.embed_tokens.weight.device}
        | {next(layer.parameters()).device for layer in model.model.layers},
        key=lambda device: (device.type, device.index or 0),
    )
    return model, tokenizer, config, devices


def synchronize(devices):
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def serve_connection(conn, model, tokenizer, config, devices, args):
    conn.settimeout(args.timeout)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    device = model.model.embed_tokens.weight.device
    while True:
        try:
            header, layers = kvt.recv_stream_message(conn)
        except (ConnectionError, EOFError, OSError, socket.timeout):
            return
        if layers is not None or header.get("type") != "request":
            raise ValueError("Prefill service expected a request message")
        request_id = int(header["request_id"])
        prompt = header.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Request prompt must be a non-empty string")
        chunk_tokens = int(header.get("chunk_tokens") or args.chunk_tokens)
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        prompt_len = int(ids.shape[1])
        starts = list(range(0, prompt_len, chunk_tokens))
        cache = DynamicCache(config=config)
        counts = None
        total_started = perf_counter()
        first_token = None
        for index, start in enumerate(starts):
            end = min(start + chunk_tokens, prompt_len)
            part = ids[:, start:end]
            synchronize(devices)
            started = perf_counter()
            with torch.no_grad():
                out = model(
                    input_ids=part,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            synchronize(devices)
            compute = perf_counter() - started
            final = index == len(starts) - 1
            if final:
                seed = out.logits[:, -1].argmax(dim=-1, keepdim=True).to(device)
                first_token = int(seed.item())
            delta, counts = kvt.dump_cache_delta(cache, counts)
            meta = {
                "type": "kv_chunk",
                "request_id": request_id,
                "chunk_index": index,
                "num_chunks": len(starts),
                "final": final,
                "prompt_len": prompt_len,
                "first_token_id": first_token,
                "chunk_tokens": int(part.shape[1]),
            }
            send_started = perf_counter()
            kvt.send_stream_message(conn, meta, delta)
            send_seconds = perf_counter() - send_started
            print(
                f"[P] req={request_id} chunk={index + 1}/{len(starts)} "
                f"tokens={part.shape[1]} compute={compute:.3f}s send={send_seconds:.3f}s",
                flush=True,
            )
            del out
        total = perf_counter() - total_started
        print(
            f"[P] req={request_id} done prompt_len={prompt_len} chunks={len(starts)} "
            f"first_token={first_token} total={total:.3f}s",
            flush=True,
        )
        del cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--max-connections", type=int, default=0)
    parser.add_argument("--small-layers", default="", help="Optional comma-separated layers for local tests")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or not args.timeout > 0 or args.chunk_tokens <= 0:
        parser.error("invalid port, timeout, or chunk size")

    model, tokenizer, config, devices = load_model(args)
    print("[P] ready", flush=True)
    connections = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(4)
        server.settimeout(args.timeout)
        while args.max_connections <= 0 or connections < args.max_connections:
            try:
                conn, address = server.accept()
            except socket.timeout:
                break
            connections += 1
            print(f"[P] connection {connections} from {address}", flush=True)
            with conn:
                serve_connection(conn, model, tokenizer, config, devices, args)
            print(f"[P] connection {connections} closed", flush=True)
    print("P_SERVICE_DONE", flush=True)


if __name__ == "__main__":
    main()
