"""Persistent decode service: receives streamed KV chunks and pipelines requests."""

import argparse
import socket
import threading
from time import perf_counter, sleep

import torch
from transformers import DynamicCache

from decode_benchmark import DecodeBenchmark, parse_backends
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
    return model, tokenizer, config


def connect_peer(host, port, timeout):
    deadline = perf_counter() + timeout
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=min(5.0, timeout))
            sock.settimeout(timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except ConnectionRefusedError:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise
            print(f"[D] waiting for {host}:{port}", flush=True)
            sleep(min(0.5, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=v4_loader.MODEL)
    parser.add_argument("--peer-host", required=True)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--prompts", nargs="+", default=["The capital of France is"])
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--backends", default="megakernel+attn+hc")
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--small-layers", default="", help="Optional comma-separated layers for local tests")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.new_tokens < 1 or args.timeout <= 0 or args.chunk_tokens <= 0:
        parser.error("invalid port, new-tokens, timeout, or chunk size")
    try:
        backends = parse_backends(args.backends)
    except ValueError as error:
        parser.error(str(error))
    if len(backends) != 1:
        parser.error("pd_service_d expects exactly one backend")
    backend = next(iter(backends))

    model, tokenizer, config = load_model(args)
    benchmark = DecodeBenchmark(model, backends)
    print(f"[D] ready backend={backend}", flush=True)
    sock = connect_peer(args.peer_host, args.port, args.timeout)

    condition = threading.Condition()
    pending = {}
    receiver_error = None
    stop = threading.Event()

    def receiver():
        nonlocal receiver_error
        try:
            while not stop.is_set():
                header, layers = kvt.recv_stream_message(sock)
                if layers is None or header.get("type") != "kv_chunk":
                    raise ValueError("Decode service expected a kv_chunk message")
                request_id = int(header["request_id"])
                with condition:
                    entry = pending.setdefault(
                        request_id, {"layers": None, "chunks": 0, "ready": False}
                    )
                    entry["layers"] = kvt.merge_cache_delta(entry["layers"], layers)
                    entry["chunks"] += 1
                    now = perf_counter()
                    if header.get("final"):
                        entry["ready"] = True
                        entry["prompt_len"] = int(header["prompt_len"])
                        entry["first_token_id"] = int(header["first_token_id"])
                    print(
                        f"[D] recv req={request_id} chunk={header['chunk_index'] + 1}/"
                        f"{header['num_chunks']} final={bool(header.get('final'))} t={now:.3f}",
                        flush=True,
                    )
                    condition.notify_all()
        except Exception as error:
            with condition:
                receiver_error = error
                condition.notify_all()

    reader = threading.Thread(target=receiver, name="kv-receiver", daemon=True)
    reader.start()

    def send_request(request_id, prompt):
        kvt.send_stream_message(
            sock,
            {
                "type": "request",
                "request_id": request_id,
                "prompt": prompt,
                "chunk_tokens": args.chunk_tokens,
            },
            None,
        )
        print(f"[D] sent request req={request_id} chars={len(prompt)} t={perf_counter():.3f}", flush=True)

    def wait_ready(request_id):
        deadline = perf_counter() + args.timeout
        with condition:
            while True:
                if receiver_error is not None:
                    raise receiver_error
                entry = pending.get(request_id)
                if entry is not None and entry.get("ready"):
                    return entry
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for request {request_id}")
                condition.wait(timeout=min(1.0, remaining))

    prompts = list(args.prompts)
    send_request(0, prompts[0])
    for index, _ in enumerate(prompts):
        entry = wait_ready(index)
        if index + 1 < len(prompts):
            send_request(index + 1, prompts[index + 1])
        started = perf_counter()
        cache = DynamicCache(config=config)
        kvt.restore_cache(
            cache,
            entry["layers"],
            lambda layer_index: next(model.model.layers[layer_index].parameters()).device,
        )
        benchmark.synchronize()
        if any(layer.get_seq_length() != entry["prompt_len"] for layer in cache.layers):
            raise ValueError("Restored cache length does not match the prefill request")
        restore_seconds = perf_counter() - started
        print(
            f"[D] restore req={index} prompt_len={entry['prompt_len']} "
            f"chunks={entry['chunks']} restore={restore_seconds:.3f}s",
            flush=True,
        )
        seed = torch.tensor([[entry["first_token_id"]]], device=benchmark.input_device)
        decode_started = perf_counter()
        metrics, _ = benchmark.decode(
            backend, cache, seed, args.new_tokens, fixed_steps=True
        )
        decode_seconds = perf_counter() - decode_started
        text = tokenizer.decode(metrics["token_ids"])
        print(
            f"[D] decode req={index} start={decode_started:.3f} end={perf_counter():.3f} "
            f"seconds={decode_seconds:.3f} tps={metrics['tokens_per_second']:.3f} "
            f"tokens={metrics['token_ids']} text={text[:160]!r}",
            flush=True,
        )
        with condition:
            pending.pop(index, None)
        del cache

    stop.set()
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()
    reader.join(timeout=5.0)
    print("D_SERVICE_DONE", flush=True)


if __name__ == "__main__":
    main()
