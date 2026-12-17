"""Versioned TCP handoff for DeepSeek-V4 DynamicCache state."""

import json
import math
import socket
import struct
from time import perf_counter

import torch

MAGIC = b"KVX2"
MAX_HEADER = 1 << 20
MAX_TRANSFER = 4 << 30
DTYPES = {
    str(dtype): dtype
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64,
                  torch.int32, torch.int64, torch.uint8, torch.uint16, torch.bool)
}
COMPRESSOR_FIELDS = (
    "buffer_kv", "buffer_gate", "compressed_kv", "entry_count", "overlap_kv", "overlap_gate",
)


def dump_cache(cache):
    """Snapshot sliding KV and the per-layer compressor/indexer dictionaries."""
    layers = []
    for layer in cache.layers:
        if not layer.is_initialized or layer.keys is None or layer.values is None:
            raise ValueError("Cannot hand off an uninitialized cache layer")
        state = {"keys": layer.keys, "cumulative_length": layer.cumulative_length}
        if layer.values is not layer.keys:
            state["values"] = layer.values
        for name in COMPRESSOR_FIELDS:
            if hasattr(layer, name):
                state[name] = dict(getattr(layer, name))
        layers.append(state)
    return layers


def restore_cache(cache, layers, device_for_layer):
    """Restore an empty DynamicCache created from the matching model config."""
    if len(cache.layers) != len(layers):
        raise ValueError(f"Expected {len(cache.layers)} cache layers, got {len(layers)}")
    for index, (layer, state) in enumerate(zip(cache.layers, layers)):
        expected = {name for name in COMPRESSOR_FIELDS if hasattr(layer, name)}
        supplied = state.keys() - {"keys", "values", "cumulative_length"}
        if supplied != expected:
            raise ValueError(f"Layer {index}: compressor state fields do not match")
        length = state["cumulative_length"]
        keys = state["keys"]
        values = state.get("values", keys)
        if (
            type(length) is not int or length < 0
            or not torch.is_tensor(keys) or not torch.is_tensor(values)
            or keys.ndim != 4 or keys.shape != values.shape or keys.dtype != values.dtype
            or keys.shape[-2] > length
        ):
            raise ValueError(f"Layer {index}: malformed sliding cache")
        device = device_for_layer(index)
        keys_device = keys.to(device)
        values_device = keys_device if values is keys else values.to(device)
        layer.lazy_initialization(keys_device, values_device)
        layer.keys, layer.values = keys_device, values_device
        layer.cumulative_length = length
        for name in expected:
            mapping = state[name]
            if not isinstance(mapping, dict) or mapping.keys() != getattr(layer, name).keys():
                raise ValueError(f"Layer {index}: invalid {name} entries")
            if name == "entry_count":
                if any(type(value) is not int or value < 0 for value in mapping.values()):
                    raise ValueError(f"Layer {index}: invalid compressed entry count")
                setattr(layer, name, dict(mapping))
            else:
                if any(value is not None and not torch.is_tensor(value) for value in mapping.values()):
                    raise ValueError(f"Layer {index}: invalid {name} tensor")
                setattr(layer, name, {
                    key: value.to(device) if value is not None else None
                    for key, value in mapping.items()
                })
    return cache


def payload_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(payload_bytes(item) for item in value.values())
    if isinstance(value, list):
        return sum(payload_bytes(item) for item in value)
    return 0


def _encode(value, tensors):
    if torch.is_tensor(value):
        index = len(tensors)
        tensors.append(value.detach().to("cpu").contiguous())
        return {"tensor": index}
    if isinstance(value, dict):
        return {key: _encode(item, tensors) for key, item in value.items()}
    if value is None or type(value) is int:
        return value
    raise TypeError(f"Unsupported KV state type: {type(value).__name__}")


def _decode(value, tensors):
    if isinstance(value, dict):
        if value.keys() == {"tensor"}:
            index = value["tensor"]
            if type(index) is not int or not 0 <= index < len(tensors):
                raise ValueError("Invalid cache tensor reference")
            return tensors[index]
        return {key: _decode(item, tensors) for key, item in value.items()}
    if value is None or type(value) is int:
        return value
    raise ValueError("Invalid KV state")


def _read_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    done = 0
    while done < size:
        received = sock.recv_into(view[done:])
        if received == 0:
            raise ConnectionError("Socket closed during the KV transfer")
        done += received
    return data


def send_kv(sock, layers, meta):
    tensors = []
    states = [_encode(layer, tensors) for layer in layers]
    specs = [[str(tensor.dtype), list(tensor.shape)] for tensor in tensors]
    if any(dtype not in DTYPES for dtype, _ in specs):
        raise ValueError("Unsupported tensor dtype in the cache")
    header = json.dumps({"layers": states, "tensors": specs, "request": meta}).encode()
    if len(header) > MAX_HEADER or sum(map(payload_bytes, tensors)) > MAX_TRANSFER:
        raise ValueError("KV snapshot exceeds the transfer limit")
    sock.sendall(MAGIC + struct.pack("<I", len(header)))
    sock.sendall(header)
    for tensor in tensors:
        if tensor.numel():
            sock.sendall(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))


def recv_kv(sock):
    if _read_exact(sock, len(MAGIC)) != MAGIC:
        raise ValueError("Incompatible KV protocol. Use the same pd-mega version on both nodes.")
    (length,) = struct.unpack("<I", _read_exact(sock, 4))
    if not 0 < length <= MAX_HEADER:
        raise ValueError("Invalid KV header length")
    header = json.loads(_read_exact(sock, length))
    states, specs, request = header["layers"], header["tensors"], header["request"]
    if not isinstance(states, list) or not isinstance(specs, list) or not isinstance(request, dict):
        raise ValueError("Invalid KV header")
    dimensions = []
    total = 0
    for name, shape in specs:
        if name not in DTYPES or not isinstance(shape, list) or len(shape) > 4:
            raise ValueError("Invalid cache tensor type or dimensions")
        if any(type(dim) is not int or not 0 <= dim <= MAX_TRANSFER for dim in shape):
            raise ValueError("Invalid cache tensor shape")
        dtype = DTYPES[name]
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        total += size
        if total > MAX_TRANSFER:
            raise ValueError("KV snapshot exceeds the transfer limit")
        dimensions.append((dtype, shape, size))
    tensors = [
        torch.frombuffer(_read_exact(sock, size), dtype=dtype).reshape(shape)
        if size else torch.empty(shape, dtype=dtype)
        for dtype, shape, size in dimensions
    ]
    layers = [_decode(state, tensors) for state in states]
    if not all(isinstance(layer, dict) for layer in layers):
        raise ValueError("Invalid cache layer")
    return layers, request


def serve_kv(host, port, layers, meta, timeout=600.0):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(1)
        server.settimeout(timeout)
        sock, address = server.accept()
        with sock:
            sock.settimeout(timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            started = perf_counter()
            send_kv(sock, layers, meta)
            return perf_counter() - started, address


def fetch_kv(host, port, timeout=600.0):
    with socket.create_connection((host, port), timeout=min(timeout, 5.0)) as sock:
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return recv_kv(sock)
