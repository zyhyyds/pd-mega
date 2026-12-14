"""KV 传输层 — P 节点 → D 节点（TCP socket，预留 RDMA 接口）。

V4-Flash KV 结构（transformers DynamicCache）：
  cache.layers[i] -> DynamicLayer，字段含 keys/values（可能还有 indexer 状态）。
  dump/restore 按「字段级」处理：收集每层 __dict__ 中所有 CUDA/浮点张量字段。

单位：MLA 压缩 KV 约 49.5 KB/token（43 层合计），1000-token 序列 ≈ 50 MB。
"""
import json
import socket
import struct

import torch

MAGIC = b"KVX1"
DT_CODE = {torch.bfloat16: 1, torch.float16: 2, torch.float32: 3, torch.float64: 4,
           torch.int32: 5, torch.int64: 6, torch.uint8: 7, torch.uint16: 8}
CODE_DT = {v: k for k, v in DT_CODE.items()}
CHUNK = 16 * 1024 * 1024  # 16 MB 发送分块


def _layer_tensors(layer):
    """提取一个 DynamicLayer 中的所有张量字段（字段名 -> CPU 张量）。"""
    out = {}
    for k, v in vars(layer).items():
        if torch.is_tensor(v):
            out[k] = v.detach().to("cpu", copy=True)
    return out


def dump_cache(cache):
    """DynamicCache -> {layer_idx: {field: cpu_tensor}}，并返回元数据。"""
    layers = {}
    for i, lay in enumerate(cache.layers):
        layers[i] = _layer_tensors(lay)
    meta = {
        "n_layers": len(layers),
        "fields": {i: sorted(t.keys()) for i, t in layers.items()},
    }
    return layers, meta


def restore_cache(cache, layers, device_fn):
    """把字段级 KV 写回 D 节点的 DynamicCache（device_fn(i) 给出第 i 层目标设备）。"""
    for i, lay in enumerate(cache.layers):
        for fname, cpu_t in layers[i].items():
            t = cpu_t.to(device_fn(i))
            setattr(lay, fname, t)
        if "keys" in layers[i]:
            lay.is_initialized = True
            lay.dtype = layers[i]["keys"].dtype
            lay.device = layers[i]["keys"].device


def _send_all(sock, data: bytes):
    sock.sendall(data)


def _recv_all(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(CHUNK, n - len(buf)))
        if not chunk:
            raise ConnectionError("socket closed mid-transfer")
        buf.extend(chunk)
    return bytes(buf)


def send_kv(sock: socket.socket, layers: dict, meta: dict):
    """发送 KV：MAGIC + meta(json) + 每层每字段 [name_len, name, dtype, shape, nbytes, bytes]。"""
    _send_all(sock, MAGIC)
    meta_b = json.dumps(meta).encode()
    _send_all(sock, struct.pack("<Q", len(meta_b)))
    _send_all(sock, meta_b)
    for i in sorted(layers.keys()):
        _send_all(sock, struct.pack("<I", i))
        for fname in sorted(layers[i].keys()):
            t = layers[i][fname]
            fb = t.contiguous().numpy().tobytes() if t.dtype != torch.bfloat16 \
                else t.view(torch.uint16).contiguous().numpy().tobytes()
            nb = fname.encode()
            _send_all(sock, struct.pack("<I", len(nb)))
            _send_all(sock, nb)
            _send_all(sock, struct.pack("<II", DT_CODE[t.dtype], len(t.shape)))
            shape_b = struct.pack("<" + "Q" * len(t.shape), *t.shape)
            _send_all(sock, struct.pack("<I", len(shape_b)))
            _send_all(sock, shape_b)
            _send_all(sock, struct.pack("<Q", len(fb)))
            _send_all(sock, fb)
        _send_all(sock, struct.pack("<I", 0xFFFFFFFF))  # 层结束标记
    _send_all(sock, struct.pack("<I", 0xFFFFFFFE))  # 全部结束


def recv_kv(sock: socket.socket):
    """接收 KV，返回 (layers, meta)。layers[i] 的张量在 CPU。"""
    magic = _recv_all(sock, 4)
    assert magic == MAGIC, f"bad magic {magic!r}"
    (mlen,) = struct.unpack("<Q", _recv_all(sock, 8))
    meta = json.loads(_recv_all(sock, mlen))
    layers = {}

    while True:
        (marker,) = struct.unpack("<I", _recv_all(sock, 4))
        if marker == 0xFFFFFFFE:
            break
        li = marker
        lay = {}
        while True:
            (nlen,) = struct.unpack("<I", _recv_all(sock, 4))
            if nlen == 0xFFFFFFFF:
                break
            fname = _recv_all(sock, nlen).decode()
            dt_code, ndim = struct.unpack("<II", _recv_all(sock, 8))
            dt = CODE_DT[dt_code]
            (slen,) = struct.unpack("<I", _recv_all(sock, 4))
            shape = struct.unpack("<" + "Q" * ndim, _recv_all(sock, slen))
            (nb,) = struct.unpack("<Q", _recv_all(sock, 8))
            raw = _recv_all(sock, nb)
            np_dtype = {torch.bfloat16: torch.uint16, torch.float16: torch.float16,
                        torch.float32: torch.float32, torch.float64: torch.float64,
                        torch.int32: torch.int32, torch.int64: torch.int64,
                        torch.uint8: torch.uint8, torch.uint16: torch.uint16}[dt]
            t = torch.frombuffer(bytearray(raw), dtype=np_dtype).reshape(shape).clone()
            if dt == torch.bfloat16:
                t = t.view(torch.bfloat16)
            lay[fname] = t
        layers[li] = lay
    return layers, meta


def serve_kv(host: str, port: int, layers: dict, meta: dict, timeout: float = 600.0):
    """P 侧：监听并等待 D 节点连接，发送 KV。返回耗时。"""
    import time
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    srv.settimeout(timeout)
    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t1 = time.time()
    send_kv(conn, layers, meta)
    t = time.time() - t1
    conn.close()
    srv.close()
    return t, addr


def fetch_kv(host: str, port: int, timeout: float = 600.0):
    """D 侧：连接 P 节点，接收 KV。"""
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    layers, meta = recv_kv(sock)
    sock.close()
    return layers, meta
