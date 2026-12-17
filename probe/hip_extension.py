"""Build and reuse gfx936 extensions across benchmark processes."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.cpp_extension import get_default_build_root, load

KERNEL_DIR = Path(__file__).resolve().parents[1] / "kernel"


def load_extension(name, binding, *includes):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx936":
        raise RuntimeError(f"{name} requires gfx936, got {arch}")
    os.environ.setdefault("GPU_ARCHS", arch)
    os.environ.setdefault("PYTORCH_ROCM_ARCH", arch)
    flags = ["-O3"]
    sources = {filename: (KERNEL_DIR / filename).read_bytes() for filename in (binding, *includes)}
    fingerprint = sha256(repr((torch.__version__, torch.version.hip, arch, flags)).encode())
    for filename, content in sources.items():
        fingerprint.update(filename.encode() + b"\0" + content)
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    build = (root / name / fingerprint.hexdigest()[:20]).resolve()
    build.mkdir(parents=True, exist_ok=True)
    # HIPify may emit files beside its inputs. Keep those outputs in the build cache.
    for filename, content in sources.items():
        target = build / filename
        if not target.exists() or target.read_bytes() != content:
            with NamedTemporaryFile(dir=build, delete=False) as temporary:
                temporary.write(content)
            os.replace(temporary.name, target)
    return load(
        name=name, sources=[str(build / binding)], build_directory=str(build), extra_cuda_cflags=flags,
    )
