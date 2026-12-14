#!/usr/bin/env python3
"""Python 侧 MoE kernel 封装：调用已验证的纯 HIP baseline 可执行文件。

背景：torch.utils.cpp_extension 加载 moe_bindings.hip 时存在 dtype/VMFault 问题。
本封装绕开 cpp_extension，直接调用编译好的 HIP 可执行文件（baseline_raw），
通过命令行传入形状参数，解析 stdout 获取 latency/fail_ratio。

这是临时桥接方案；长期应修复 bindings 或换成 torch 扩展的 ctypes 封装。

用法：
  from moe_py_wrapper import MoEKernelRunner
  runner = MoEKernelRunner(binary="/tmp/baseline_small")
  r = runner.run(T=256, H=4096, I=1280, E=256, K=4, device=0)
"""

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent


@dataclass
class MoEResult:
    T: int
    H: int
    I: int
    E: int
    K: int
    device: int
    latency_ms: float
    tokens_per_s: float
    fail_ratio: float


class MoEKernelRunner:
    def __init__(self, binary=None, build_dir=None):
        self.build_dir = Path(build_dir or "/tmp/v3_moe_build")
        self.binary = Path(binary or (self.build_dir / "baseline"))
        if not self.binary.exists():
            self.build()

    def build(self):
        """从源码编译纯 HIP baseline。源码路径含空格，需复制到无空格目录。"""
        self.build_dir.mkdir(parents=True, exist_ok=True)
        for name in ("moe_kernels.hip", "baseline_raw.hip"):
            shutil.copy(KERNEL_DIR / name, self.build_dir / name)
        cmd = [
            "/opt/dtk/bin/hipcc", "-x", "hip", "--offload-arch=gfx936",
            "-O2", f"-I{self.build_dir}",
            str(self.build_dir / "baseline_raw.hip"),
            "-o", str(self.binary),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"built: {self.binary}")

    def run(self, T, H, I, E, K, device=0, visible_devices=None):
        env = os.environ.copy()
        if visible_devices:
            env["HIP_VISIBLE_DEVICES"] = visible_devices
        cmd = [str(self.binary), str(T), str(H), str(I), str(E), str(K), str(device)]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            raise RuntimeError(f"kernel failed: {out.stderr[:500]}")
        m_lat = re.search(r"latency_ms=([\d.]+)", out.stdout)
        m_tok = re.search(r"tokens_per_s=([\d.]+)", out.stdout)
        m_fail = re.search(r"fail_ratio=([\d.]+)", out.stdout)
        if not (m_lat and m_tok and m_fail):
            raise RuntimeError(f"cannot parse output: {out.stdout[:300]}")
        return MoEResult(T, H, I, E, K, device,
                         float(m_lat.group(1)), float(m_tok.group(1)), float(m_fail.group(1)))
