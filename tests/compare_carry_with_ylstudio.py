# -*- coding: utf-8 -*-
"""交叉校验：`EasyH3LatentCarry`（本包）与 `YL_LatentCarry`（ComfyUI-ylstudio-nodes）逐位等价。

用途：以后改本节点时，用它确认「移植版仍然与原版一致」。原包未安装时自动跳过。

跑法（在 ComfyUI 根目录下，用带 torch 的解释器）：

    cd D:\\AIGC\\ComfyUI-aki-v2.1\\ComfyUI-aki-v2.1\\ComfyUI
    ..\\python\\python.exe custom_nodes\\comfyui-easy-ui\\tests\\compare_carry_with_ylstudio.py
"""
from __future__ import annotations

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
CUSTOM_NODES = os.path.dirname(PKG)
COMFY_ROOT = os.path.dirname(CUSTOM_NODES)

# ComfyUI 根目录要在最前：脚本直接跑时 sys.path[0] 是 tests/，`comfy` 会找不到
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(1, CUSTOM_NODES)
sys.path.insert(2, PKG)  # 保证 import h3_latent 命中的是本包

import torch  # noqa: E402
from comfy.nested_tensor import NestedTensor  # noqa: E402

import h3_latent as E  # noqa: E402


def build_inputs():
    sv = torch.zeros(1, 24, 12, 8, 10)  # 39 帧 = 12 token
    for k in range(12):
        sv[:, :, k] = float(k + 1)
    sa = torch.zeros(1, 32, 2, 65)
    for k in range(65):
        sa[..., k] = float(k + 1)
    src = {"samples": NestedTensor([sv, sa])}

    torch.manual_seed(3)
    tgt = {"samples": NestedTensor([torch.randn(1, 24, 22, 8, 10), torch.randn(1, 32, 2, 80)])}
    return src, tgt


def main():
    try:
        orig = importlib.import_module("ComfyUI-ylstudio-nodes.nodes.latent")
    except Exception as exc:  # noqa: BLE001
        print(f"跳过：未安装原节点包（{type(exc).__name__}: {exc}）")
        return 0

    src, tgt = build_inputs()
    cases = [
        (22, True, "compact", 4),
        (39, True, "compact", 0),
        (22, False, "full", 4),
        (22, True, "full", 9),
    ]
    bad = []
    for frames, carry_audio, mask_shape, taper in cases:
        (a,) = orig.YL_LatentCarry().run(tgt, src, frames, carry_audio, mask_shape, taper)
        (b,) = E.EasyH3LatentCarry().run(tgt, src, frames, carry_audio, mask_shape, taper)
        av, aa = a["samples"].tensors
        bv, ba = b["samples"].tensors
        am, bm = a["noise_mask"].tensors, b["noise_mask"].tensors
        same = (
            torch.equal(av, bv)
            and torch.equal(aa, ba)
            and len(am) == len(bm)
            and all(torch.equal(x, y) for x, y in zip(am, bm))
            and [tuple(x.shape) for x in am] == [tuple(x.shape) for x in bm]
        )
        print(f"  {'ok  ' if same else 'DIFF'} frames={frames} audio={carry_audio} "
              f"{mask_shape} taper={taper}")
        if not same:
            bad.append((frames, carry_audio, mask_shape, taper))

    if bad:
        print(f"\n❌ {len(bad)} 组不一致：{bad}")
        return 1
    print(f"\n✅ {len(cases)} 组 samples + noise_mask 全部逐位相同")
    return 0


if __name__ == "__main__":
    sys.exit(main())
