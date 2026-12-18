"""H3 分段节奏节点的离线冒烟测试（不需要启动 ComfyUI）。

跑法（用带 torch 的解释器）：

    D:\\AIGC\\ComfyUI-aki-v2.1\\ComfyUI-aki-v2.1\\python\\python.exe tests\\test_h3_segment.py

覆盖：段长对齐（链首/续接/接缝余量）、存档裁档与 seam_skip 簿记、Continue 透传、
裁头节点头尾一体（含链首只裁尾、长度不足报错）、驱动音频补齐（与旧数学链逐式对齐）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_DIR = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))

sys.path.insert(0, PKG_DIR)

# ── 桩：folder_paths 指向临时目录 ──
_TMP = tempfile.mkdtemp(prefix="h3segdur_test_")
_IN = os.path.join(_TMP, "input")
_OUT = os.path.join(_TMP, "output")
os.makedirs(_IN, exist_ok=True)
os.makedirs(_OUT, exist_ok=True)

import types

_fp = types.ModuleType("folder_paths")
_fp.get_input_directory = lambda: _IN
_fp.get_output_directory = lambda: _OUT
_fp.get_temp_directory = lambda: os.path.join(_TMP, "temp")
_fp.get_folder_paths = lambda k: []
sys.modules["folder_paths"] = _fp

# ── 真依赖：torch + ComfyUI 的 NestedTensor ──
sys.path.insert(0, COMFY_DIR)
import torch  # noqa: E402
from comfy.nested_tensor import NestedTensor  # noqa: E402

import h3_latent as M  # noqa: E402
import h3_segment as S  # noqa: E402

FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception as e:  # noqa: BLE001
        FAILED.append((name, e))
        print(f"  FAIL {name}: {type(e).__name__}: {e}")
        traceback.print_exc()


def expect_raise(exc_type, msg_part):
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"应当抛出 {exc_type.__name__}，实际没有")
            if not issubclass(et, exc_type):
                return False
            if msg_part and msg_part not in str(ev):
                raise AssertionError(f"报错信息缺少 {msg_part!r}：{ev}")
            return True

    return _Ctx()


SR = 48000


def make_audio(sec: float, sr: int = SR):
    return {"waveform": torch.randn(1, 2, int(round(sec * sr))), "sample_rate": sr}


def make_latent(tokens=117, h=8, w=10, audio_t=660, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(1, 24, tokens, h, w, generator=g)
    audio = torch.randn(1, 32, 2, audio_t, generator=g)
    return {"samples": NestedTensor([video, audio])}


def prompt_seg(continuing: bool, carry: int = 22):
    """构造一份「提交图」：Continue（续接开关）+ Carry（承接帧数）。"""
    p = {
        "cont": {"class_type": "EasyH3Continue", "inputs": {"enabled": continuing}},
        "carry": {"class_type": "EasyH3LatentCarry", "inputs": {"frames": carry}},
    }
    return p


# ============================================================
# 纯计算助手
# ============================================================


def t_align_up():
    assert M.frame_count_of_tokens(2) == 5, "口径自检：2 token = 5 帧"
    # 链首 15s：窗口 360 → 向上对齐 17k+5 = 362
    assert S.align_up_segment_frames(360) == 362
    # 续接 15s + 接缝 3：385 → 396
    assert S.align_up_segment_frames(385) == 396
    # 5 秒下限：120 → 124
    assert S.align_up_segment_frames(120) == 124
    assert S.align_up_segment_frames(60) == 124
    # 恰好落在边界：362 → 362
    assert S.align_up_segment_frames(362) == 362


def t_seam_cut():
    # 15s 续接：内容止于 22+360=382 → 存档切 379（token 112，相位 2），落下 3 帧
    assert M.seam_cut_for(382) == (379, 3)
    # 链首 15s：内容止于 360 → 最近边界 358 是 token 106（相位 1，不合格）
    # → 相位对齐向下取到 token 102 = 345 帧，落下 15 帧
    assert M.seam_cut_for(360) == (345, 15)
    # 383 帧本身在边界上但相位是 3 → 退到 token 112 = 379 帧，落下 4 帧
    assert M.seam_cut_for(383) == (379, 4)
    # 最短合法：5
    assert M.seam_cut_for(5) == (5, 0)
    with expect_raise(ValueError, "太短"):
        M.seam_cut_for(3)
    # 相位对齐硬约束：任意内容止点 → 切点 token 序号恒 ≡ 2 (mod 5)、落下 ≤16 帧
    for ce in range(40, 900):
        archive_end, seam = M.seam_cut_for(ce)
        t = M.tokens_up_to(archive_end)
        assert t % 5 == 2, (ce, archive_end, t)
        assert 0 <= seam <= 16, (ce, archive_end, seam)


def t_resolve_continuing():
    assert M.resolve_continuing({}, default=False) is False
    assert M.resolve_continuing(prompt_seg(True)) is True
    assert M.resolve_continuing(prompt_seg(False)) is False
    bad = {
        "a": {"class_type": "EasyH3Continue", "inputs": {"enabled": True}},
        "b": {"class_type": "EasyH3Continue", "inputs": {"enabled": False}},
    }
    with expect_raise(ValueError, "续接开关不一致"):
        M.resolve_continuing(bad)


# ============================================================
# SegmentDuration
# ============================================================


def t_duration_chain_head():
    """链首 15s：窗口 360 帧，无承接/接缝 → 362 帧（与旧 max(5,round)+对齐 一致）。"""
    dur, frames, _aud = S.EasyH3SegmentAudioPad().run(make_audio(15.0), 0, None)
    assert frames == 362, frames
    assert abs(dur - 362 / 24) < 1e-9, dur


def t_duration_continuing_15s():
    """续接 15s：承接 22 + 接缝 3 + 窗口 360 = 385 → 396。"""
    dur, frames, _aud = S.EasyH3SegmentAudioPad().run(make_audio(15.0), 3, prompt_seg(True))
    assert frames == 396, frames
    assert abs(dur - 16.5) < 1e-9, dur


def t_duration_continuing_9s():
    """9s 续接（窗口 mod 17 = 12 的「极端段长」）：22 + 12 + 216 = 250 → 260，余量被算进总长。"""
    dur, frames, _aud = S.EasyH3SegmentAudioPad().run(make_audio(9.0), 12, prompt_seg(True))
    assert frames == 260, frames


def t_duration_chain_head_9s():
    """链首 9s：窗口 216 帧，无接缝余量 → 向上对齐 226（17×13+5）。"""
    _, frames, _aud = S.EasyH3SegmentAudioPad().run(make_audio(9.0), 0, None)
    assert frames == 226, frames


def t_duration_bad_audio():
    with expect_raise(ValueError, "音频输入为空"):
        S.EasyH3SegmentAudioPad().run({}, 0, None)


# ============================================================
# Save 裁档 + Continue 透传（端到端）
# ============================================================


def t_save_window_trim_and_seam():
    """15s 续接：存档裁到 379 帧边界，seam_skip=3 写进元数据，Continue 透出 3。"""
    lat = make_latent(tokens=117, audio_t=660, seed=7)
    name = "seg2_pass1.safetensors"
    res = M.EasyH3LatentSave().run(
        lat, name, M.SCOPE_TAIL, 39,
        original_audio=make_audio(15.0), prompt=prompt_seg(True, 22),
    )
    out_lat, _ = res["result"]
    assert out_lat is lat, "透传不动"

    meta = M.read_latent_metadata(name)
    assert meta.get("seam_skip_frames") == "3", meta.get("seam_skip_frames")
    assert meta.get("window_frames") == "360"
    assert meta.get("content_end_frames") == "382"
    assert meta.get("archive_end_frames") == "379"

    # 存档本体：12 token（39 帧），止于第 112 个 token 边界（379 帧）
    (back,) = M.EasyH3LatentLoad().run(name, "error")
    bv, ba = M.split_av(back, "test")
    assert tuple(bv.shape) == (1, 24, 12, 8, 10), bv.shape
    # 音频 = 尾部 39 帧 + 最大接缝 16 帧余量 → 92 tick，止于内容止点 382 帧 = 637 tick
    assert tuple(ba.shape) == (1, 32, 2, 92), ba.shape
    orig_v = lat["samples"].tensors[0]
    orig_a = lat["samples"].tensors[1]
    assert torch.equal(bv, orig_v[:, :, 100:112]), "存档不是 [357,379) 帧对应的 token 段"
    assert torch.equal(ba, orig_a[..., 637 - 92:637]), "存档音频不是止于 637 tick 的最后 92 tick"

    # Continue 透出接缝
    p1, p2, enabled, seam = M.EasyH3Continue().run(True, name, "")
    assert enabled is True and seam == 3, (enabled, seam)


def t_save_seam_in_content_end():
    """prev_seam_skip=2：内容止点 = 承接 22 + 接缝 2 + 窗口 360 = 384 帧（与出片终点同口径）。

    存档裁到 379 帧（token 112，相位对齐），seam_skip=5 —— 下一段出片起点 = 379+5 = 384，
    恰好接在本段出片 [24,384) 终点上，不重复不缺失。
    """
    lat = make_latent(tokens=117, audio_t=660, seed=11)
    name = "seg3_pass1.safetensors"
    M.EasyH3LatentSave().run(
        lat, name, M.SCOPE_TAIL, 39,
        original_audio=make_audio(15.0), prev_seam_skip=2, prompt=prompt_seg(True, 22),
    )
    meta = M.read_latent_metadata(name)
    assert meta.get("content_end_frames") == "384", meta.get("content_end_frames")
    assert meta.get("archive_end_frames") == "379", meta.get("archive_end_frames")
    assert meta.get("seam_skip_frames") == "5", meta.get("seam_skip_frames")


def t_save_window_trim_full_scope():
    """Full latent + original_audio：整段裁到 token 边界 112（379 帧）+ 音频止于内容止点 637 tick。"""
    lat = make_latent(tokens=117, audio_t=660, seed=9)
    name = "seg2_full.safetensors"
    M.EasyH3LatentSave().run(lat, name, M.SCOPE_FULL, 39,
                             original_audio=make_audio(15.0), prompt=prompt_seg(True, 22))
    (back,) = M.EasyH3LatentLoad().run(name, "error")
    bv, ba = M.split_av(back, "test")
    assert tuple(bv.shape) == (1, 24, 112, 8, 10), bv.shape
    assert tuple(ba.shape) == (1, 32, 2, 637), ba.shape


def t_save_no_window_old_behavior():
    """不接 original_audio：老行为——尾部从 latent 末端切，无接缝簿记。"""
    lat = make_latent(tokens=117, audio_t=660, seed=11)
    name = "seg_old.safetensors"
    M.EasyH3LatentSave().run(lat, name, M.SCOPE_TAIL, 39)
    meta = M.read_latent_metadata(name)
    assert "seam_skip_frames" not in meta
    (back,) = M.EasyH3LatentLoad().run(name, "error")
    bv, _ = M.split_av(back, "test")
    assert torch.equal(bv, lat["samples"].tensors[0][:, :, -12:])


def t_save_window_exceeds_latent():
    """窗口超出 latent 长度（段长没对齐）→ 明确报错。"""
    lat = make_latent(tokens=24, audio_t=60, seed=13)  # 24 token ≈ 80 帧 < 382
    with expect_raise(ValueError, "超出本段 latent 长度"):
        M.EasyH3LatentSave().run(lat, "too_short.safetensors", M.SCOPE_TAIL, 39,
                                 original_audio=make_audio(15.0), prompt=prompt_seg(True, 22))


def t_continue_chain_head_seam_zero():
    """链首：Continue 关 → prev_seam_skip=0，不读盘。"""
    _, _, enabled, seam = M.EasyH3Continue().run(False, "", "")
    assert enabled is False and seam == 0


def t_continue_old_archive_no_meta():
    """老存档（无簿记）→ seam=0，行为退化。"""
    lat = make_latent(tokens=12, audio_t=65, seed=15)
    name = "old_archive.safetensors"
    M.EasyH3LatentSave().run(lat, name, M.SCOPE_TAIL, 39)
    _, _, _, seam = M.EasyH3Continue().run(True, name, "")
    assert seam == 0


# ============================================================
# TrimHead 头尾一体
# ============================================================


def _images(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 64, 64, 3, generator=g)


def t_trim_new_path_continuing():
    """续接 15s：跳过 22+3=25 帧，输出恰好 360 帧（画面窗口 [25,385)）。"""
    images = _images(396, seed=1)
    audio = {"waveform": torch.randn(1, 2, int(round(16.5 * SR))), "sample_rate": SR}
    win = make_audio(15.0)
    kept, out_audio = M.EasyH3TrimHead().run(
        images, audio, True, 24, original_audio=win, prev_seam_skip=3,
        prompt=prompt_seg(True, 22),
    )
    assert tuple(kept.shape) == (360, 64, 64, 3), kept.shape
    assert torch.equal(kept, images[25:385]), "裁的不是 [25,385) 帧"
    sr = SR
    off = int(round(25 / 24 * sr))
    end = int(round(385 / 24 * sr))
    assert int(out_audio["waveform"].shape[-1]) == end - off, int(out_audio["waveform"].shape[-1])


def t_trim_new_path_chain_head():
    """链首 + 窗口：不裁头，只裁尾到 360 帧。"""
    images = _images(362, seed=3)
    audio = {"waveform": torch.randn(1, 2, int(round(15.075 * SR))), "sample_rate": SR}
    kept, out_audio = M.EasyH3TrimHead().run(
        images, audio, False, 24, original_audio=make_audio(15.0), prev_seam_skip=0, prompt=None,
    )
    assert tuple(kept.shape) == (360, 64, 64, 3), kept.shape
    assert torch.equal(kept, images[:360])
    assert int(out_audio["waveform"].shape[-1]) == int(round(360 / 24 * SR))


def t_trim_old_path_unchanged():
    """不接 original_audio：老行为（链首透传 / 续接只裁头）。"""
    images = _images(374, seed=5)
    audio = {"waveform": torch.randn(1, 2, SR), "sample_rate": SR}
    kept, _ = M.EasyH3TrimHead().run(images, audio, False, 24, prompt=prompt_seg(True, 22))
    assert torch.equal(kept, images), "链首应原样透传"
    kept, out_audio = M.EasyH3TrimHead().run(images, audio, True, 24, prompt=prompt_seg(True, 22))
    assert tuple(kept.shape) == (374 - 22, 64, 64, 3)
    assert int(out_audio["waveform"].shape[-1]) == SR - int(round(22 / 24 * SR))


def t_trim_insufficient_frames():
    """解码帧数不足以覆盖 裁头+窗口 → 明确报错（段长没按规则对齐）。"""
    images = _images(300, seed=7)
    with expect_raise(ValueError, "没有按"):
        M.EasyH3TrimHead().run(images, {"waveform": torch.randn(1, 2, SR), "sample_rate": SR},
                               True, 24, original_audio=make_audio(15.0), prev_seam_skip=3,
                               prompt=prompt_seg(True, 22))


def t_trim_seam_zero_equals_old():
    """seam=0 的新路径与老路径裁头量一致（回归保障）。"""
    images = _images(374, seed=9)
    kept_new, _ = M.EasyH3TrimHead().run(
        images, {"waveform": torch.randn(1, 2, SR), "sample_rate": SR}, True, 24,
        original_audio=make_audio(14.583),  # 350 帧 → [22, 372)
        prev_seam_skip=0, prompt=prompt_seg(True, 22),
    )
    assert tuple(kept_new.shape) == (350, 64, 64, 3)
    assert torch.equal(kept_new, images[22:372])


# ============================================================
# Carry · 参考音频直通（audio + audio_vae）
# ============================================================


class StubAudioVAE:
    """stub 音频 VAE：encode([B, N, C]) → [B, 32, 2, round(N×40/sr)]（H3 音频 latent 4 维口径），确定可复算。"""

    audio_sample_rate = SR

    def __init__(self, seed=0):
        self.seed = seed

    def encode(self, x):
        n = int(x.shape[1])  # movedim(1,-1) 后第 1 维是采样点数
        ticks = int(round(n / float(SR) * 40))
        g = torch.Generator().manual_seed(self.seed + n)
        return torch.randn(x.shape[0], 32, 2, ticks, generator=g)


def _padded_audio(sec=15.0, seam=0, continuing=False):
    """经 EasyH3SegmentAudioPad 补齐的驱动音频（新契约：Carry 只编码、不再补齐）。"""
    prompt = prompt_seg(True) if continuing else None
    _, _, padded = S.EasyH3SegmentAudioPad().run(make_audio(sec), seam, prompt)
    return padded


def _expect_encoded(padded, slot_ticks, seed=3):
    """Carry 期望产出的音频 latent：stub 对驱动音频的编码，不足槽长补零 latent（对齐 fit_audio）。"""
    lat = StubAudioVAE(seed=seed).encode(padded["waveform"].movedim(1, -1))
    if int(lat.shape[-1]) < slot_ticks:
        pad = torch.zeros(*lat.shape[:-1], slot_ticks - int(lat.shape[-1]), dtype=lat.dtype)
        lat = torch.cat([lat, pad], dim=-1)
    return lat


def t_carry_audio_chain_head():
    """链首 + pad_audio：600 tick 波形编码后 latent 补零到 603 槽长，音频 mask 全 0，视频不动。"""
    lat = make_latent(tokens=107, audio_t=603, seed=21)
    marker = M.empty_latent("链首")
    padded = _padded_audio()
    out, _m = M.EasyH3LatentCarry().run(
        lat, marker, 22,
        pad_audio=padded, audio_vae=StubAudioVAE(seed=3),
    )
    v, a = M.split_av(out, "t")
    # 视频未被覆写
    assert torch.equal(v, lat["samples"].tensors[0])
    # 音频 = stub 对补齐音频的编码（600 tick）+ 尾部 3 tick 零 latent
    expect = _expect_encoded(padded, 603).to(a.dtype)
    assert tuple(a.shape) == (1, 32, 2, 603), a.shape
    assert torch.allclose(a, expect, atol=1e-5), "音频流不是补齐音频的编码+零 latent 补齐"
    assert int(expect[..., 600:].abs().max()) == 0, "尾部补的必须是零 latent"
    # 掩码：视频全 1，音频全 0
    mv, ma = out["noise_mask"].unbind()
    assert float(mv.min()) == 1.0 and float(mv.max()) == 1.0
    assert float(ma.abs().max()) == 0.0, "音频掩码必须全 0（整段锁死）"


def t_carry_audio_carrying():
    """续接 + pad_audio：头部 37 tick 覆写上段音频尾部；视频前缀承接；音频 mask 全 0。"""
    lat = make_latent(tokens=117, audio_t=660, seed=23)
    src = make_latent(tokens=12, audio_t=65, seed=25)
    padded = _padded_audio(seam=3, continuing=True)
    out, _m = M.EasyH3LatentCarry().run(
        lat, src, 22,
        pad_audio=padded, audio_vae=StubAudioVAE(seed=3),
    )
    v, a = M.split_av(out, "t")
    ov, oa = lat["samples"].tensors
    sv, sa = src["samples"].tensors
    # 视频前缀 7 token 被覆写
    assert torch.equal(v[:, :, :7], sv[:, :, -7:])
    assert torch.equal(v[:, :, 7:], ov[:, :, 7:])
    # 音频头部 37 tick = 上段音频尾部，其余 = 补齐音频编码（637 tick）+ 零 latent 补到 660
    assert torch.equal(a[..., :37], sa[..., -37:].to(a.dtype))
    assert torch.equal(a[..., 37:], _expect_encoded(padded, 660)[..., 37:].to(a.dtype))
    assert tuple(a.shape) == (1, 32, 2, 660)
    mv, ma = out["noise_mask"].unbind()
    assert float(ma.abs().max()) == 0.0


def t_carry_audio_without_vae():
    """接了 pad_audio 没接 audio_vae → 明确报错。"""
    lat = make_latent(tokens=107, audio_t=603, seed=27)
    padded = _padded_audio()
    with expect_raise(ValueError, "audio_vae"):
        M.EasyH3LatentCarry().run(lat, M.empty_latent("链首"), 22, pad_audio=padded)


def t_carry_audio_slice_too_long():
    """pad_audio 编码超音频槽长（段长没对齐）→ 裁到槽长并告警，不崩。"""
    lat = make_latent(tokens=24, audio_t=120, seed=29)  # 音频槽 120 tick = 3s
    padded = _padded_audio()  # 链首 15s → 600 tick，超出槽长
    out, _m = M.EasyH3LatentCarry().run(lat, M.empty_latent("链首"), 22,
                                     pad_audio=padded, audio_vae=StubAudioVAE(seed=3))
    _, a = M.split_av(out, "t")
    expect = _expect_encoded(padded, 120).to(a.dtype)
    assert tuple(a.shape) == (1, 32, 2, 120), a.shape
    assert torch.allclose(a, expect[..., :120], atol=1e-5), "超长编码应被裁到槽长"


def t_carry_audio_off_keeps_slice():
    """carry_audio=False + pad_audio：头部不覆写上段音频，仍整段锁死。"""
    lat = make_latent(tokens=117, audio_t=660, seed=31)
    src = make_latent(tokens=12, audio_t=65, seed=33)
    padded = _padded_audio(seam=3, continuing=True)
    out, _m = M.EasyH3LatentCarry().run(
        lat, src, 22, False,
        pad_audio=padded, audio_vae=StubAudioVAE(seed=3),
    )
    _, a = M.split_av(out, "t")
    expect = _expect_encoded(padded, 660).to(a.dtype)
    assert torch.allclose(a, expect, atol=1e-5), "carry_audio=False 时头部不应被上段音频覆写"


# ============================================================
# SegmentAudioPad 第三输出 audio（驱动音频补齐）
# ============================================================


def t_duration_padded_audio():
    """续接 15s（396 帧）：第三输出 = 头 42tick 静音（承接 22 + 接缝 3 = 25 帧）+ 切片原样（642 tick），不尾补。"""
    _, frames, padded = S.EasyH3SegmentAudioPad().run(make_audio(15.0), 3, prompt_seg(True))
    assert frames == 396
    wf = padded["waveform"]
    head_n = int(round(42 / 40.0 * SR))
    target_n = int(round(642 / 40.0 * SR))  # 头静音 42 tick + 切片 600 tick
    assert int(wf.shape[-1]) == target_n, int(wf.shape[-1])
    # 头部是承接区静音、切片原样在中段、尾部补齐
    assert float(wf[..., :head_n].abs().max()) == 0.0
    # 中段 = 切片原样，尾部无补齐
    assert float(wf[..., head_n: head_n + int(round(15.0 * SR))].abs().max()) > 0
    assert int(padded["sample_rate"]) == SR


def t_duration_padded_audio_chain_head():
    """链首 15s（362 帧）：头 0 静音，切片原样 600 tick 整（=老链 #216 行为），不尾补。"""
    _, frames, padded = S.EasyH3SegmentAudioPad().run(make_audio(15.0), 0, None)
    assert frames == 362
    target_n = int(round(600 / 40.0 * SR))  # = 15s 整
    assert int(padded["waveform"].shape[-1]) == target_n, int(padded["waveform"].shape[-1])
    assert float(padded["waveform"][: int(round(15.0 * SR))].abs().max()) > 0  # 无头部静音


def t_tick_at_frame_vs_grid():
    """帧→tick 换算必须分清两种口径。

    - `tick_at_frame`（新）：直接换算，不做 17k+5 网格对齐 —— 用于「任意帧位置 ↔ tick」。
    - `audio_tokens_for`（旧）：先对齐到 5+17n 网格 —— 只适用于本身就是合法段长的值。

    383 帧正是踩过坑的位置：网格口径得 632 tick（= 帧 379.2），比真实帧位早 3.8 帧
    （160 ms），存档音频因此比存档视频短一截，下一段承接时人声比嘴型早 160 ms。
    """
    assert M.tick_at_frame(383) == 638, M.tick_at_frame(383)
    assert M.audio_tokens_for(383) == 632, M.audio_tokens_for(383)
    # 合法段长上两者一致（承接帧 22 → 37 tick）
    assert M.tick_at_frame(22) == M.audio_tokens_for(22) == 37
    assert M.tick_at_frame(39) == M.audio_tokens_for(39) == 65
    # 任意帧位置：tick_at_frame 直接换算
    assert M.tick_at_frame(0) == 1  # 下限保护
    assert M.tick_at_frame(1) == 2   # round(1.667)
    assert M.tick_at_frame(24) == 40


def t_save_audio_cut_tick_exact():
    """存档音频必须覆盖到内容止点（384 帧 → 640 tick），而不是跟视频一起切在 archive_end。

    相位对齐后视频切点退到 379 帧（seam_skip=5），下一段音频承接区 = 内容帧 [379-22, 384)，
    这 5 帧的音频不在视频 token 里但必须在音频里；音频切到 tick_at_frame(384)=640 才对齐。
    """
    lat = make_latent(tokens=117, audio_t=660, seed=11)
    name = "seg3_tickexact.safetensors"
    M.EasyH3LatentSave().run(
        lat, name, M.SCOPE_TAIL, 39,
        original_audio=make_audio(15.0), prev_seam_skip=2, prompt=prompt_seg(True, 22),
    )
    meta = M.read_latent_metadata(name)
    assert meta.get("archive_end_frames") == "379", meta.get("archive_end_frames")
    (back,) = M.EasyH3LatentLoad().run(name, "error")
    _, ba = M.split_av(back, "test")
    orig_a = lat["samples"].tensors[1]
    cut = M.tick_at_frame(384)
    assert cut == 640, cut
    # 存档音频 = 尾部帧数 + 最大接缝 16 帧余量：39 帧 → tick_at_frame(55) = 92 tick
    assert tuple(ba.shape) == (1, 32, 2, 92), ba.shape
    assert torch.equal(ba, orig_a[..., cut - 92:cut]), "存档音频不是止于 640 tick 的最后 92 tick"


def t_carry_audio_head_matches_head_silence():
    """承接的音频覆写长度必须 = 本段头静音长度（接缝重叠 3 帧 → 25 帧 → 42 tick）。

    覆写少了 → 接缝处残留静音空洞（模型读成停顿 → 画面在接缝处僵一下）；
    覆写多了 → 会把切片开头盖成上段音频（吞字 + 音画错位）。
    接缝重叠帧数从上段存档元数据读（`_easy_seam_skip`），不需要图里再拉线。
    """
    lat = make_latent(tokens=117, audio_t=660, seed=23)
    src = make_latent(tokens=12, audio_t=65, seed=25)
    src["_easy_seam_skip"] = 3
    padded = _padded_audio(seam=3, continuing=True)

    # 头静音：SegmentAudioPad 造的头部静音 = tick_at_frame(承接 22 + 接缝 3) = 42 tick
    head_ticks = M.tick_at_frame(22 + 3)
    assert head_ticks == 42, head_ticks
    sr = int(padded["sample_rate"])
    head_samples = int(round(head_ticks / 40.0 * sr))
    assert float(padded["waveform"][..., :head_samples].abs().max()) == 0.0, "头静音不是整段零"
    assert float(padded["waveform"][..., head_samples:head_samples + 8].abs().max()) > 0.0, "头静音之后应立刻是切片"

    out, _m = M.EasyH3LatentCarry().run(
        lat, src, 22,
        pad_audio=padded, audio_vae=StubAudioVAE(seed=3),
    )
    v, a = M.split_av(out, "t")
    sa = src["samples"].tensors[1]
    enc = _expect_encoded(padded, 660).to(a.dtype)
    # 头部 42 tick 整段被上段音频尾部覆盖（无缝、无残留静音）
    assert torch.equal(a[..., :head_ticks], sa[..., -head_ticks:].to(a.dtype)), "承接长度不是 42 tick"
    # 头静音之后（tick 42 起）是本段切片，编码结果与源一致
    assert torch.equal(a[..., head_ticks:], enc[..., head_ticks:]), "承接之后应原样保留补齐音频"


def t_carry_audio_seam_zero_unchanged():
    """接缝重叠 = 0 时承接长度仍是 37 tick（与已验证的老行为一致，不引入回归）。"""
    lat = make_latent(tokens=117, audio_t=660, seed=23)
    src = make_latent(tokens=12, audio_t=65, seed=25)
    src["_easy_seam_skip"] = 0
    padded = _padded_audio(seam=0, continuing=True)
    out, _m = M.EasyH3LatentCarry().run(
        lat, src, 22,
        pad_audio=padded, audio_vae=StubAudioVAE(seed=3),
    )
    _, a = M.split_av(out, "t")
    sa = src["samples"].tensors[1]
    assert torch.equal(a[..., :37], sa[..., -37:].to(a.dtype))


ALL = [
    ("对齐助手 align_up_segment_frames", t_align_up),
    ("存档切点 seam_cut_for", t_seam_cut),
    ("resolve_continuing", t_resolve_continuing),
    ("SegmentAudioPad · 链首 15s", t_duration_chain_head),
    ("SegmentAudioPad · 续接 15s（接缝 3）", t_duration_continuing_15s),
    ("SegmentAudioPad · 续接 9s（极端段长）", t_duration_continuing_9s),
    ("SegmentAudioPad · 链首 9s", t_duration_chain_head_9s),
    ("SegmentAudioPad · 空音频报错", t_duration_bad_audio),
    ("Save · 裁档 + 簿记 + Continue 透传", t_save_window_trim_and_seam),
    ("Save · 内容止点含接缝", t_save_seam_in_content_end),
    ("Save · Full scope 裁档", t_save_window_trim_full_scope),
    ("Save · 不接窗口=老行为", t_save_no_window_old_behavior),
    ("Save · 窗口超出段长报错", t_save_window_exceeds_latent),
    ("Continue · 链首 seam=0", t_continue_chain_head_seam_zero),
    ("Continue · 老档无簿记", t_continue_old_archive_no_meta),
    ("TrimHead · 续接头尾一体", t_trim_new_path_continuing),
    ("TrimHead · 链首只裁尾", t_trim_new_path_chain_head),
    ("TrimHead · 老路径回归", t_trim_old_path_unchanged),
    ("TrimHead · 帧数不足报错", t_trim_insufficient_frames),
    ("TrimHead · seam=0 与老路径一致", t_trim_seam_zero_equals_old),
    ("Carry · 链首+补齐音频", t_carry_audio_chain_head),
    ("Carry · 续接+补齐音频", t_carry_audio_carrying),
    ("Carry · 缺 audio_vae 报错", t_carry_audio_without_vae),
    ("Carry · 切片超音频槽裁齐", t_carry_audio_slice_too_long),
    ("Carry · carry_audio=False 保持切片", t_carry_audio_off_keeps_slice),
    ("SegmentAudioPad · 补齐音频（续接）", t_duration_padded_audio),
    ("SegmentAudioPad · 补齐音频（链首）", t_duration_padded_audio_chain_head),
    ("帧→tick 换算 · 网格口径 vs 精确口径", t_tick_at_frame_vs_grid),
    ("Save · 音频切点与视频同轴", t_save_audio_cut_tick_exact),
    ("Carry · 承接长度 = 头静音长度", t_carry_audio_head_matches_head_silence),
    ("Carry · 接缝=0 承接长度不变", t_carry_audio_seam_zero_unchanged),
]

if __name__ == "__main__":
    print(f"== h3_segment 离线冒烟（{len(ALL)} 项）==")
    for name, fn in ALL:
        check(name, fn)
    print(f"== 完成：{len(ALL) - len(FAILED)}/{len(ALL)} 通过 ==")
    if FAILED:
        sys.exit(1)
