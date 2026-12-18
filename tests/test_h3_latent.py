"""H3 续接 latent 节点的离线冒烟测试（不需要启动 ComfyUI）。

跑法（用带 torch 的解释器）：

    D:\\AIGC\\ComfyUI-aki-v2.1\\ComfyUI-aki-v2.1\\python\\python.exe tests\\test_h3_latent.py

覆盖：保存→读取往返、门控（关=不读盘）、缺文件报错、路径安全、裁头（开/关）、
音频偏移、latent 结构校验。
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
_TMP = tempfile.mkdtemp(prefix="h3seg_test_")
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

FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception as e:  # noqa: BLE001
        FAILED.append((name, e))
        print(f"  FAIL {name}: {type(e).__name__}: {e}")
        traceback.print_exc()


def make_latent(t_tokens=7, h=8, w=10, audio_t=20):
    video = torch.randn(1, 24, t_tokens, h, w)
    audio = torch.randn(1, 32, 2, audio_t)
    return {"samples": NestedTensor([video, audio])}


def graph_with_carry(*frames_list):
    """构造一份「提交图」，只含承接节点 —— 供裁头/漂移节点自动读取帧数。"""
    return {f"carry{i}": {"class_type": "EasyH3LatentCarry", "inputs": {"frames": f}}
            for i, f in enumerate(frames_list)}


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


def t_save_load_roundtrip():
    save = M.EasyH3LatentSave()
    lat = make_latent()
    res = save.run(lat, "seg1_low.safetensors", M.SCOPE_FULL, 22)
    # run() 现在返回 {"ui": ..., "result": (...)}，供 ComfyUI 登记 history outputs
    out_lat, out_name = res["result"] if isinstance(res, dict) else res
    assert out_lat is lat, "Save 必须原样透传"
    assert out_name == "seg1_low.safetensors"
    path = os.path.join(_OUT, "seg1_low.safetensors")
    assert os.path.isfile(path), f"没有落盘：{path}"

    load = M.EasyH3LatentLoad()
    (back,) = load.run("seg1_low.safetensors", "error")
    v, a = M.split_av(back, "test")
    assert tuple(v.shape) == (1, 24, 7, 8, 10), v.shape
    assert tuple(a.shape) == (1, 32, 2, 20), a.shape
    assert torch.allclose(v, lat["samples"].tensors[0], atol=1e-6), "读回的视频张量不一致"


def t_save_tail_scope_slices():
    """默认档：只存尾部 —— 体积恒定，且留下的正是承接要读的那几个 token。"""
    v = torch.arange(1 * 24 * 12 * 8 * 10, dtype=torch.float32).reshape(1, 24, 12, 8, 10)
    a = torch.arange(1 * 32 * 2 * 65, dtype=torch.float32).reshape(1, 32, 2, 65)
    lat = {"samples": NestedTensor([v, a])}
    M.EasyH3LatentSave().run(lat, "tail_only.safetensors", M.SCOPE_TAIL, 22)

    (back,) = M.EasyH3LatentLoad().run("tail_only.safetensors", "error")
    bv, ba = M.split_av(back, "tail")
    assert tuple(bv.shape) == (1, 24, 7, 8, 10), f"尾部应为 7 个 token，实际 {bv.shape}"
    # 音频尾部 = 22 帧 + 最大接缝 16 帧余量 → tick_at_frame(38) = 63 tick
    assert tuple(ba.shape) == (1, 32, 2, 63), f"音频尾部应为 63，实际 {ba.shape}"
    assert torch.equal(bv, v[:, :, -7:]), "留下的不是原 latent 的最后 7 个 token"
    assert torch.equal(ba, a[..., -63:]), "音频尾部不对"

    tail_mb = os.path.getsize(os.path.join(_OUT, "tail_only.safetensors")) / 1048576
    M.EasyH3LatentSave().run(lat, "full_seg.safetensors", M.SCOPE_FULL, 22)
    full_mb = os.path.getsize(os.path.join(_OUT, "full_seg.safetensors")) / 1048576
    assert tail_mb < full_mb, f"尾部档应当更小：{tail_mb:.2f} vs {full_mb:.2f}"


def t_save_wide_then_narrow():
    """存宽取窄：存 39 帧（12 token），取用时按 22 帧（7 token）从尾部切，不损失任何精度。"""
    v = torch.arange(1 * 24 * 12 * 8 * 10, dtype=torch.float32).reshape(1, 24, 12, 8, 10)
    a = torch.arange(1 * 32 * 2 * 120, dtype=torch.float32).reshape(1, 32, 2, 120)
    lat = {"samples": NestedTensor([v, a])}
    M.EasyH3LatentSave().run(lat, "wide39.safetensors", M.SCOPE_TAIL, 39)

    (wide,) = M.EasyH3LatentLoad().run("wide39.safetensors", "error")
    wv, wa = M.split_av(wide, "wide")
    assert tuple(wv.shape) == (1, 24, 12, 8, 10), f"存 39 应为 12 token，实际 {wv.shape}"
    assert tuple(wa.shape) == (1, 32, 2, 92), wa.shape  # 39 帧 + 16 帧接缝余量 → tick_at_frame(55) = 92
    assert torch.equal(wv, v), "存 39 时应完整保留 12 枚 token"

    # 取 22：承接侧就是从读回的张量上切最后 video_tokens_for(22) 枚
    need = M.video_tokens_for(22)
    assert need == 7
    assert torch.equal(wv[:, :, -need:], v[:, :, -need:]), "从 39 存档里取 22 帧的切片不对"
    assert M.audio_tokens_for(22) == 37, "22 帧 = 36.67 tick → 37（floor 到 36 实测没能消掉多余音节，见 audio_tokens_for 注释）"
    assert torch.equal(wa[..., -37:], a[..., -37:])

    # 「存 22」得到的文件，内容应与「存 39 再取尾部 22」完全一致
    M.EasyH3LatentSave().run(lat, "narrow22.safetensors", M.SCOPE_TAIL, 22)
    (narrow,) = M.EasyH3LatentLoad().run("narrow22.safetensors", "error")
    nv, na = M.split_av(narrow, "narrow")
    assert torch.equal(nv, wv[:, :, -need:]), "存22 与 存39取22 的视频不一致"
    assert torch.equal(na, wa[..., -63:]), "存22 与 存39取22 的音频不一致（都带 16 帧接缝余量 → 63 tick）"


def t_save_tail_too_short_errors():
    lat = make_latent(t_tokens=2)
    with expect_raise(ValueError, "不足 7 个"):
        M.EasyH3LatentSave().run(lat, "too_short.safetensors", M.SCOPE_TAIL, 22)


def t_token_math():
    # 与 h3_frames.py 同口径：合法段长 5+17n；22 帧 → 7 token / 37 音频 tick
    assert M.align_tail_frames(22) == 22
    assert M.align_tail_frames(23) == 22
    assert M.align_tail_frames(39) == 39
    assert M.video_tokens_for(22) == 7
    assert M.video_tokens_for(39) == 12
    assert M.audio_tokens_for(22) == 37, "22 帧 = 36.67 tick → 37（floor 到 36 实测没能消掉多余音节，见 audio_tokens_for 注释）"
    assert M.audio_tokens_for(39) == 65
    assert M.audio_tokens_for(56) == 93, "56 帧 = 93.33 tick → 93"
    # 重叠帧数走「向下对齐」：必须与承接侧 while n % 17 != 5 完全一致
    assert M.align_overlap_frames(22) == 22
    assert M.align_overlap_frames(24) == 22, "整秒值 24 不在 17k+5 上，应落到 22"
    assert M.align_overlap_frames(38) == 22, "38 未达 39，不能向上取"
    assert M.align_overlap_frames(39) == 39
    assert M.align_overlap_frames(1) == 1


def t_read_from_input_first():
    import safetensors.torch as st

    v = torch.randn(1, 24, 7, 8, 10)
    a = torch.randn(1, 32, 2, 20)
    st.save_file({"video": v, "audio": a}, os.path.join(_IN, "from_input.safetensors"))
    (lat,) = M.EasyH3LatentLoad().run("from_input.safetensors", "error")
    vv, _ = M.split_av(lat, "t")
    assert torch.allclose(vv, v), "input/ 优先命中失败"


def t_gate_off_never_reads_disk():
    cont = M.EasyH3Continue()
    low, high, enabled, _seam = cont.run(False, "definitely_missing_low.safetensors", "definitely_missing_high.safetensors")
    assert M.is_empty_latent(low) and M.is_empty_latent(high), "关闭时必须是空标记"
    assert enabled is False, "第三个输出应回传开关本身"
    assert low["samples"] is None


def t_gate_on_loads_both():
    low, high, enabled, _seam = M.EasyH3Continue().run(True, "seg1_low.safetensors", "seg1_low.safetensors")
    assert not M.is_empty_latent(low) and not M.is_empty_latent(high)
    assert enabled is True
    M.split_av(low, "low")
    M.split_av(high, "high")


def t_gate_on_missing_file_errors():
    with expect_raise(ValueError, "未找到 latent"):
        M.EasyH3Continue().run(True, "nope_low.safetensors", "seg1_low.safetensors")


def t_gate_both_empty_errors():
    with expect_raise(ValueError, "都是空的"):
        M.EasyH3Continue().run(True, "", "")


def t_gate_single_pass_only():
    """单采工作流：只给一采，二采必须安静地退化成空标记而不是报错。"""
    p1, p2, enabled, _seam = M.EasyH3Continue().run(True, "seg1_low.safetensors", "")
    assert enabled is True
    assert not M.is_empty_latent(p1), "只填一采时一采必须真读进来"
    assert M.is_empty_latent(p2), "二采没填时必须是空标记（不承接），不能报错"
    M.split_av(p1, "pass1")

    p1, p2, _, _ = M.EasyH3Continue().run(True, "  ", "seg1_low.safetensors")
    assert M.is_empty_latent(p1), "只填二采时一采必须是空标记"
    assert not M.is_empty_latent(p2)

    # 纯空白也算没填 → 两路都空，报错
    with expect_raise(ValueError, "都是空的"):
        M.EasyH3Continue().run(True, "   ", "  ")


def t_path_traversal_rejected():
    with expect_raise(ValueError, "越界"):
        M.output_path_for("../evil.safetensors")
    with expect_raise(ValueError, "非法"):
        M.EasyH3LatentSave().run(make_latent(), "../evil.safetensors")
    with expect_raise(ValueError, "非法"):
        M.EasyH3LatentLoad().run("C:/windows/system32/x.safetensors", "error")


def t_bad_structure_rejected():
    bad = {"samples": torch.randn(1, 24, 7, 8, 10)}  # 不是 nested
    with expect_raise(ValueError, "nested"):
        M.EasyH3LatentSave().run(bad, "bad.safetensors")


def t_trim_head_off_passthrough():
    images = torch.rand(30, 8, 10, 3)
    audio = {"waveform": torch.randn(1, 2, 24000 * 2), "sample_rate": 24000}
    out_i, out_a = M.EasyH3TrimHead().run(images, audio, False, 24)
    assert out_i.shape[0] == 30 and out_a is audio


def t_trim_head_on():
    images = torch.rand(30, 8, 10, 3)
    sr = 24000
    audio = {"waveform": torch.randn(1, 2, sr * 2), "sample_rate": sr}
    out_i, out_a = M.EasyH3TrimHead().run(images, audio, True, 24, prompt=graph_with_carry(22))
    assert out_i.shape[0] == 8, f"应当裁掉 22 帧，实际 {out_i.shape}"
    expect = int(round(22 / 24.0 * sr))
    assert out_a["waveform"].shape[-1] == sr * 2 - expect, out_a["waveform"].shape
    assert audio["waveform"].shape[-1] == sr * 2, "不能就地修改输入音频"


def t_trim_head_too_short_errors():
    images = torch.rand(10, 8, 10, 3)
    audio = {"waveform": torch.randn(1, 2, 1000), "sample_rate": 24000}
    with expect_raise(ValueError, "不足以裁掉"):
        M.EasyH3TrimHead().run(images, audio, True, 24, prompt=graph_with_carry(22))


def t_trim_head_aligns_illegal():
    """承接节点填 24（整秒）时必须按 22 裁 —— 合法段长是 17k+5，24 会被向下对齐。"""
    images = torch.rand(40, 8, 10, 3)
    sr = 24000
    audio = {"waveform": torch.randn(1, 2, sr * 2), "sample_rate": sr}
    out_i, out_a = M.EasyH3TrimHead().run(images, audio, True, 24, prompt=graph_with_carry(24))
    assert out_i.shape[0] == 40 - 22, f"24 应被向下对齐成 22，实际裁到 {out_i.shape}"
    expect = int(round(22 / 24.0 * sr))
    assert out_a["waveform"].shape[-1] == sr * 2 - expect, out_a["waveform"].shape


def t_mmap_released():
    """读入后必须脱离 mmap，否则 Windows 上外部覆写同名文件会失败。"""
    (lat,) = M.EasyH3LatentLoad().run("seg1_low.safetensors", "error")
    path = os.path.join(_OUT, "seg1_low.safetensors")
    with open(path, "wb") as f:  # 能截断即说明没被钉住
        f.write(b"")
    assert os.path.getsize(path) == 0
    M.split_av(lat, "t")  # 原张量仍可用


def _src_latent(t_tokens=12, audio_t=65, h=8, w=10):
    """上段存档：每枚 token / tick 值唯一，便于定位覆写位置。"""
    v = torch.zeros(1, 24, t_tokens, h, w)
    for k in range(t_tokens):
        v[:, :, k] = float(k + 1)
    a = torch.zeros(1, 32, 2, audio_t)
    for k in range(audio_t):
        a[..., k] = float(k + 1)
    return {"samples": NestedTensor([v, a])}, v, a


def t_carry_passthrough_when_empty():
    tgt = make_latent(22, 8, 10, 80)
    marker = M.empty_latent("test")
    (out, _m) = M.EasyH3LatentCarry().run(tgt, marker, 22)
    assert out is tgt, "空标记时必须原样透传同一个对象"
    assert "noise_mask" not in out, "链首不应加 noise_mask"


def t_carry_overwrites_prefix():
    src, sv, sa = _src_latent()
    tgt = make_latent(22, 8, 10, 80)
    tv, _ = tgt["samples"].tensors
    tv = tv.clone()
    (out, _m) = M.EasyH3LatentCarry().run(tgt, src, 22)
    v, a = out["samples"].tensors
    assert tuple(v.shape) == (1, 24, 22, 8, 10), v.shape
    assert torch.equal(v[:, :, :7], sv[:, :, -7:]), "前 7 枚应是上段尾部 22 帧"
    assert torch.equal(v[:, :, 7:], tv[:, :, 7:]), "其余 token 应保持本段目标不变"

    vm, am = out["noise_mask"].tensors
    assert tuple(vm.shape) == (1, 1, 22, 1, 1), f"compact 视频遮罩形状不对：{vm.shape}"
    assert torch.allclose(vm.flatten()[:7], torch.tensor([1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0])), vm.flatten()[:7]
    assert torch.all(vm.flatten()[7:] == 1.0), "前缀之外应全 1"

    assert torch.equal(a[..., :37], sa[..., -37:]), "音频前 37 tick 应是上段尾部"
    assert tuple(am.shape) == (1, 1, 1, 80), f"compact 音频遮罩形状不对：{am.shape}"
    aw = am.flatten()[:37]
    assert torch.all(aw[:29] == 0.0), "音频深处的 tick 应保持硬锁"
    assert torch.allclose(aw[29:], torch.tensor([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])), \
        f"音频末端默认羽化 8 tick 应线性升到 1.0：{aw[29:]}"
    assert float(aw[-1]) == 1.0, "羽化最后一枚必须是 1.0，否则解锁处仍有台阶"
    assert torch.all(am.flatten()[37:] == 1.0)


def t_carry_audio_feather_math():
    assert M.prefix_feather_weights(37, 8)[-8:] == [(i + 1) / 8.0 for i in range(8)]
    assert M.prefix_feather_weights(37, 8)[-1] == 1.0
    assert M.prefix_feather_weights(37, 0) == [0.0] * 37, "feather=0 应退回整段硬锁"
    assert M.prefix_feather_weights(37, 99) == [(i + 1) / 37.0 for i in range(37)], "羽化超过前缀时整段递减"
    assert M.prefix_feather_weights(0, 8) == []
    # 音频与视频方向相反：视频末端是 0，音频末端是 1.0
    assert M.prefix_mask_weights(7, 4)[-1] == 0.0
    assert M.prefix_feather_weights(7, 4)[-1] == 1.0


def t_carry_hard_lock_and_audio_off():
    src, _, _ = _src_latent()
    tgt = make_latent(22, 8, 10, 80)
    ta = tgt["samples"].tensors[1].clone()
    (out, _m) = M.EasyH3LatentCarry().run(tgt, src, 22, False, "compact", 0)
    v, a = out["samples"].tensors
    vm, am = out["noise_mask"].tensors
    assert torch.all(vm.flatten()[:7] == 0.0), "taper=0 应硬锁整个前缀"
    assert torch.equal(a, ta), "carry_audio=False 时音频不应被改动"
    assert torch.all(am == 1.0), "不承接音频时要给一路全 1 遮罩"


def t_carry_full_mask_and_math():
    src, _, _ = _src_latent()
    tgt = make_latent(22, 8, 10, 80)
    (out, _m) = M.EasyH3LatentCarry().run(tgt, src, 22, True, "full", 4)
    vm, am = out["noise_mask"].tensors
    assert tuple(vm.shape) == (1, 1, 22, 8, 10), f"full 视频遮罩形状不对：{vm.shape}"
    assert tuple(am.shape) == (1, 1, 2, 80), f"full 音频遮罩形状不对：{am.shape}"
    want = torch.tensor([1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]).view(1, 1, 7, 1, 1)
    assert torch.allclose(vm[:, :, :7], want.expand(1, 1, 7, 8, 10))

    assert M.prefix_mask_weights(7, 4) == [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]
    assert M.prefix_mask_weights(7, 0) == [0.0] * 7
    assert M.prefix_mask_weights(7, 99) == [(7 - o - 1) / 7.0 for o in range(7)], "taper 超过前缀时应整段递减"
    assert M.tail_frame_span(7, 12) == 22, "12 枚里取尾 7 枚应覆盖 22 帧"
    assert M.tail_frame_span(12, 12) == 39
    assert M.frame_count_of_tokens(7) == 22


def t_carry_errors():
    tgt = make_latent(22, 8, 10, 80)
    src7, _, _ = _src_latent(t_tokens=7, audio_t=37)
    with expect_raise(ValueError, "不足以提供"):
        M.EasyH3LatentCarry().run(tgt, src7, 39)

    src_big, _, _ = _src_latent(h=9, w=12)
    with expect_raise(ValueError, "空间尺寸"):
        M.EasyH3LatentCarry().run(tgt, src_big, 22)

    src, _, _ = _src_latent()
    short = make_latent(5, 8, 10, 80)
    with expect_raise(ValueError, "装不下"):
        M.EasyH3LatentCarry().run(short, src, 22)


def t_drift_off_passthrough():
    lat = make_latent(22, 8, 10, 80)
    out, report = M.EasyH3DriftAnchor().run(lat, 0.0)
    assert out is lat, "strength=0 必须原样透传同一个对象"
    assert "_easy_anchor" not in out, "关闭时不该凭空产生锚点"
    assert "关" in report


def t_drift_establishes_then_corrects():
    """链首建锚点且不校正；第二段只拉回新 token，承接的 7 枚逐位不动。"""
    first = make_latent(22, 8, 10, 80)
    v0 = first["samples"].tensors[0].clone()
    out1, rep1 = M.EasyH3DriftAnchor().run(first, 0.5)
    assert "锚点建立" in rep1, rep1
    anchor = out1["_easy_anchor"]
    assert anchor[0].numel() == 24
    assert torch.equal(out1["samples"].tensors[0], v0), "链首不能改动本段 latent"

    second = make_latent(22, 8, 10, 80)
    v1 = second["samples"].tensors[0]
    v1 += 3.0  # 模拟逐段漂移：整体偏亮
    carried = v1[:, :, :7].clone()
    out2, rep2 = M.EasyH3DriftAnchor().run(
        second, 0.5, True, 3, {"samples": None, "_easy_anchor": anchor}, prompt=graph_with_carry(22)
    )
    v2 = out2["samples"].tensors[0]
    assert "漂移校正" in rep2, rep2
    assert torch.equal(v2[:, :, :7], carried), "承接的 7 枚必须逐位不变，否则接缝会移动"

    d = [(v2[:, :, k] - v1[:, :, k]).float().mean().item() for k in (7, 8, 9, 10)]
    assert abs(d[0]) < abs(d[1]) < abs(d[2]), f"渐变应逐枚增强：{d}"
    assert abs(d[2] - d[3]) < 1e-3, f"渐变结束后应达到全强度：{d}"
    before = v1[:, :, 7:].float().mean().item()
    after = v2[:, :, 7:].float().mean().item()
    assert abs(after) < abs(before), f"应朝锚点（均值 0）拉回：{before:.3f} → {after:.3f}"


def t_drift_carry_frames_same_as_carry_node():
    """漂移校正的 carry_frames 必须与承接节点**同口径**（向下对齐），否则会动到接缝。

    31 是典型分叉点：承接侧 `align_overlap_frames(31)` → 22 帧（7 token）；
    四舍五入的 `align_tail_frames(31)` → 39 帧（12 token）。若漂移节点误用后者，
    第 8~12 枚「被锁住」的 token 会被拉向锚点，接缝就跟着移了。
    """
    assert M.align_overlap_frames(31) == 22
    assert M.align_tail_frames(31) == 39, "两者必须在此分叉，否则本测试失去意义"
    for f in (22, 39, 56):
        assert M.align_overlap_frames(f) == f, f"{f} 本身合法，不该被改"

    first = make_latent(39, 8, 10, 80)
    out1, _ = M.EasyH3DriftAnchor().run(first, 0.5)
    anchor = out1["_easy_anchor"]

    second = make_latent(39, 8, 10, 80)
    second["samples"].tensors[0] += 3.0
    carried = second["samples"].tensors[0][:, :, :7].clone()
    _, rep = M.EasyH3DriftAnchor().run(
        second, 0.5, True, 0, {"samples": None, "_easy_anchor": anchor}, prompt=graph_with_carry(31)
    )
    assert "（22 帧）" in rep, f"31 应向下对齐成 22 帧，报告须显示对齐后的值：{rep}"
    assert "跳过承接 7 token" in rep, f"应对齐到承接侧锁的 7 枚：{rep}"
    assert torch.equal(second["samples"].tensors[0][:, :, :7], carried), \
        "承接的 7 枚仍须逐位不变"

    # 帧数只该有一个输入：Carry.frames。另两个节点不能再暴露帧数参数，否则又是三处手工同步
    assert M.DEFAULT_CARRY_FRAMES == 22
    carry_req = M.EasyH3LatentCarry.INPUT_TYPES()["required"]
    trim_req = M.EasyH3TrimHead.INPUT_TYPES()["required"]
    drift_req = M.EasyH3DriftAnchor.INPUT_TYPES()["required"]
    assert "frames" in carry_req, "承接节点是唯一输入源"
    assert "frames" not in trim_req, "裁头不该再有帧数输入（自动跟随）"
    assert "carry_frames" not in drift_req, "漂移不该再有帧数输入（自动跟随）"
    for cls in (M.EasyH3TrimHead, M.EasyH3DriftAnchor):
        assert cls.INPUT_TYPES().get("hidden", {}).get("prompt") == "PROMPT", \
            f"{cls.__name__} 必须声明 hidden PROMPT 才能读到承接节点"


def t_carry_frames_single_source():
    """帧数只有一个来源：TrimHead / DriftAnchor 运行时读图里的 Carry，忽略自己那份。"""
    def graph(*frames_list):
        return {str(i): {"class_type": "EasyH3LatentCarry", "inputs": {"frames": f}}
                for i, f in enumerate(frames_list)}

    assert M.resolve_carry_frames(graph(39), 22) == 39, "应以图里的值为准，而不是自己填的"
    assert M.resolve_carry_frames(graph(22, 22), 39) == 22, "一采/二采同值时取它"
    assert M.resolve_carry_frames(graph(31), 22) == 22, "非合法值按承接侧规则向下对齐"
    assert M.resolve_carry_frames({}, 22) == 22, "图里无承接节点 → 兜底"
    assert M.resolve_carry_frames(None, 22) == 22, "单独跑子图（无 prompt）→ 兜底"
    assert M.resolve_carry_frames({}, 0) == 0, "兜底 0 = 不承接"
    with expect_raise(ValueError, "不一致"):
        M.resolve_carry_frames(graph(22, 39), 22)

    # TrimHead：enabled 时按图里的 39 裁，而不是自己填的 22
    imgs = torch.zeros(60, 4, 4, 3)
    aud = {"waveform": torch.zeros(1, 2, 48000), "sample_rate": 24000}
    kept, trimmed = M.EasyH3TrimHead().run(imgs, aud, True, 24, prompt=graph(39))
    assert int(kept.shape[0]) == 21, f"60 帧应按图里的 39 裁，剩 21，实际 {kept.shape[0]}"
    assert int(trimmed["waveform"].shape[-1]) == 48000 - 39000, "音频偏移应按 39 帧换算"

    # 图里没有 Carry → 宁可不动，也不误裁
    kept2, aud2 = M.EasyH3TrimHead().run(imgs, aud, True, 24, prompt={})
    assert int(kept2.shape[0]) == 60, f"找不到承接节点时不该裁，实际剩 {kept2.shape[0]}"
    assert aud2 is aud, "画面不裁时音频也不该动"

    # DriftAnchor：图里有 22 → 跳过 7 token
    first = make_latent(39, 8, 10, 80)
    out1, _ = M.EasyH3DriftAnchor().run(first, 0.5)
    anchor = out1["_easy_anchor"]
    second = make_latent(39, 8, 10, 80)
    second["samples"].tensors[0] += 3.0
    carried = second["samples"].tensors[0][:, :, :7].clone()
    _, rep = M.EasyH3DriftAnchor().run(
        second, 0.5, True, 0, {"samples": None, "_easy_anchor": anchor}, prompt=graph(22)
    )
    assert "跳过承接 7 token（22 帧）" in rep, rep
    assert torch.equal(second["samples"].tensors[0][:, :, :7], carried), "承接的 7 枚仍须逐位不变"


def t_drift_anchor_roundtrip():
    """锚点必须随 latent 文件落盘，否则「一次跑一段」的闭环会断。"""
    lat = make_latent(22, 8, 10, 80)
    out, _ = M.EasyH3DriftAnchor().run(lat, 0.5)
    anchor = out["_easy_anchor"]
    M.EasyH3LatentSave().run(out, "with_anchor.safetensors", M.SCOPE_TAIL, 22)
    (back,) = M.EasyH3LatentLoad().run("with_anchor.safetensors", "error")
    assert "_easy_anchor" in back, "锚点必须跟着文件一起存"
    m, s = back["_easy_anchor"]
    assert torch.allclose(m, anchor[0], atol=1e-6), "锚点 mean 读回不一致"
    assert torch.allclose(s, anchor[1], atol=1e-6), "锚点 std 读回不一致"

    # 不带锚点的老文件，读出来不能凭空多一个
    M.EasyH3LatentSave().run(make_latent(22, 8, 10, 80), "no_anchor.safetensors", M.SCOPE_TAIL, 22)
    (plain,) = M.EasyH3LatentLoad().run("no_anchor.safetensors", "error")
    assert "_easy_anchor" not in plain, "无锚点文件不该被塞进锚点"


def t_registry_and_locales():
    for k in ("EasyH3LatentSave", "EasyH3LatentLoad", "EasyH3Continue", "EasyH3TrimHead",
              "EasyH3LatentCarry", "EasyH3DriftAnchor"):
        assert k in M.NODE_CLASS_MAPPINGS, k
        assert k in M.NODE_DISPLAY_NAME_MAPPINGS, k
        cls = M.NODE_CLASS_MAPPINGS[k]
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES), k
        assert hasattr(cls, cls.FUNCTION), k

    # 保存节点是链路终点：必须是输出节点，否则 /prompt 直接 400 prompt_no_outputs
    assert M.NODE_CLASS_MAPPINGS["EasyH3LatentSave"].OUTPUT_NODE is True
    for k in ("EasyH3LatentLoad", "EasyH3Continue", "EasyH3TrimHead", "EasyH3DriftAnchor"):
        assert not getattr(M.NODE_CLASS_MAPPINGS[k], "OUTPUT_NODE", False), k

    import json

    for lang in ("zh", "en"):
        p = os.path.join(PKG_DIR, "locales", lang, "main.json")
        d = json.load(open(p, encoding="utf-8"))["nodeDefs"]
        for k in M.NODE_CLASS_MAPPINGS:
            assert k in d, f"{lang} 缺 {k}"
        # locale 里的 input key 必须真实存在（防拼写漂移）
        for k, cls in M.NODE_CLASS_MAPPINGS.items():
            spec = cls.INPUT_TYPES()
            real = set(spec.get("required", {})) | set(spec.get("optional", {}))
            for name in d[k].get("inputs", {}):
                assert name in real, f"{lang}.{k}.inputs 里的 {name} 不存在于 INPUT_TYPES"


class _FakeModel:
    """install_h3_dynamic_mask 的最小 MODEL 桩：记录 clone / 掩码函数 / wrapper。"""

    def __init__(self):
        self.model_options = {}
        self.model = self
        self.cloned = 0
        self.wrappers = []

    def clone(self):
        m = _FakeModel()
        m.model_options = dict(self.model_options)
        m.cloned = 1
        return m

    def set_model_denoise_mask_function(self, fn):
        self.model_options["denoise_mask_function"] = fn

    def add_wrapper_with_key(self, mp, key, fn):
        self.wrappers.append((key, fn))

    def _denoise_mask_values(self, mask, shapes):
        return {}


def t_dynamic_mask_weights():
    """动态掩码：每步按 release=下一个sigma/当前sigma 重写前缀权重（远端自由、贴缝锁死）。"""
    import comfy.utils as cu

    shapes = [(1, 24, 22, 8, 10), (1, 32, 2, 80)]
    packed, _ = cu.pack_latents([torch.ones(1, 24, 22, 8, 10), torch.ones(1, 32, 2, 80)])
    state = M.H3DynamicMaskState(None, shapes, 7, [1.0, 0.9, 0.5, 0.0])
    out = state.update(torch.tensor([1.0]), packed.clone())
    v, a = cu.unpack_latents(out, shapes)
    want = torch.linspace(0.9, 0.0, 7).view(1, 1, 7, 1, 1).expand(1, 24, 7, 8, 10)
    assert torch.allclose(v[:, :, :7], want), f"前缀权重应为 linspace(release→0)：{v[0, 0, :7, 0, 0]}"
    assert torch.all(v[:, :, 7:] == 1.0), "前缀之外不该被改"
    assert torch.all(a == 1.0), "音频掩码不动（沿用 Carry 写入的整段锁死）"
    assert abs(state.release - 0.9) < 1e-6

    # 最后一步 sigma→0：release=0 → 整段前缀锁死
    out2 = state.update(torch.tensor([0.0]), packed.clone())
    v2, _ = cu.unpack_latents(out2, shapes)
    assert torch.all(v2[:, :, :7] == 0.0), "sigma=0 时 release=0，前缀应全锁死"


def t_carry_dynamic_mask_install():
    """接了 model+sigmas 才启用动态掩码；只接一半/不接时原样退回（老行为）。"""
    src, _, _ = _src_latent()
    tgt = make_latent(22, 8, 10, 80)
    fm = _FakeModel()
    sig = torch.tensor([1.0, 0.9, 0.5, 0.0])
    out, m = M.EasyH3LatentCarry().run(tgt, src, 22, True, "compact", 0, 8, None, None, fm, sig)
    assert m is not fm and m.cloned == 1, "应返回 clone 后的 MODEL"
    assert callable(m.model_options.get("denoise_mask_function")), "应装上动态掩码回调"
    assert m.wrappers and m.wrappers[0][0] == "easy_h3_dynamic_mask", m.wrappers

    _o2, m2 = M.EasyH3LatentCarry().run(tgt, src, 22, True, "compact", 0, 8, None, None, None, None)
    assert m2 is None
    _o3, m3 = M.EasyH3LatentCarry().run(tgt, src, 22, True, "compact", 0, 8, None, None, fm, None)
    assert m3 is fm, "只接一半时退回未 patch 的 model"


def t_save_embedded_drift():
    """LatentSave 内嵌漂移校正：链首立锚点、后续段只拉回新 token、strength=0 原样透传。"""
    first = make_latent(39, 8, 10, 80)
    res = M.EasyH3LatentSave().run(first, "drift_seg1.safetensors", M.SCOPE_TAIL, 39, 0.5, 3,
                                   None, 0, None, graph_with_carry(39))
    out, _ = res["result"]
    anchor = out.get("_easy_anchor")
    assert anchor is not None and anchor[0].numel() == 24, "链首应建立锚点"

    second = make_latent(39, 8, 10, 80)
    second["samples"].tensors[0] += 3.0
    carried = second["samples"].tensors[0][:, :, :12].clone()
    res2 = M.EasyH3LatentSave().run(second, "drift_seg2.safetensors", M.SCOPE_TAIL, 39, 0.5, 3,
                                    None, 0, {"samples": None, "_easy_anchor": anchor},
                                    graph_with_carry(39))
    out2, _ = res2["result"]
    v2 = out2["samples"].tensors[0]
    assert torch.equal(v2[:, :, :12], carried), "承接的 12 枚必须逐位不变"
    assert abs(v2[:, :, 12:].float().mean().item()) < abs(second["samples"].tensors[0][:, :, 12:].float().mean().item()) - 0.5, \
        "新生成的 token 应被拉回锚点分布"

    res3 = M.EasyH3LatentSave().run(second, "drift_seg3.safetensors", M.SCOPE_TAIL, 39)
    assert res3["result"][0] is second, "strength=0（默认）必须原样透传同一对象"

    # 上游已挂漂移校正节点（latent 带锚点）→ 跳过，不重复校正
    res4 = M.EasyH3LatentSave().run(out2, "drift_seg4.safetensors", M.SCOPE_TAIL, 39, 0.5, 3,
                                    None, 0, None, graph_with_carry(39))
    assert res4["result"][0] is out2, "带锚点的 latent 不该被再次校正"


def main():
    print(f"临时目录：{_TMP}")
    # 顺序有意义：先产生 seg1_low.safetensors，后面的门控/脱 mmap 才有文件可读
    order = [
        t_save_load_roundtrip,
        t_save_tail_scope_slices,
        t_save_wide_then_narrow,
        t_save_tail_too_short_errors,
        t_token_math,
        t_read_from_input_first,
        t_gate_off_never_reads_disk,
        t_gate_on_loads_both,
        t_gate_on_missing_file_errors,
        t_gate_both_empty_errors,
        t_gate_single_pass_only,
        t_path_traversal_rejected,
        t_bad_structure_rejected,
        t_trim_head_off_passthrough,
        t_trim_head_on,
        t_trim_head_aligns_illegal,
        t_trim_head_too_short_errors,
        t_carry_passthrough_when_empty,
        t_carry_overwrites_prefix,
        t_carry_hard_lock_and_audio_off,
        t_carry_audio_feather_math,
        t_carry_full_mask_and_math,
        t_carry_errors,
        t_dynamic_mask_weights,
        t_carry_dynamic_mask_install,
        t_save_embedded_drift,
        t_drift_off_passthrough,
        t_drift_establishes_then_corrects,
        t_drift_carry_frames_same_as_carry_node,
        t_carry_frames_single_source,
        t_drift_anchor_roundtrip,
        t_registry_and_locales,
        t_mmap_released,  # 会清空 seg1_low，放最后
    ]
    for fn in order:
        check(fn.__name__[2:], fn)
    print()
    if FAILED:
        print(f"❌ {len(FAILED)} 项失败")
        for n, e in FAILED:
            print(f"   - {n}: {e}")
        sys.exit(1)
    print("✅ 全部通过")


if __name__ == "__main__":
    main()
