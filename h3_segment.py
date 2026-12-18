"""H3 分段节奏节点：段长计算（音频驱动）+ 驱动音频补齐。

以前这部分簿记散在工作流里：切片秒数 → 数学节点算帧数 → 对齐 17k+5 → 头部静音
EmptyAudio → Concat → 尾部静音 → Concat，一堆节点只为了「视频长度 = 音频长度」。
自研节点直接「听」音频，现场测时长、自己算，工作流只留一根线：

    切片音频 ──→ EasyH3SegmentAudioPad ──→ duration/frames ──→ 视频长度输入
                  （是否续接 / 接缝重叠，通过 hidden PROMPT 读图里的
                   EasyH3Continue.enabled、EasyH3LatentCarry.frames 与
                   prev_seam_skip 输入，不必再拉 BOOLEAN 连线）
    切片音频 ──→ EasyH3SegmentAudioPad ──→ duration/frames + 补齐后的驱动音频 audio

**段长对齐规则**（为什么不是简单的「向上对齐 17k+5」）：

    需要的总帧数 = 承接帧 + 上段接缝重叠帧 + 音频窗口帧

上段存档被 `EasyH3LatentSave` 裁到「承接帧 + 窗口帧」结束时刻**向下**的最近 token
边界，落下的差值（0~16 帧）记在存档元数据 `seam_skip_frames`，经 `EasyH3Continue`
的 `prev_seam_skip` 输出传到本段。本段出片要精确跳过这些帧（上段成片已经播过），
所以采样总长必须把它们算进去，否则窗口尾部的帧会被截掉。链首（无续接）两项都是
0，总长就是窗口帧向上对齐——与旧工作流 `max(5, round(秒×24))` 再对齐的行为一致。

**音频补齐规则**（与旧数学链逐式一致）：

    头部静音 = 续接时 `audio_tokens_for(承接帧)` tick（22 帧 → 37 tick = 0.925s），链首 0
    目标总长 = round(total_frames × 5/3) / 40 秒（= 视频音频槽的 tick 数）
    尾部静音 = max(0, 目标总长 − 0.001 − 头部 − 切片)

"""
from __future__ import annotations

import logging

from h3_latent import (  # noqa: F401 - 对外再导出，测试/工作流侧一个 import 拿全
    CATEGORY,
    DEFAULT_CARRY_FRAMES,
    align_tail_frames,
    audio_tokens_for,
    resolve_carry_frames,
    resolve_continuing,
    tick_at_frame,
)

FPS = 24
TICKS_PER_SEC = 40
# 段长下限：与旧对齐节点 max(5, round(秒×24)) 的 5 秒下限同口径
MIN_SEGMENT_FRAMES = 120


def align_up_segment_frames(frames: int) -> int:
    """把帧数**向上**对齐到合法段长 5+17n（段长只能向上取，不能向下切掉音频窗口）。

    带旧对齐节点的 5 秒下限（`max(5, round(秒×24))` 同口径）。
    """
    need = max(MIN_SEGMENT_FRAMES, int(frames))
    if need <= 5:
        return 5
    k = -(-(need - 5) // 17)  # ceil
    return 5 + 17 * max(1, k)


def measure_window_frames(audio: dict) -> tuple:
    """测 AUDIO 的窗口帧数。返回 `(window_frames, slice_sec)`；音频非法时抛 ValueError。"""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        raise ValueError("[easy-ui] 音频输入为空，无法测量段长（本工作流的段长由切片音频驱动）")
    sr = int(audio.get("sample_rate") or 0)
    wf = audio["waveform"]
    if sr <= 0 or int(wf.ndim) < 1:
        raise ValueError(f"[easy-ui] 音频采样率/波形非法：sample_rate={audio.get('sample_rate')}")
    slice_sec = int(wf.shape[-1]) / float(sr)
    return max(1, round(slice_sec * float(FPS))), slice_sec


class EasyH3SegmentAudioPad:
    """按切片音频算本段提交时长 + 装配驱动音频：视频长度由音频决定，单一事实来源。

    输入切片音频（如人声分离后的那路 AUDIO），输出：

    | 输出 | 接哪里 |
    |---|---|
    | `duration` | 视频长度输入（接受秒的 FLOAT 输入口） |
    | `frames` | 视频长度输入（接受帧数的 INT 输入口） |
    | `pad_audio` | 驱动音频口（头部承接区静音 + 切片原样，不尾补；不足槽长由 Carry 在 latent 层补零） |

    第三输出 `pad_audio`（头部承接区静音 + 切片原样，不做尾补）直接喂两处：
    条件节点（MiniMaxH3ReferenceToVideo 的 ref_audios）与 `EasyH3LatentCarry.pad_audio`。

    是否续接 / 承接帧数通过 hidden PROMPT 读图里的 `EasyH3Continue` / `EasyH3LatentCarry`
    （与裁头节点同一来源），`prev_seam_skip` 接 `EasyH3Continue` 的同名输出——这三项
    一起决定「承接帧 + 接缝重叠 + 窗口帧」的总需求，再向上对齐 17k+5。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "本段驱动音频切片（人声分离后那路）。视频长度 = 音频长度（向上对齐段长网格）"}),
            },
            "optional": {
                "prev_seam_skip": ("INT", {"default": 0, "min": 0, "max": 64,
                                           "tooltip": "上段存档的接缝重叠帧数（接 EasyH3Continue.prev_seam_skip）。"
                                                      "本段出片要跳过它们，采样总长必须把它们算进去"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("FLOAT", "INT", "AUDIO")
    RETURN_NAMES = ("duration", "frames", "pad_audio")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("按切片音频计算本段提交时长/帧数（向上对齐 17k+5，自动计入续接承接帧与上段接缝重叠帧），"
                   "并输出补齐头尾静音后的驱动音频。视频长度由音频决定，工作流不再需要补齐节点。")

    @staticmethod
    def _pad_drive_audio(torch, audio, head_ticks):
        """头部承接区静音 + 切片原样。

        **不做尾部补齐**：老工作流（#213/#214/#215 AudioConcat 链）的尾静音按
        max(0, 10.075s − 0.001 − 总长) 计算，对 ≥10s 的切片恒为 0——即参考音频
        conditioning 与驱动音频编码的都是「头静音 + 切片」原长。尾部不足音频槽长的
        部分由 Carry 在 **latent 层补零**（对齐 LTXVConcatAVLatent.fit_audio 行为），
        而不是在波形层补零再编码（VAE 对零波形的输出并非零 latent，两者喂给模型的
        锁死区内容不同——同 seed 下足以让整段采样轨迹分叉，造成外观漂移）。
        """
        waveform = audio["waveform"]
        sr = int(audio.get("sample_rate") or 0)
        if sr <= 0:
            raise ValueError(f"[easy-ui] 音频采样率非法：{audio.get('sample_rate')}")
        head_n = int(round(head_ticks / 40.0 * sr))
        parts = []
        if head_n > 0:
            parts.append(torch.zeros(*waveform.shape[:-1], head_n, dtype=waveform.dtype, device=waveform.device))
        parts.append(waveform)
        out_wave = torch.cat(parts, dim=-1) if len(parts) > 1 else waveform
        out = dict(audio)
        out["waveform"] = out_wave
        return out, head_n, 0, sr

    def run(self, audio, prev_seam_skip=0, prompt=None):
        try:
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"[easy-ui] 本节点需要 torch（ComfyUI 自带）：{exc}") from exc

        window_frames, slice_sec = measure_window_frames(audio)
        seam = max(0, int(prev_seam_skip or 0))

        continuing = resolve_continuing(prompt, default=False)
        carry = resolve_carry_frames(prompt, DEFAULT_CARRY_FRAMES) if continuing else 0

        need = int(carry) + seam + int(window_frames)
        total = align_up_segment_frames(need)
        duration = total / float(FPS)

        # 驱动音频补齐：只加头部承接区静音，不做尾补——尾部不足槽长的部分由 Carry 在
        # latent 层补零（对齐老工作流 fit_audio 行为）。
        # 头静音必须覆盖「承接帧 + 接缝重叠」整段（与 EasyH3TrimHead 的裁头口径一致）：
        # TrimHead 会裁掉前 carry+seam 帧，头静音若只算 carry，切片开头 seam 对应的
        # 几十毫秒台词会被裁掉（听感吞字、口型错位）。
        head_frames = carry + seam
        # ⚠ 不能用 audio_tokens_for()：它内部会先 align_tail_frames 对齐到 5+17n 网格
        # （25 帧 → 22 → 37 tick），头静音会被拉短。这里必须用 tick_at_frame()：
        # 直接按帧→tick 换算，保证 head_n ≥ TrimHead 的裁剪时长（head_skip/24×sr），
        # 否则切片开头会被吃掉几十毫秒。
        # 同一函数也被 EasyH3LatentCarry 用来算「音频承接长度」——两边必须逐 tick 相等，
        # 否则接缝处会残留静音空洞（模型读成停顿 → 画面抖动），见 Carry 的注释。
        head_ticks = tick_at_frame(head_frames) if head_frames > 0 else 0
        padded, head_n, tail_n, sr = self._pad_drive_audio(torch, audio, head_ticks)

        logging.info(
            "[easy-ui] EasyH3SegmentAudioPad：切片 %.3fs → 窗口 %d 帧；续接=%s（承接 %d 帧）"
            " + 接缝重叠 %d 帧 → 总需求 %d 帧 → 对齐段长 %d 帧（%.4fs）"
            " ｜ 驱动音频 %.3fs（头静音 %.3fs/%d tick，音频槽 %d tick 不足部分 latent 补零）",
            slice_sec, window_frames, continuing, carry, seam, need, total, duration,
            int(padded["waveform"].shape[-1]) / float(sr), head_n / float(sr), head_ticks,
            round(total * 5 / 3),
        )
        return (duration, total, padded)


NODE_CLASS_MAPPINGS = {
    "EasyH3SegmentAudioPad": EasyH3SegmentAudioPad,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EasyH3SegmentAudioPad": "H3 分段 · 段长计算 + 音频补齐",
}
