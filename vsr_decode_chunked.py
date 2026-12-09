"""VSR Decode (分段)：RelayVSR 解码器的内存友好版。

问题
----
内置 VSRDecode 走 RelayFlash.decode()，入口处一次性
``torch.empty([1, 3, 总帧数, 4H, 4W])``。
4x 时每帧约 ``3*4H*4W*4`` 字节（1080p 源约 400MB/帧），
8 秒 720p 就要 36GB，长视频必然 DefaultCPUAllocator OOM。

原理
----
decode() 内部按「相邻关键帧对」逐窗处理：
每个窗口用首尾两个关键帧做条件，history 每窗重新初始化，
``start`` 就是上一个窗口的 ``end``，窗口之间没有跨窗状态。
因此把 ``samples`` 和 ``images`` 按关键帧对切开单独调用 decode，
结果与整段解码逐帧一致，而峰值内存只跟一个窗口（默认 16 帧）有关。

编码参数
--------
与内置 CreateVideo / SaveVideo 同语义、同取值：
``format`` / ``codec`` / ``bit_depth`` / ``color_space`` / ``chroma_subsampling`` / ``crf``。
``color_space`` 是「描述输入图像的色彩空间」，只设编码元数据与位深，
不做 SDR→HDR 的色调映射（与 CreateVideo 一致）。

输出
----
``video``     已写好的成片（VIDEO），可直接预览
``file_path`` 成片绝对路径（STRING）
文件已经落盘，不需要再接 SaveVideo。
"""
from __future__ import annotations

import contextlib
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
import torch
from tqdm.auto import tqdm

import comfy.model_management
import comfy.utils
import folder_paths
from comfy.ldm.wan.model_vsr import relay_keyframes
from comfy_api.input_impl import VideoFromFile
from ffmpeg_utils import ffmpeg_exe



# ---------------------------------------------------------------- 进度条接管

class _NoopBar:
    """占位进度条：decode() 内部会给每个窗口建一个 0..16 的进度条。"""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, *args, **kwargs):
        pass

    def update_absolute(self, *args, **kwargs):
        pass

    def set_postfix_str(self, *args, **kwargs):
        pass


@contextlib.contextmanager
def _silence_inner_progress():
    """临时屏蔽 decode() 内部的单窗口进度条。

    不屏蔽的话：控制台会刷 N 遍 0/16→16/16，UI 节点进度条也会被重置成
    单窗口的百分比，整体进度完全看不出来。
    """
    real_pb, real_tr = comfy.utils.ProgressBar, comfy.utils.model_trange
    comfy.utils.ProgressBar = _NoopBar
    comfy.utils.model_trange = lambda *a, **k: _NoopBar()
    try:
        yield
    finally:
        comfy.utils.ProgressBar = real_pb
        comfy.utils.model_trange = real_tr


# ---------------------------------------------------------------- 音轨

def _write_wav(path, audio):
    """把 ComfyUI 的 AUDIO dict 写成 16bit PCM wav，供 ffmpeg 合流。"""
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    w = wav[0].detach().cpu().float()
    if w.dim() == 1:
        w = w.unsqueeze(0)
    w = w.clamp(-1.0, 1.0).numpy()[:2]          # [C, T]，最多双声道
    pcm = (w.T * 32767.0).astype(np.int16)       # [T, C]
    with wave.open(path, "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- 编码参数

def _resolve_container(fmt, codec):
    """容器：prores 只能 mov；h264 不能 webm；其余按用户选择。"""
    if codec == "prores":
        return "mov"
    c = fmt if fmt in ("mp4", "mov", "webm") else ("webm" if codec == "av1" else "mp4")
    if codec == "h264" and c == "webm":
        c = "mp4"
    return c


def _resolve_depth(bit_depth, color_space):
    if bit_depth == "auto":
        return 10 if color_space in ("HDR", "HDR PQ") else 8
    return int(bit_depth)


def _pix_fmt(codec, depth, chroma):
    chroma = chroma if chroma in ("444", "422", "420") else "420"
    if codec == "prores":
        # ProRes 固定 10bit，4:2:2 或 4:4:4
        return "yuv444p10le" if chroma == "444" else "yuv422p10le"
    if codec == "av1":
        # SVT-AV1 只支持 4:2:0（422/444 会被静默忽略，调用方已提前回落）
        return "yuv420p10le" if depth == 10 else "yuv420p"
    base = {"444": "yuv444p", "422": "yuv422p", "420": "yuv420p"}[chroma]
    return base + ("10le" if depth == 10 else "")


def _video_args(codec, depth, chroma, crf, color_space):
    if codec == "prores":
        prof = "4" if chroma == "444" else "3"      # 4444 / HQ
        args = ["-c:v", "prores_ks", "-profile:v", prof]
    elif codec == "av1":
        args = ["-c:v", "libsvtav1", "-crf", str(crf), "-preset", "8"]
    else:
        args = ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]

    args += ["-pix_fmt", _pix_fmt(codec, depth, chroma)]
    if color_space == "HDR":
        args += ["-colorspace", "bt2020nc", "-color_primaries", "bt2020",
                 "-color_trc", "arib-std-b67", "-color_range", "tv"]
    elif color_space == "HDR PQ":
        args += ["-colorspace", "bt2020nc", "-color_primaries", "bt2020",
                 "-color_trc", "smpte2084", "-color_range", "tv"]
    else:
        args += ["-colorspace", "bt709", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-color_range", "tv"]
    return args


def _encode_window(ffmpeg, frames, fps, path, vargs, depth):
    """frames: [N,H,W,3] float32 0..1（CPU），逐帧写进 ffmpeg。"""
    n, h, w, _ = frames.shape
    h2, w2 = h - (h % 2), w - (w % 2)
    in_fmt = "rgb24" if depth == 8 else "rgb48le"
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", in_fmt, "-s", "%dx%d" % (w, h),
        "-r", str(fps), "-i", "-",
    ] + vargs + [path]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            f = frames[i]
            if h2 != h or w2 != w:
                f = f[:h2, :w2]
            f = f.clamp_(0.0, 1.0)
            if depth == 8:
                arr = (f * 255.0).round().to(torch.uint8).cpu().numpy()
            else:
                arr = (f * 65535.0).round().to(torch.int32).cpu().numpy().astype(np.uint16)
            proc.stdin.write(arr.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("分段编码失败：%s" % path)


def _concat_windows(ffmpeg, segments, audio_path, out_path, container):
    lst = os.path.join(os.path.dirname(segments[0]), "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for s in segments:
            f.write("file '%s'\n" % s.replace("\\", "/"))

    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", lst]
    if audio_path:
        acodec = "libopus" if container == "webm" else "aac"
        cmd += ["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", acodec, "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-c:v", "copy"]
    if container in ("mp4", "mov"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(out_path)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("拼接失败：%s" % (proc.stderr or "")[-500:])


# ---------------------------------------------------------------- 节点

class VSRDecodeChunked:
    """VSRDecode 的分段解码版：按关键帧对逐窗解码并落盘，内存与视频长度无关。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "samples": ("LATENT", {"tooltip": "来自 KSampler，RelayVSR 的 1 步采样结果"}),
                "images": ("IMAGE", {"tooltip": "与 RelayVSR Conditioning 给的是同一段低清视频"}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                     "tooltip": "解码器补充的细节比例，1 为全量"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 1.0,
                                  "tooltip": "成片帧率，与源视频保持一致"}),
                "format": (["auto", "mp4", "mov", "webm"], {"default": "auto",
                           "tooltip": "auto：ProRes 用 mov，AV1 用 webm，其余 mp4"}),
                "codec": (["h264", "av1", "prores"], {"default": "h264"}),
                "bit_depth": (["auto", 8, 10], {"default": "auto",
                              "tooltip": "auto：sRGB 用 8bit，HDR 用 10bit"}),
                "color_space": (["sRGB", "HDR", "HDR PQ"], {"default": "sRGB",
                               "tooltip": "描述输入图像的色彩空间：HDR=BT.2020/HLG，HDR PQ=BT.2020/PQ。"
                                          "只设元数据与位深，不做色调映射"}),
                "chroma_subsampling": (["auto", "444", "422", "420"], {"default": "auto",
                                      "tooltip": "AV1 不支持 422 时自动退到 420"}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 63,
                                "tooltip": "质量：x264 范围 0-51，AV1 范围 0-63，越小越清晰。ProRes 忽略此值"}),
                "filename_prefix": ("STRING", {"default": "video/RelayVSR_Chunked"}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "可选：接 GetVideoComponents 的 audio，合流后音画同步"}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "file_path")
    FUNCTION = "decode_chunked"
    CATEGORY = "video/RelayVSR"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Memory-friendly VSRDecode: decodes keyframe window by keyframe window and encodes "
        "each window to disk right away, so peak memory depends on one window (~16 frames) "
        "instead of the whole video. Output matches the built-in VSRDecode. The file is "
        "already written, no SaveVideo needed."
    )

    def decode_chunked(self, vae, samples, images, detail, fps, format, codec,
                       bit_depth, color_space, chroma_subsampling, crf,
                       filename_prefix, audio=None):
        latent = samples["samples"]
        total = int(images.shape[0])
        keyframes = relay_keyframes(total)

        if latent.shape[2] != len(keyframes):
            raise RuntimeError(
                "latent 的关键帧数 %d 与输入帧数 %d 不符（应为 %d）："
                "RelayVSR Conditioning 与 VSR Decode 必须喂同一段视频"
                % (latent.shape[2], total, len(keyframes))
            )

        container = _resolve_container(format, codec)
        depth = _resolve_depth(bit_depth, color_space)
        chroma = chroma_subsampling if chroma_subsampling in ("444", "422", "420") else "420"
        if codec == "av1" and chroma in ("422", "444"):
            print("[VSRDecodeChunked] SVT-AV1 只支持 4:2:0，已从 4:%s 回落到 4:2:0" % chroma[1:])
            chroma = "420"
        vargs = _video_args(codec, depth, chroma, int(crf), color_space)

        ffmpeg = ffmpeg_exe()
        full_folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        out_path = os.path.join(full_folder, "%s_%05d_.%s" % (name, counter, container))

        work = tempfile.mkdtemp(prefix="vsrdecode_")
        segments = []
        nwin = len(keyframes) - 1
        # UI 进度条先建好，此时 hook 还是真的（下面会被临时替换成占位对象）
        pbar = comfy.utils.ProgressBar(total)
        bar = tqdm(total=total, desc="VSR 分段解码", unit="frame", leave=True)
        try:
            for w in range(nwin):
                first, last = keyframes[w], keyframes[w + 1]
                lq = images[first:last + 1]
                sub = latent[:, :, w:w + 2]

                with _silence_inner_progress():
                    decoded = vae.decode(sub, vae_options={"lq_images": lq, "detail": detail})
                decoded = decoded.reshape(-1, *decoded.shape[-3:])
                # 单窗口调用时 decode 内部的 window 恒为 0，会把首帧（与上一窗口
                # 共享的关键帧）也输出；去掉它，否则每个接缝多一帧、整片变长
                if w > 0:
                    decoded = decoded[1:]

                seg = os.path.join(work, "seg_%04d.%s" % (w, container))
                _encode_window(ffmpeg, decoded, fps, seg, vargs, depth)
                segments.append(seg)

                got = int(decoded.shape[0])
                del decoded, lq, sub
                gc.collect()
                comfy.model_management.soft_empty_cache()

                bar.update(got)
                bar.set_postfix_str("窗口 %d/%d" % (w + 1, nwin))
                pbar.update(got)
                comfy.model_management.throw_exception_if_processing_interrupted()

            if not segments:
                raise RuntimeError("没有解出任何帧")

            audio_path = None
            if audio is not None:
                audio_path = os.path.join(work, "audio.wav")
                try:
                    _write_wav(audio_path, audio)
                except Exception as e:
                    print("[VSRDecodeChunked] 音轨写入失败，输出无声视频：%s" % e)
                    audio_path = None

            _concat_windows(ffmpeg, segments, audio_path, out_path, container)
        finally:
            bar.close()
            shutil.rmtree(work, ignore_errors=True)

        ui = {
            "images": [{"filename": os.path.basename(out_path),
                        "subfolder": subfolder,
                        "type": "output"}],
            "animated": (True,),
        }
        return {"ui": ui, "result": (VideoFromFile(out_path), out_path)}


NODE_CLASS_MAPPINGS = {"VSRDecodeChunked": VSRDecodeChunked}
NODE_DISPLAY_NAME_MAPPINGS = {"VSRDecodeChunked": "VSR Decode (Chunked)"}
