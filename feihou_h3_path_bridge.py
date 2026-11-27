"""FeiHou Easy H3 媒体桥 · 路径版。

原节点 ``FeiHouEasyH3MediaBridge`` 的 ``video_N`` 只接受 IMAGE / VIDEO。VIDEO 对象
进 Setup 后只能走 ``_video_parts()`` -> ``get_components()``，一次把整条片解成张量；
所以长片会吃满内存，而且每个分镜块还会重新解一次。

这里把 ``video_N`` 放宽到 ``IMAGE,VIDEO,STRING``：填 ComfyUI/input 目录里的文件名，
Setup 的 ``_collect_media()`` 就会命中 ``isinstance(value, str)`` 分支，改用
``media_options.load_video_window()``——按分镜 ``@range`` seek 到关键帧，只 decode
当前这一段，整片从不进内存。

除 ``video_N`` 的类型外，槽位编号与媒体字典与原节点完全一致：
    image_1..9 -> 媒体槽 1..9
    video_1..3 -> 媒体槽 10..12（可接 VIDEO / IMAGE 帧序列 / 文件名 STRING）
    audio_1..3 -> 媒体槽 13..15
输出 ``FEIHOU_H3_MEDIA``，直接接 ``FeiHou Easy H3 Setup`` 的 ``h3_media``。

不引用原包的任何代码：媒体协议（source 标记 + 槽位编号）就是两边唯一的契约，
原包升级不会影响本节点；本节点也随时可以单独删掉。
"""
from __future__ import annotations

import logging
from collections.abc import Mapping

import folder_paths
import torch

MEDIA_TYPE = "FEIHOU_H3_MEDIA"
# Setup._bridge_media() 靠这个标记确认「这批媒体来自连线，不是图卡」。
BRIDGE_SOURCE = "feihou_easy_h3_media_bridge"
MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS = 9, 3, 3
# IMAGE 帧序列不带帧率，与媒体桥一致按 H3 的 24fps 记。
IMAGE_SEQUENCE_FPS = 24.0


def _plain_audio(audio):
    """AUDIO 载荷复制成普通 dict（VHS 返回的是懒加载映射）。"""
    if not isinstance(audio, Mapping) or "waveform" not in audio:
        return None
    return {"waveform": audio["waveform"], "sample_rate": int(audio.get("sample_rate") or 44100)}


def _video_path(name, index: int) -> str:
    """校验 input 目录里的文件名；空串表示这一路没接。"""
    value = str(name or "").strip()
    if not value:
        return ""
    try:
        exists = bool(folder_paths.exists_annotated_filepath(value))
    except Exception:
        exists = False
    if not exists:
        raise ValueError(
            f"参考视频 {index} 的文件名「{value}」不在 ComfyUI/input 里。"
            "长片走路径时只接受 input 目录内的相对路径（子目录也行），"
            "先把源片放进 ComfyUI/input 再填文件名。")
    return value


class FeiHouEasyH3MediaBridgePath:
    CATEGORY = "FeiHou Easy H3"
    FUNCTION = "pack"
    RETURN_TYPES = (MEDIA_TYPE,)
    RETURN_NAMES = ("h3_media",)
    DESCRIPTION = (
        "Easy H3 媒体桥 · 路径版：video_N 除 VIDEO / IMAGE 帧序列外，还可接文件名（STRING）。"
        "接文件名时动作迁移按分镜 @range 只解当前这一段，长视频不必整片加载。"
        "槽位固定：image_N 就是 <Picture N>，video_N 就是 <Video N>，audio_N 就是 <Audio N>。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for index in range(1, MAX_IMAGES + 1):
            optional[f"image_{index}"] = ("IMAGE", {
                "tooltip": f"参考图片 {index}，分镜 md 里就是 <Picture {index}>。"})
        for index in range(1, MAX_VIDEOS + 1):
            optional[f"video_{index}"] = ("IMAGE,VIDEO,STRING", {
                "tooltip": (f"参考视频 {index}：VIDEO；或 IMAGE 帧序列（按 24fps）；"
                            "或 input 目录里的文件名（STRING，长片走这条，按分镜窗口解码）。")})
            optional[f"video_{index}_audio"] = ("AUDIO", {
                "tooltip": f"参考视频 {index} 的同步音轨；走文件名时无效（音轨直接取自文件）。"})
        for index in range(1, MAX_AUDIOS + 1):
            optional[f"audio_{index}"] = ("AUDIO", {"tooltip": f"独立参考音频 {index}。"})
        return {"required": {}, "optional": optional}

    @staticmethod
    def pack(**kwargs):
        # 旧工作流可能还带着已经删掉的 video_fps / video_size 控件。
        kwargs.pop("video_fps", None)
        kwargs.pop("video_size", None)
        items = []
        for index in range(1, MAX_IMAGES + 1):
            image = kwargs.get(f"image_{index}")
            if isinstance(image, torch.Tensor) and image.ndim == 4 and image.shape[0] > 0:
                items.append((index, "image", image))
        for index in range(1, MAX_VIDEOS + 1):
            video = kwargs.get(f"video_{index}")
            soundtrack = _plain_audio(kwargs.get(f"video_{index}_audio"))
            if isinstance(video, str):
                # 文件名：原样交给 Setup，由它按分镜窗口解码。
                path = _video_path(video, index)
                if not path:
                    continue
                if soundtrack is not None:
                    logging.warning(
                        "Easy H3 媒体桥（路径版）：video_%d 走的是文件名，video_%d_audio 被忽略"
                        "（音轨取自文件本身；要换声音请用 <Audio N> 槽）。", index, index)
                items.append((MAX_IMAGES + index, "video", path))
                continue
            if video is None:
                continue
            if isinstance(video, torch.Tensor):
                if video.ndim != 4 or video.shape[0] < 1:
                    raise ValueError(f"video_{index} 不是有效的 IMAGE 帧序列")
                video = {"images": video, "audio": soundtrack, "fps": IMAGE_SEQUENCE_FPS}
            elif hasattr(video, "get_components") and soundtrack is not None:
                components = video.get_components()
                video = {"images": components.images, "audio": soundtrack,
                         "fps": float(components.frame_rate or IMAGE_SEQUENCE_FPS)}
            items.append((MAX_IMAGES + index, "video", video))
        for index in range(1, MAX_AUDIOS + 1):
            audio = _plain_audio(kwargs.get(f"audio_{index}"))
            if audio is not None:
                items.append((MAX_IMAGES + MAX_VIDEOS + index, "audio", audio))
        return ({"source": BRIDGE_SOURCE, "items": items},)


NODE_CLASS_MAPPINGS = {"FeiHouEasyH3MediaBridgePath": FeiHouEasyH3MediaBridgePath}
NODE_DISPLAY_NAME_MAPPINGS = {"FeiHouEasyH3MediaBridgePath": "H3 媒体桥 · 视频走路径"}
