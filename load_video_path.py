"""Load Video Path：像内置 Load Video 一样浏览 / 上传视频，但只输出文件名，不解码。

通用节点：任何需要「视频文件名（路径字符串）」而不是解码后帧张量的下游都能用，
例如 FeiHou Easy H3 的「媒体桥 · 视频走路径」——桥把文件名交给 Setup，Setup 按
分镜 @range 只解码当前这一段（media_options.load_video_window），整片从不进内存；
所以这里一旦解码就前功尽弃了，本节点只返回选中的文件名。

文件列表与内置 Load Video 一致：ComfyUI/input 目录下的视频（含子目录里上传后
落在根目录的文件），带上传按钮（video_upload）。
"""
from __future__ import annotations

import os

import folder_paths

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".ts")


def _video_files() -> list[str]:
    """input 目录顶层的视频文件（与内置 Load Video 的取法一致）。"""
    input_dir = folder_paths.get_input_directory()
    try:
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    except OSError:
        return []
    try:
        return sorted(folder_paths.filter_files_content_types(files, ["video"]))
    except Exception:
        # 老版本 folder_paths 没有这个过滤函数时退回按扩展名筛。
        return sorted(f for f in files if f.lower().endswith(VIDEO_EXTENSIONS))


class LoadVideoPath:
    CATEGORY = "AIGC/音视频"
    FUNCTION = "load"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    DESCRIPTION = (
        "浏览 / 上传视频，只输出文件名（相对 ComfyUI/input），不做任何解码。"
        "通用输入节点：任何接受视频路径字符串的下游都能接，例如「H3 媒体桥 · 视频走路径」"
        "的 video_N 槽（长视频按分镜窗口解码）。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_video_files(), {
                    "video_upload": True,
                    "tooltip": "选择或上传视频。节点只把文件名往后传，不读帧，长片也不会占内存。",
                }),
            },
        }

    @staticmethod
    def load(video):
        return (str(video or "").strip(),)

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        value = str(video or "").strip()
        if not value:
            return "还没有选择视频文件"
        try:
            exists = bool(folder_paths.exists_annotated_filepath(value))
        except Exception:
            exists = False
        if not exists:
            return f"视频不在 ComfyUI/input 里：{value}"
        return True

    @classmethod
    def IS_CHANGED(cls, video):
        # 只读文件的修改时间：换掉同名文件时会重跑下游，但仍不解码。
        try:
            return os.path.getmtime(folder_paths.get_annotated_filepath(str(video)))
        except Exception:
            return float("nan")


NODE_CLASS_MAPPINGS = {"LoadVideoPath": LoadVideoPath}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadVideoPath": "Load Video Path · 只输出路径"}
