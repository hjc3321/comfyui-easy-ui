"""ComfyUI nodes: 增强版 Load Audio.

EasyLoadAudio:
  在 ComfyUI 内置 LoadAudio 的基础上，于下拉列表最前面加入 "None" 选项作为
  占位。选择 None 时输出 None（空音频），便于"暂时不接音频"的草稿工作流，
  不会因缺音频报错；选择具体音频时行为与内置节点一致（输出 AUDIO dict）。

  解码优先复用内置 comfy_extras.nodes_audio.load（PyAV），
  不可用时回退到本包的 ffmpeg 子进程解码（video_audio_ui_node.decode_audio）。

  前端注意：vue 前端只为内置类名注入 audioUI 播放器 widget，自定义节点
  需在 INPUT_TYPES 里声明 optional audioUI（AUDIO_UI 类型），否则节点
  无法添加到画布（详见 INPUT_TYPES 内注释）。
"""
import os

import folder_paths

NONE_OPTION = "[None] 不使用音频"


def _list_input_audio():
    """列出 input 目录中的音频（含带音轨的视频），与内置 LoadAudio 的过滤规则一致。"""
    try:
        files = list(folder_paths.get_filename_list("audio"))
    except Exception:
        files = []
    if not files:
        try:
            input_dir = folder_paths.get_input_directory()
        except Exception:
            input_dir = ""
        if input_dir and os.path.exists(input_dir):
            all_files = [f for f in os.listdir(input_dir)
                         if os.path.isfile(os.path.join(input_dir, f))]
            try:
                files = sorted(folder_paths.filter_files_content_types(
                    all_files, ["audio", "video"]))
            except Exception:
                files = sorted(all_files)
    return sorted(files)


def _decode_audio(path):
    """解码为 AUDIO dict（waveform 形状 [1, C, N]）。

    优先走内置解码（与内置 LoadAudio 输出完全一致），失败再走 ffmpeg 回退。
    """
    try:
        from comfy_extras.nodes_audio import load as _builtin_load
        waveform, sample_rate = _builtin_load(path)
        return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
    except ImportError:
        pass
    # 回退：本包的 ffmpeg 子进程解码（不依赖 av）
    from video_audio_ui_node import decode_audio
    return decode_audio(path)


class EasyLoadAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ([NONE_OPTION] + _list_input_audio(), {
                    "audio_upload": True,
                    "tooltip": f"选择 input 目录中的音频；选 {NONE_OPTION} 时输出 None（占位）",
                }),
            },
            # 前端（vue 版）只为内置类名（LoadAudio/SaveAudio 等）自动注入 audioUI
            # 播放器 widget；自定义节点若不声明，audio_upload 的预览逻辑会因找不到
            # audioUI widget 抛 TypeError，导致节点无法添加到画布。
            # 与本包 LoadAudioRange 做法一致：这里显式声明（widget 不参与序列化）。
            "optional": {
                "audioUI": ("AUDIO_UI",),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    OUTPUT_TOOLTIPS = ("AUDIO 字典（waveform + sample_rate）；选择 None 时输出 None",)
    FUNCTION = "load_audio"
    CATEGORY = "AIGC/音视频"
    DESCRIPTION = ("Enhanced Load Audio (based on the built-in LoadAudio): supports "
                   "selecting None as a placeholder and outputs None instead of "
                   "raising an error.")

    def load_audio(self, audio):
        if audio is None or audio == NONE_OPTION:
            return (None,)

        audio_path = folder_paths.get_annotated_filepath(audio)
        if not os.path.isfile(audio_path):
            raise ValueError(f"音频不存在：{audio}")

        return (_decode_audio(audio_path),)

    @classmethod
    def IS_CHANGED(cls, audio):
        if audio is None or audio == NONE_OPTION:
            return NONE_OPTION
        path = folder_paths.get_annotated_filepath(audio)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0
        return (audio, mtime)

    @classmethod
    def VALIDATE_INPUTS(cls, audio):
        if audio is None or audio == NONE_OPTION:
            return True
        if not folder_paths.exists_annotated_filepath(audio):
            return f"input 目录中找不到音频：{audio}"
        return True


NODE_CLASS_MAPPINGS = {
    "EasyLoadAudio": EasyLoadAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    # 基础显示名（英文）。中文等其它语言由 locales/<lang>/main.json 覆盖。
    "EasyLoadAudio": "Load Audio (None Placeholder)",
}
