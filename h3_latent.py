"""H3 续接 latent 节点：保存 / 读取 / 门控 / 裁头。

从 `ComfyUI-ylstudio-nodes/nodes/latent.py` 移植并按「单段独立运行」场景简化：

| 本文件 | 原节点 | 变化 |
|---|---|---|
| `EasyH3LatentSave` | `YL_LatentSave` | 参数从 5 个减到 3 个（文件名 + 保存范围 + 尾部帧数），去掉 stage / project_id / meta |
| `EasyH3LatentLoad` | `YL_LatentLoad` | 只留文件名，去掉 stage / project_id |
| `EasyH3Continue` | 无（原图靠上游 STRING 连线串接） | 新增：一条布尔 + 两个文件名，决定本段是否读上段尾部 latent |
| `EasyH3TrimHead` | 靠 `GetImageRangeFromBatch` + `TrimAudioDuration` 固定裁 22 帧 | 新增：续接时裁、不续接时原样透传 |
| `EasyH3LatentCarry` | `YL_LatentCarry` | 改名移植，逻辑与数值完全一致（含 taper / mask 量化 / 相位自检），避免两个包同时安装时节点名冲突 |

关于「保存范围」（下拉值用英文 `Tail only` / `Full latent`）：15 秒一段的整段 latent 是 ~72 MB，而承接只用最后 7 个 video token
（~4.7 MB）——98% 是白存的。所以默认只存尾部（体积恒定、不随段长增长）；需要拿
latent 做别的事时切到「整段」。两种文件下游都能吃：`EasyH3LatentCarry` 取的本来就是
`src[:, :, -tokens:]`，尾部切片 T 正好等于 tokens，切片即全取。

为什么需要 `EasyH3Continue`：原 5 段图把「上一段 Save 出的路径字符串」直接连进
「下一段 Load」，是一条只能在一次执行里跑完的硬连线。改成单段多次执行后，
两次执行之间没有任何连线可以传值，只能靠**文件名**在 `output/` ↔ `input/` 之间接力。
布尔开关则是为了让同一张图既能跑链首（不续接）也能跑后续段（续接）。

落盘位置与查找顺序（与原节点一致，便于老文件直接复用）：

    写：<ComfyUI>/output/<file>
    读：<ComfyUI>/input/<file>   →   <ComfyUI>/output/<file>

`input/` 在前是因为跨机/从别处拿到的 latent 通常放 input；同机接力时上一段刚写的
那份在 output，两条都要能命中，否则手搭测试就得手工复制文件。
"""
from __future__ import annotations

import logging
import math
import os

CATEGORY = "AIGC/音视频"

# safetensors 里两路张量的键名（按名字取，不依赖写入顺序）
TENSOR_VIDEO = "video"
TENSOR_AUDIO = "audio"
# 漂移锚点（可选）：视频 latent 的逐通道 mean / std，各 24 个 float。
# 只在挂了「H3 续接 · 漂移校正」时才会写进文件；老文件没有这两项，读取侧自动跳过。
TENSOR_ANCHOR_MEAN = "anchor_mean"
TENSOR_ANCHOR_STD = "anchor_std"

# 元数据格式标识：只用于追溯，不匹配也只告警（老文件可能是 ylstudio 写的）
META_FORMAT = "easyui-h3-latent/1"

# H3 latent → 像素的放大倍数（VAE 8 倍 × patch 2 倍），仅用于报错信息里显示分辨率
LATENT_TO_PIXELS = 16

# H3 合法段长相位：帧数必须满足 17k + 5（VAE 的 clip_length = 17，块间丢 3 帧）
GUIDE_FRAME_MOD = 17
GUIDE_FRAME_BASE = 5

# ── 承接帧数的统一默认值（唯一来源，别在节点里再写裸 22）──────────────────
# 四个节点必须同值，否则接缝会错位：
#   Carry.frames / TrimHead.frames / DriftAnchor.carry_frames  → 本段开头锁住并裁掉的帧数
#   Save.tail_frames                                           → 存档切多少帧（可比承接更宽）
# 它们之间**没有自动联动**：改了其中一个，另外两个必须手工同步。
DEFAULT_CARRY_FRAMES = 22   # 7 枚 video token ≈ 0.92 s @24fps
DEFAULT_SAVE_TAIL_FRAMES = 39  # 12 token：够宽，取用时按 Carry.frames 从尾部切

# 保存范围：只存续接要用的尾部（默认）/ 存整段。
# 取值直接进下拉框，用英文以免中文在窄下拉里被截断（界面上仍可通过 locales 说明含义）。
SCOPE_TAIL = "Tail only"
SCOPE_FULL = "Full latent"
SCOPE_CHOICES = [SCOPE_TAIL, SCOPE_FULL]


# ============================================================
# 帧数 ↔ token 换算（与 ComfyUI-ylstudio-nodes/nodes/h3_frames.py 同一口径）
# ============================================================


def align_tail_frames(frames: int) -> int:
    """把帧数对齐到合法段长 5+17n —— 与原版承接节点 `YL_LatentCarry` 的 `align_guide_frames` 一致。

    不对齐的话，22/23 帧会算出同一个 token 数，但承接侧按对齐后的值算，
    两边一旦不同就会出现「存了 23 帧、接的时候要 22 帧」的错位。
    """
    fc = int(frames)
    if fc <= GUIDE_FRAME_BASE:
        return GUIDE_FRAME_BASE
    n = max(1, round((fc - 5) / 17))
    return 5 + 17 * n


def align_overlap_frames(frames: int) -> int:
    """把重叠帧数**向下**对齐到合法段长 5+17n（与官方 AddGuide / 原版承接节点同口径）。

    与 `align_tail_frames` 的四舍五入不同，这里必须向下取整，因为裁头要裁掉的帧数
    必须**等于承接侧实际锁住的帧数**，而承接侧用的是 `while n % 17 != 5: n -= 1`。

    为什么不能按整秒取（比如 24 帧）：H3 的时间轴不是按 24 帧切块的，而是按 VAE 的
    `clip_length = 17` 切块（每块 5 枚 token，块间丢 3 帧）。合法段长只有 5 + 17k，
    24 不在其中——24 帧喂进 VAE 只会被编成 7 枚 token、再解回 22 帧。所以 24 这个值
    本身就不存在于 latent 网格上，写进裁头只会让「裁 24 帧」比「锁 22 帧」多裁 2 帧，
    接缝处留下 2 帧（约 83 ms）重复。
    """
    n = int(frames)
    if n < GUIDE_FRAME_BASE:
        return 1
    while n % GUIDE_FRAME_MOD != GUIDE_FRAME_BASE:
        n -= 1
    return n


def video_tokens_for(frames: int) -> int:
    fc = align_tail_frames(frames)
    try:
        from comfy_extras.nodes_minimax_h3 import video_latent_t as _impl  # type: ignore

        return int(_impl(fc))
    except Exception:
        # 与内核同式；2 是模型固定下限（不是算术结果）
        return 2 if fc <= 5 else ((fc - 5) // 17) * 5 + 2


def audio_tokens_for(frames: int) -> int:
    """音频 tick 数：40 tick/s，四舍五入（22 帧 → 37）。

    ⚠ 2026-12-09 实测：曾把这里改成 floor（22 帧 → 36），理由是「解锁台阶落在
    裁线之前就会被裁掉」。**实测证伪**——同一分镜同一种子跑出来，floor + 关闭羽化
    的开头 0–0.12 s 峰值 0.198（f0 372 Hz），和改之前的「多余音节」一模一样；
    37 + 羽化 8 那一版开头峰值只有 0.035。

    原因：音节不是「台阶」本身，而是模型在解锁处**重新起句**；起句点会跟着解锁点
    一起前移，裁掉台阶不等于裁掉音节。真正起作用的是 `audio_feather`——它让紧贴
    边界的最后几枚 tick 以分数权重参与去噪，模型接手时看到的是连续音频而不是一堵
    冻结的墙，于是不会重新起句。

    所以这里保持 round（与已验证的 37 + feather 8 组合一致），不要再改成 floor。
    """
    return max(1, round(align_tail_frames(frames) / 24.0 * 40.0))


def _align_or_zero(n) -> int:
    n = int(n)
    return align_overlap_frames(n) if n > 0 else 0


def resolve_carry_frames(prompt, fallback=DEFAULT_CARRY_FRAMES) -> int:
    """从本次提交的图里读「承接上段 latent」的 frames —— 让承接帧数只有**一个输入源**。

    三个节点的帧数必须**严格相等**，否则接缝会重复或缺失：

    - `EasyH3LatentCarry.frames`：锁住开头多少帧
    - `EasyH3TrimHead.frames`：裁掉开头多少帧（必须等于锁住的，否则重复/缺帧）
    - `EasyH3DriftAnchor.carry_frames`：漂移校正跳过多少帧（小于锁住的会动到接缝）

    手工在三处同步迟早会漏，所以后两个不再各信自己那份，而是直接读图里的 Carry。
    自己填的值只在「读不到」时兜底（单独跑子图、本段没接 Carry）。

    ComfyUI 没有全局变量，但每次执行的 `prompt` 就是完整节点表（通过 hidden 输入
    `PROMPT` 传进来），按 `class_type` 找即可：

    - 找到且唯一 → 用它的值（按与承接侧相同的规则向下对齐）
    - 找不到 → 用 `fallback`（0 表示本段不承接）
    - 找到多个但值不一致 → **报错**，不猜
    """
    def _fallback() -> int:
        return _align_or_zero(fallback)

    if not isinstance(prompt, dict):
        return _fallback()

    values = set()
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != "EasyH3LatentCarry":
            continue
        raw = (node.get("inputs") or {}).get("frames")
        if isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            values.add(int(raw))
        # list 形式 = 该参数被转成了连线输入，值在别的节点里，这里读不到 → 走兜底

    if not values:
        return _fallback()
    if len(values) > 1:
        raise ValueError(
            f"[easy-ui] 图里有多个「承接上段 latent」节点，且 frames 不一致：{sorted(values)}。"
            "一采/二采的承接帧数必须相同（否则裁头与锁帧对不上），请先统一。"
        )

    n = values.pop()
    aligned = _align_or_zero(n)
    if aligned != n:
        logging.warning(
            "[easy-ui] 图里的承接帧数 %d 不是合法段长（须满足 17k+5：22/39/56…），"
            "已向下对齐为 %d", n, aligned,
        )
    return aligned


# 每枚 video token 覆盖的帧数（周期 5 枚 = 17 帧）；优先取内核常量
_FALLBACK_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def frame_per_token() -> tuple:
    try:
        from comfy.ldm.minimax.model import FRAME_PER_TOKEN  # type: ignore

        return tuple(int(v) for v in FRAME_PER_TOKEN)
    except Exception:
        return _FALLBACK_FRAME_PER_TOKEN


def frame_count_of_tokens(tokens: int) -> int:
    """token 数 → 覆盖的帧数（逐枚累加，内核换常量时自动跟随）。"""
    seq = frame_per_token()
    return sum(seq[k % len(seq)] for k in range(max(0, int(tokens))))


def tail_frame_span(tokens: int, total_tokens: int) -> int:
    """总长 `total_tokens` 的 latent 里，尾部 `tokens` 枚覆盖多少帧（相位自检用）。

    两端都是合法段长时，它恒等于按帧数的期望值；否则会给出「实际锁了多少帧」，
    用于在日志里提醒「上游段长不是 17k+5」。
    """
    seq = frame_per_token()
    total = max(0, int(total_tokens))
    start = max(0, total - max(0, int(tokens)))
    return sum(seq[k % len(seq)] for k in range(start, total))


# 视频前缀末端 taper 到 0 的默认 token 数（0 = 整个前缀硬锁）
DEFAULT_TAPER_STEPS = 4
# 音频前缀末端淡出到 1.0 的默认 tick 数（40 tick ≈ 1 秒；0 = 整段硬锁）。
# 8 是实测消掉「解锁处多一个短音节」的唯一有效手段：2026-12-09 的对照里，
# 37+8 开头峰值 0.035，而 36+0 是 0.198。别关。
DEFAULT_AUDIO_FEATHER = 8
# noise_mask 形状档位：compact（广播省内存）/ full（逐元素对齐）
MASK_SHAPES = ["compact", "full"]


def quantize_noise_mask(values) -> list:
    """把遮罩权重量化到 1/256 网格（`ceil(x * 256) / 256`），对齐 H3 的 token-mask 量化。

    taper 取值是 `k / taper`，默认 taper=4 时全是 1/4 的整数倍，量化是恒等变换；
    这一条只是让非 4 的 taper 也与原节点口径一致。
    """
    return [math.ceil(float(v) * 256.0) / 256.0 for v in values]


def prefix_feather_weights(locked: int, feather: int) -> list:
    """音频前缀权重序列：内部硬锁 0，末端 `feather` 枚**升到 1.0**，消除解锁台阶。

    与视频的 `prefix_mask_weights` 方向相反，原因不同：

    - 视频末端锁死（0）是为了让接缝那几帧与上段逐位一致；
    - 音频要的是「交接平滑」，如果末端也是 0，紧贴新内容处就是一次
      由 0 跳到 1 的阶跃，模型会在那里重新起句 —— 实测表现为成片开头
      多出一个 ~0.1 s 的同音色短音节。
    - 升到 1.0 后，边界两侧都是 1.0，mask 连续；而被覆写的音频仍在
      `latent_image` 里，中间几枚的分数权重就相当于「上段音频淡出、
      新内容淡入」，不会留下未去噪的残噪（两侧都是干净 latent）。

    `feather = 0` 时退回旧行为（整段硬锁）。
    """
    n = max(0, int(locked))
    k = max(0, int(feather))
    if n == 0:
        return []
    if k == 0:
        return [0.0] * n
    k = min(k, n)
    return [0.0] * (n - k) + [(i + 1) / float(k) for i in range(k)]


def prefix_mask_weights(locked: int, taper: int) -> list:
    """前缀 `noise_mask` 权重序列（**0 = 保留输入、采样中不更新；1 = 完全去噪**）。

    - `taper = 0`：硬锁，整个前缀全 0；
    - `taper > 0`：更早的 `locked - taper` 枚全 1.0（自由重生成），末端 `taper` 枚
      从 `(taper-1)/taper` 线性递减到 0.0（紧贴新内容处严格锁死）。
    """
    n = max(0, int(locked))
    t = max(0, int(taper))
    if n == 0:
        return []
    if t == 0:
        return [0.0] * n
    t = min(t, n)
    return [1.0] * (n - t) + [(t - o - 1) / float(t) for o in range(t)]


# ============================================================
# 路径与安全
# ============================================================


def _folder_paths():
    """惰性导入 folder_paths：让本文件在没有 ComfyUI 的环境里也能被导入做冒烟测试。"""
    import folder_paths  # type: ignore

    return folder_paths


def is_safe_name(name: str) -> bool:
    """拒绝绝对路径、上跳目录、盘符、空名。

    `file` 可能来自用户手填，节点这一侧必须自己兜底——宁可报错，也不要写到目录外。
    """
    s = (name or "").strip().replace("\\", "/")
    if not s or s.startswith("/") or s.startswith("~"):
        return False
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts:
        return False
    if ":" in parts[0]:  # C: / D: 之类的盘符
        return False
    return all(p != ".." for p in parts)


def _resolve_under(base: str, name: str) -> str:
    cleaned = (name or "").strip().replace("\\", "/")
    root = os.path.abspath(base)
    full = os.path.abspath(os.path.join(root, *[p for p in cleaned.split("/") if p]))
    if full != root and not full.startswith(root + os.sep):
        raise ValueError(f"[easy-ui] latent 路径越界：{name!r}")
    return full


def output_path_for(name: str) -> str:
    return _resolve_under(_folder_paths().get_output_directory(), name)


def latent_candidates(name: str) -> list:
    """读取候选路径：input 在前、output 在后。"""
    fp = _folder_paths()
    return [_resolve_under(fp.get_input_directory(), name), _resolve_under(fp.get_output_directory(), name)]


def resolve_latent_file(name: str):
    for full in latent_candidates(name):
        if os.path.isfile(full):
            return full
    return None


def list_siblings(name: str, limit: int = 8) -> list:
    """找不到文件时，列出同目录下已有的 .safetensors，便于用户直接复制文件名。"""
    names = []
    for full in latent_candidates(name):
        d = os.path.dirname(full)
        if not os.path.isdir(d):
            continue
        for entry in os.scandir(d):
            if entry.is_file() and entry.name.lower().endswith(".safetensors"):
                if entry.name not in names:
                    names.append(entry.name)
    return names[:limit]


# ============================================================
# latent 结构
# ============================================================


def is_empty_latent(latent) -> bool:
    return isinstance(latent, dict) and bool(latent.get("_easy_empty"))


def empty_latent(reason: str) -> dict:
    """空标记：下游 `EasyH3LatentCarry` 见到它就原样透传，本段退化为一次普通生成。

    刻意不返回「形状正确的零张量」——那会静默产出一个语义不同的结果。
    """
    return {"samples": None, "_easy_empty": True, "_easy_reason": reason}


def split_av(latent, what: str):
    """取 `latent["samples"]` 的 (video, audio) 两路，并做结构校验。"""
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError(f"[easy-ui] {what}：输入不是 LATENT（缺少 samples）")
    samples = latent["samples"]
    if samples is None:
        raise ValueError(f"[easy-ui] {what}：latent 为空（samples is None）")
    if not getattr(samples, "is_nested", False):
        raise ValueError(
            f"[easy-ui] {what}：需要 MiniMax H3 的 AV nested latent（video + audio 两路），当前不是 nested"
        )
    tensors = list(getattr(samples, "tensors", []) or [])
    if len(tensors) != 2:
        raise ValueError(f"[easy-ui] {what}：H3 latent 应有 2 路张量，实际 {len(tensors)} 路")
    video, audio = tensors
    if int(getattr(video, "ndim", 0)) != 5 or int(video.shape[1]) != 24:
        raise ValueError(f"[easy-ui] {what}：视频 latent 形状应为 [B, 24, T, H, W]，实际 {tuple(video.shape)}")
    if int(getattr(audio, "ndim", 0)) != 4:
        raise ValueError(f"[easy-ui] {what}：音频 latent 形状应为 [B, 32, 2, T]，实际 {tuple(audio.shape)}")
    return video, audio


def shape_str(t) -> str:
    return "x".join(str(int(v)) for v in tuple(t.shape))


# ============================================================
# 1. 保存
# ============================================================


class EasyH3LatentSave:
    """把采样后的 latent 落盘，并原样透传。

    ⚠ 必须挂在二次采样器之后、VAEDecode 之前：挂在采样前拿到的是带噪初始 latent。

    参数三个：保存文件名 + 保存范围 + 尾部帧数。比原 `YL_LatentSave` 少了
    stage / project_id / meta：单段多次执行时每段文件名由用户自己区分
    （`seg1_pass1` / `seg2_pass1` …），用目录分区反而增加填错的概率。

    **为什么要「保存范围」**：承接只用得上尾部。15 秒一段的整段 latent 约 72 MB，
    而真正被读走的只有最后几枚 video token（22 帧约 4.7 MB / 39 帧约 8 MB）。
    默认存尾部后体积恒定，不再随段长增长（20 秒段存整段要 95 MB，存尾部仍是几 MB）。

    **存的可以比取用的宽（默认 39，取用 22 或 39）**：尾部是按 token 对齐切的，
    存 39 帧（12 token）后，取用时设 22（7 token）就只读最后 7 枚 —— 实测与
    「存 22 再取 22」**逐位相同**（`probe_wide_tail.py`）。代价只是文件大 3 MB 左右，
    换来的是同一份存档随时能改成更宽的重叠，不必回头重跑上一段。

    输出第二个口是写成的**相对路径**（相对 output），只是为了方便接文本预览核对；
    下一次运行把它填进「上段一采/二采尾部 latent」即可（也可以只填文件名）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "file": ("STRING", {"default": "seg_latent_pass1.safetensors"}),
                "scope": (SCOPE_CHOICES, {"default": SCOPE_TAIL}),
                "tail_frames": ("INT", {"default": DEFAULT_SAVE_TAIL_FRAMES, "min": 5, "max": 4096, "step": 1,
                                        "tooltip": "存多少帧的尾部，建议 39（17k+5）。存的可以比取用的宽："
                                                   "取用时按承接帧数从尾部切，22/39 都能从一份 39 存档里取"}),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "file")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    # 它常常是整张图的终点（一采/二采两条支路都在这里收口），必须声明为输出节点，
    # 否则 ComfyUI 会判定 `prompt_no_outputs` 而直接 400 —— 同时仍可被下游连线消费。
    OUTPUT_NODE = True
    DESCRIPTION = "保存本段 H3 AV latent（默认只存续接要用的尾部，体积恒定约 5 MB）。透传 latent 供后续解码。"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """有文件系统副作用，必须永不缓存（否则同名覆盖时第二次执行不会真正重写）。"""
        return float("NaN")

    def run(self, latent, file, scope=SCOPE_TAIL, tail_frames=DEFAULT_SAVE_TAIL_FRAMES):  # noqa: A002 - 字段名由协议固定
        try:
            import safetensors.torch as st
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"[easy-ui] 保存 latent 需要 safetensors（ComfyUI 自带）：{exc}") from exc

        if not is_safe_name(file):
            raise ValueError(f"[easy-ui] 保存文件名非法（不得为空、绝对路径或含 ..）：{file!r}")

        video, audio = split_av(latent, "EasyH3LatentSave.latent")
        src_video_shape = shape_str(video)
        src_audio_shape = shape_str(audio)

        meta_scope = "full"
        if scope == SCOPE_TAIL:
            tokens = video_tokens_for(tail_frames)
            atokens = audio_tokens_for(tail_frames)
            if int(video.shape[2]) < tokens:
                raise ValueError(
                    f"[easy-ui] 本段 latent 只有 {int(video.shape[2])} 个 token，"
                    f"不足 {tokens} 个（{align_tail_frames(tail_frames)} 帧）。"
                    "本段长度比重叠帧还短——要么调小「尾部帧数」，要么改存「Full latent」。"
                )
            video = video[:, :, -tokens:]
            audio = audio[..., -atokens:]
            meta_scope = "tail"
        else:
            tokens = int(video.shape[2])
            atokens = int(audio.shape[-1])

        full = output_path_for(file)
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)

        metadata = {
            "format": META_FORMAT,
            "scope": meta_scope,
            "tail_frames": str(align_tail_frames(tail_frames)),
            "video_shape": shape_str(video),
            "audio_shape": shape_str(audio),
            "video_tokens": str(int(video.shape[2])),
            "src_video_shape": src_video_shape,
            "src_audio_shape": src_audio_shape,
            "pixel_h": str(int(video.shape[3]) * LATENT_TO_PIXELS),
            "pixel_w": str(int(video.shape[4]) * LATENT_TO_PIXELS),
        }
        blobs = {
            TENSOR_VIDEO: video.detach().to("cpu").contiguous(),
            TENSOR_AUDIO: audio.detach().to("cpu").contiguous(),
        }
        # 漂移锚点：上游「漂移校正」节点会把它塞在 latent dict 的 `_easy_anchor` 里。
        # 必须一并落盘，否则「一次跑一段」的链每段都从自己的分布重新立锚点，
        # 校正就退化成「跟自己比」，闭环断掉。
        anchor = latent.get("_easy_anchor") if isinstance(latent, dict) else None
        anchor_note = ""
        if isinstance(anchor, (tuple, list)) and len(anchor) == 2:
            blobs[TENSOR_ANCHOR_MEAN] = anchor[0].detach().to("cpu").float().contiguous()
            blobs[TENSOR_ANCHOR_STD] = anchor[1].detach().to("cpu").float().contiguous()
            metadata["drift_anchor"] = "1"
            anchor_note = f" ｜ 锚点 {int(anchor[0].numel())} 通道"
        st.save_file(blobs, full, metadata=metadata)
        scope_label = (
            f"仅尾部 {align_tail_frames(tail_frames)} 帧（{tokens} token，原段 {src_video_shape}）"
            if meta_scope == "tail"
            else f"整段（{tokens} token）"
        )
        size_mb = os.path.getsize(full) / 1048576
        logging.info(
            "[easy-ui] EasyH3LatentSave 已落盘 %s ｜ %s ｜ video=%s audio=%s ｜ %sx%s ｜ %.2f MB%s",
            full,
            scope_label,
            metadata["video_shape"],
            metadata["audio_shape"],
            metadata["pixel_w"],
            metadata["pixel_h"],
            size_mb,
            anchor_note,
        )
        # 透传（不含 noise_mask：上游 mask 若带到下游会让下一段条件错乱）
        rel = str(file).replace("\\", "/").strip("/")
        sub, fname = os.path.split(rel)
        # ui 结构让 ComfyUI 把本文件登记进 history outputs（/history 可查、/view 可直接取回）：
        # 外部调度器（绘影）据此经 /view 下载归档 latent，无需读 ComfyUI 本地磁盘
        return {
            "ui": {"latents": [{"filename": fname, "subfolder": sub, "type": "output"}]},
            "result": (latent, file),
        }


# ============================================================
# 2. 读取（上传）
# ============================================================


class EasyH3LatentLoad:
    """按文件名读取上段尾部 latent（这就是「上传上段尾部 latent」的节点）。

    典型用法：把上一段产出的 `seg1_pass1.safetensors` 放进 `ComfyUI/input/`（或留在
    上一段写出的 `ComfyUI/output/`），在 `file` 里填文件名即可；找不到会明确报错，
    并把同目录下已有的候选列出来。

    `on_missing="empty"` 时找不到不报错，返回空标记 —— 用于本段就是链首、不需要
    续接的场合。要用「是否续接」布尔统一控制时，请直接用 `EasyH3Continue`
    （它在关闭时**根本不会去读盘**，避免文件名填错却静默通过）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": ("STRING", {"default": ""}),
                "on_missing": (["error", "empty"], {"default": "error"}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "按文件名读取 H3 AV 尾部 latent（input/ 优先，其次 output/）。"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """输出取决于「文件此刻是否存在」，必须永不缓存。"""
        return float("NaN")

    def run(self, file, on_missing="error"):  # noqa: A002
        return (load_latent_checked(file, on_missing, "EasyH3LatentLoad"),)


def load_latent_checked(file: str, on_missing: str, node: str):
    """读文件 → 校验 → 脱离 mmap 后返回 LATENT；找不到时按 `on_missing` 处理。"""
    if not is_safe_name(file):
        reason = f"文件名非法或为空：{file!r}"
        if on_missing == "empty":
            return empty_latent(reason)
        raise ValueError(f"[easy-ui] {reason}（不得为空、绝对路径或含 ..）")

    full = resolve_latent_file(file)
    if full is None:
        looked = "、".join(latent_candidates(file))
        cands = list_siblings(file)
        hint = ("。同名目录下现有候选：" + "、".join(cands)) if cands else ""
        reason = f"未找到 latent：{file}{hint}"
        if on_missing == "empty":
            logging.warning("[easy-ui] %s（%s）—— 按空处理，本段不续接；已查找 %s", node, reason, looked)
            return empty_latent(reason)
        raise ValueError(f"[easy-ui] {reason}。已查找：{looked}")

    try:
        import safetensors.torch as st
        from comfy.nested_tensor import NestedTensor  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"[easy-ui] 读取 latent 需要 ComfyUI 运行环境：{exc}") from exc

    blobs = st.load_file(full)
    missing = [k for k in (TENSOR_VIDEO, TENSOR_AUDIO) if k not in blobs]
    if missing:
        raise ValueError(
            f"[easy-ui] latent 文件缺少张量 {missing}：{file}"
            f"（现有 {sorted(blobs)}）；该文件可能不是 H3 AV latent"
        )
    video, audio = blobs[TENSOR_VIDEO], blobs[TENSOR_AUDIO]
    if int(getattr(video, "ndim", 0)) != 5 or int(video.shape[1]) != 24:
        raise ValueError(
            f"[easy-ui] latent 文件的视频张量形状非法：{tuple(video.shape)}（应为 [B, 24, T, H, W]）"
        )

    # ⚠ 必须 clone 出 mmap：safetensors 是内存映射，张量活着文件就被本进程钉住；
    # Windows 上这种文件可写但不可截断，外部覆写同名文件会 PermissionError [WinError 1224]，
    # 在 ComfyUI 侧表现为上传 500，且只有重启才能恢复（2026-09-22 实测症状）。
    video = video.clone()
    audio = audio.clone()
    # 漂移锚点（可选）：带上它下游「漂移校正」才知道该向哪段分布靠。必须在 del blobs 之前取。
    anchor = None
    if TENSOR_ANCHOR_MEAN in blobs and TENSOR_ANCHOR_STD in blobs:
        anchor = (blobs[TENSOR_ANCHOR_MEAN].clone().float(), blobs[TENSOR_ANCHOR_STD].clone().float())
    del blobs

    # 顺手读出 scope：日志里能一眼区分「尾部切片」与「整段」，排查时省一次翻 metadata
    scope_note = "整段"
    try:
        with st.safe_open(full, framework="pt") as fh:
            meta = fh.metadata() or {}
        if meta.get("scope") == "tail":
            scope_note = f"尾部 {meta.get('tail_frames', '?')} 帧"
    except Exception:
        pass
    if anchor is not None:
        scope_note += f" ｜ 带漂移锚点（{int(anchor[0].numel())} 通道）"

    logging.info(
        "[easy-ui] %s 读入 %s ｜ 实际路径=%s ｜ video=%s audio=%s ｜ %s ｜ %.2f MB ｜ 已脱离 mmap",
        node,
        file,
        full,
        shape_str(video),
        shape_str(audio),
        scope_note,
        os.path.getsize(full) / 1048576,
    )
    out = {"samples": NestedTensor([video, audio])}
    if anchor is not None:
        out["_easy_anchor"] = anchor
    return out


# ============================================================
# 3. 门控：是否续接
# ============================================================


class EasyH3Continue:
    """上段衔接控制：一条布尔 + 两个文件名 → 两路 LATENT。

    | 输出 | 接哪里 |
    |---|---|
    | `pass1_latent` | 一采（低清 / pass 1）的 `EasyH3LatentCarry.pre_seg_latent` |
    | `pass2_latent` | 二采（高清 / pass 2）的 `EasyH3LatentCarry.pre_seg_latent` |

    三参数的意义：

    - **是否续接** 关：两个输出都是「空标记」，`EasyH3LatentCarry` 会原样透传、
      不加 noise_mask，本段等于一次普通生成（链首用法）；**且不会去读任何文件**。
    - **是否续接** 开：**填了哪个文件就读哪个**，读不到直接报错（不静默降级）。
      没填的那一路输出空标记，下游 `EasyH3LatentCarry` 原样透传 —— 于是
      **单采工作流只填一采（`pass1_file`）就能用**，二采分支自动退化为普通生成，
      不必为它准备一份根本不存在的 latent。两路都空才报错（勾了续接却什么都没给，
      必然是填漏了）。

    为什么要分一采/二采两份：一采从噪声起跑，看不到上段潜状态时构图会自己另起一套，
    高清阶段再修也只能在错误构图上修。两路都跑时都要接，且各自的**空间尺寸必须与
    本阶段初始 latent 一致**（低清档配低清网格，高清档配高清网格），不一致时下游
    `EasyH3LatentCarry` 会硬报错。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": False, "label_on": "续接上段", "label_off": "不续接"}),
                "pass1_file": ("STRING", {"default": "", "tooltip": "上段一采（pass 1，低清）尾部 latent 文件名；"
                                                                   "单采工作流只填这里，二采留空即可"}),
                "pass2_file": ("STRING", {"default": "", "tooltip": "上段二采（pass 2，高清）尾部 latent 文件名；"
                                                                   "留空则该路不承接（单采工作流就是这种情况）"}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "BOOLEAN")
    RETURN_NAMES = ("pass1_latent", "pass2_latent", "enabled")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("是否续接上段：关=链首普通生成（不读盘）；开=按文件名读一采/二采（pass 1 / pass 2）尾部 latent，"
                   "只填一路也允许（单采工作流填一采即可）。")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def run(self, enabled, pass1_file, pass2_file):  # noqa: A002
        if not enabled:
            reason = "是否续接 = 关（本段作为链首，不读上段 latent）"
            logging.info("[easy-ui] EasyH3Continue：%s", reason)
            return (empty_latent(reason), empty_latent(reason), False)

        name1 = (pass1_file or "").strip()
        name2 = (pass2_file or "").strip()
        if not name1 and not name2:
            raise ValueError(
                "[easy-ui] 已勾选续接，但一采/二采文件名都是空的。"
                "至少填一路：单采工作流填一采（pass1_file），双采工作流两路都填。"
            )

        # 空的那一路给空标记：单采工作流的二采分支不需要 latent，也不该因此报错
        if name1:
            pass1 = load_latent_checked(name1, "error", "EasyH3Continue.pass1")
        else:
            pass1 = empty_latent("未填一采（pass1_file）—— 一采分支不做物理承接")
            logging.info("[easy-ui] EasyH3Continue：%s", pass1["_easy_reason"])

        if name2:
            pass2 = load_latent_checked(name2, "error", "EasyH3Continue.pass2")
        else:
            pass2 = empty_latent("未填二采（pass2_file）—— 二采分支不做物理承接（单采工作流）")
            logging.info("[easy-ui] EasyH3Continue：%s", pass2["_easy_reason"])

        logging.info(
            "[easy-ui] EasyH3Continue：续接读盘完成（pass1=%s, pass2=%s）",
            name1 or "空（不承接）",
            name2 or "空（不承接）",
        )
        # 第三个口把开关本身传下去，让裁头节点自动跟随，不必用户记住同时改两处
        return (pass1, pass2, True)


# ============================================================
# 4. 裁头：去掉续接重叠段
# ============================================================


class EasyH3TrimHead:
    """续接时裁掉本段开头的重叠帧（画面 + 音频），不续接时原样透传。

    为什么需要它：本段开头的 N 帧是被上段 latent **物理锁定**的重叠区，成片里上段
    已经播过一遍，不裁就是重复。原 5 段图用 `GetImageRangeFromBatch(22, 1)` 固定裁
    22 帧 + `TrimAudioDuration(0.92, 60)` 固定裁 0.92 秒（= 22/24），**恒裁**——
    它只在「段 2~5 必然续接」的前提下成立。改成单段多次执行后，链首那一次不能裁，
    所以裁不裁必须跟着「是否续接」走，否则链首会被砍掉开头 0.92 秒。

    音频按 `frames / fps` 秒换算成采样点，而不是硬编码 0.92——改引导帧数时不用再手工同步。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "enabled": ("BOOLEAN", {"default": False, "label_on": "续接（裁头）", "label_off": "链首（不裁）"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 240,
                                "tooltip": "成片帧率，用来把裁掉的帧数换算成音频采样点"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "续接时裁掉开头重叠帧（画面+音频），不续接时原样透传。帧数自动跟随承接节点。"

    def run(self, images, audio, enabled=False, fps=24, prompt=None):
        if not enabled:
            return (images, audio)

        # 帧数只有一个来源：本图里的「承接上段 latent」。没有它就不裁——宁可不动，也不误裁。
        n = resolve_carry_frames(prompt, 0)
        if n <= 0:
            logging.warning(
                "[easy-ui] EasyH3TrimHead：本图里找不到「承接上段 latent」，无法确定该裁多少帧 → 不裁。"
                "若本段确实续接了，请检查承接节点是否被 bypass。"
            )
            return (images, audio)
        logging.info("[easy-ui] EasyH3TrimHead：裁头帧数取自本图承接节点 = %d", n)
        total = int(images.shape[0])
        if total <= n:
            raise ValueError(
                f"[easy-ui] EasyH3TrimHead：本段只有 {total} 帧，不足以裁掉 {n} 帧重叠区。"
                "请检查续接引导帧数是否大于段时长。"
            )

        kept = images[n:]
        logging.info("[easy-ui] EasyH3TrimHead：画面 %d → %d 帧（裁掉开头 %d 帧）", total, int(kept.shape[0]), n)

        if not isinstance(audio, dict) or "waveform" not in audio:
            return (kept, audio)

        try:
            import torch  # type: ignore
        except Exception:  # pragma: no cover
            return (kept, audio)

        waveform = audio["waveform"]
        sr = int(audio.get("sample_rate") or 0)
        if sr <= 0:
            return (kept, audio)
        offset = int(round(n / float(max(1, int(fps))) * sr))
        if offset <= 0 or offset >= int(waveform.shape[-1]):
            logging.warning(
                "[easy-ui] EasyH3TrimHead：音频偏移 %d 超出音频长度 %d，音频不裁", offset, int(waveform.shape[-1])
            )
            return (kept, audio)
        trimmed = dict(audio)
        trimmed["waveform"] = waveform[..., offset:]
        logging.info(
            "[easy-ui] EasyH3TrimHead：音频裁掉 %d 采样点（%.3f 秒 @ %d Hz）",
            offset,
            offset / float(sr),
            sr,
        )
        return (kept, trimmed)


# ============================================================
# 5. 闭环漂移校正
# ============================================================
#
# 潜空间续接是自回归的：每段都从噪声起步，只有上一段的 7 枚 token 被钉住。
# 每过一次采样器，画面分布都会朝模型均值滑一点，亮度/饱和度/对比度逐段累积漂移
# ——这就是「段数越多画面越脏」。像素级调色救不了，因为漂移过的 latent 仍会原样
# 传给下一段。
#
# 做法是在 latent 里形成反馈：第 1 段采样后记录视频 latent 的逐通道 mean/std 作锚点，
# 之后每段只把**新生成的 token**向锚点做仿射校正；被承接的 7 枚逐位不动（接缝不受
# 影响），紧接着再做几枚渐变避免统计突变。校正后的结果连同锚点一起落盘，所以
# 「一次跑一段」的链也在闭环里。

# 锚点校正强度默认值（与 lanxi 的 drift_anchor 默认一致）
DEFAULT_DRIFT_STRENGTH = 0.35
# 跳过承接 token 后，用几枚 token 渐变过渡到全强度
DEFAULT_DRIFT_RAMP = 3
# lock_first 关掉时锚点的 EMA 系数（慢跟随，避免锚点被漂移本身带跑）
DRIFT_EMA_KEEP = 0.75


def video_channel_stats(video):
    """逐通道 (mean, std)，在 B/T/H/W 上归约 → 各 24 个 float32。"""
    import torch  # type: ignore

    value = video.float()
    mean = value.mean(dim=(0, 2, 3, 4))
    std = value.std(dim=(0, 2, 3, 4)).clamp_min(1e-3)
    return mean.detach(), std.detach()


def apply_drift_anchor(video, anchor, strength, skip_tokens=0, ramp_tokens=0):
    """把视频 latent 向锚点做仿射校正，前 `skip_tokens` 枚保持逐位不变。

    `skip_tokens` 是被承接的 token（从上一段原样拷来、mask=0 冻结），动它就会
    移动接缝，所以权重严格为 0；随后 `ramp_tokens` 枚从 1/ramp 线性升到 1.0，
    避免统计量在接缝后第一枚突然跳变。音频不参与：它的连续性由硬锁/羽化管。
    """
    import torch  # type: ignore

    mean, std = video_channel_stats(video)
    a_mean, a_std = anchor
    a_mean = a_mean.to(device=video.device, dtype=torch.float32)
    a_std = a_std.to(device=video.device, dtype=torch.float32)
    if int(a_mean.numel()) != int(mean.numel()):
        raise ValueError(
            f"[easy-ui] 漂移锚点通道数 {int(a_mean.numel())} 与本段 {int(mean.numel())} 不一致"
        )
    strength = max(0.0, min(1.0, float(strength)))
    target_mean = mean + (a_mean - mean) * strength
    target_std = (std + (a_std - std) * strength).clamp_min(1e-3)
    scale = target_std / std
    shape = (1, -1, 1, 1, 1)
    corrected = (video.float() - mean.reshape(shape)) * scale.reshape(shape) + target_mean.reshape(shape)
    corrected = corrected.to(dtype=video.dtype)

    total = int(video.shape[2])
    skip = max(0, min(int(skip_tokens), total))
    ramp = max(0, min(int(ramp_tokens), total - skip))
    if skip or ramp:
        weight = torch.ones(total, device=video.device, dtype=video.dtype)
        if skip:
            weight[:skip] = 0
        for offset in range(ramp):
            weight[skip + offset] = (offset + 1) / float(ramp)
        corrected = video + (corrected - video) * weight.reshape(1, 1, total, 1, 1)
    return corrected, skip, ramp


class EasyH3DriftAnchor:
    """闭环漂移校正：把本段新生成的 latent 向第 1 段的分布做仿射拉回。

    插在采样器之后、`EasyH3LatentSave` 之前。链首那一段没有锚点可依，节点会把
    本段统计量记为锚点（`_easy_anchor`）并原样透传；之后的段拿 `anchor_latent`
    （接「上段衔接控制」的同一条 pass1/pass2 输出）读回锚点，只校正新 token。

    - `strength`：0 = 关闭（原样透传）；0.25~0.5 推荐；1.0 = 完全匹配锚点分布，
      场景本身有明显明暗变化时会过度压制。
    - `lock_first`：开 = 锚点永远是第 1 段（推荐，防单调漂移）；关 = 0.75/0.25
      EMA 慢跟随，适合光照本来就会渐变的内容。
    - **承接帧数没有参数**：运行时读取本图「承接上段 latent」的 `frames`
      （`resolve_carry_frames`），保证与锁帧/裁头用的是同一个数。读不到（承接节点
      被 bypass、单独跑子图）就按「本段未承接」处理，跳过 0 枚——宁可少校正，
      也不去动接缝。
    - `ramp_tokens`：**单位是 token**（不是帧），接缝之后几枚 token 渐变到全强度，
      默认 3 ≈ 10 帧 ≈ 0.4 s。每枚 token 覆盖 1~4 帧，别跟帧数混着看。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "接采样器的 latent 输出（必须在采样之后）"}),
                "strength": ("FLOAT", {"default": DEFAULT_DRIFT_STRENGTH, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "校正强度：0=关闭；0.25~0.5 推荐；1.0=完全匹配第 1 段分布"}),
                "lock_first": ("BOOLEAN", {"default": True,
                                           "tooltip": "开=锚点永远锁定第 1 段（防单调漂移）；关=慢跟随新段"}),
                "ramp_tokens": ("INT", {"default": DEFAULT_DRIFT_RAMP, "min": 0, "max": 64,
                                        "tooltip": "接缝之后几枚 token 渐变到全强度（单位是 token，不是帧）"}),
            },
            "optional": {
                "anchor_latent": ("LATENT", {"tooltip": "接「上段衔接控制」的 pass1_latent / pass2_latent，"
                                                         "用来读回上段存的锚点；链首不接或接空标记即可"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("闭环漂移校正：第 1 段记录视频 latent 逐通道均值/方差作锚点，之后每段只把新生成的部分"
                   "向锚点做仿射校正，承接的帧逐位不动（接缝不受影响）。解决长链越跑越亮/越脏。")

    def run(self, latent, strength=DEFAULT_DRIFT_STRENGTH, lock_first=True,
            ramp_tokens=DEFAULT_DRIFT_RAMP, anchor_latent=None, prompt=None):
        if float(strength) <= 0.0:
            return (latent, "漂移校正：关（strength=0，原样透传）")

        video, audio = split_av(latent, "EasyH3DriftAnchor.latent")

        anchor = None
        if anchor_latent is not None and not is_empty_latent(anchor_latent):
            anchor = anchor_latent.get("_easy_anchor")
        if anchor is None:
            anchor = video_channel_stats(video)
            out = dict(latent)
            out["_easy_anchor"] = anchor
            logging.info("[easy-ui] EasyH3DriftAnchor：链首无锚点 → 以本段分布建立锚点（%d 通道）", int(anchor[0].numel()))
            return (out, "锚点建立：已记录本段逐通道 mean/std，后续段向它校正")

        # 跳过多少帧只有一个来源：本图里的「承接上段 latent」。没有它就按「未承接」处理（skip=0）。
        # 必须与承接侧同口径（`align_overlap_frames` 向下取整）——若用四舍五入的
        # `align_tail_frames`，非合法值会让两边分叉（承接侧锁 22 帧、这里跳过 39 帧），
        # 中间被锁的 token 就被校正动了，接缝随之偏移。
        carry_aligned = resolve_carry_frames(prompt, 0)
        if carry_aligned <= 0:
            logging.warning(
                "[easy-ui] EasyH3DriftAnchor：本图里找不到「承接上段 latent」→ 本段按未承接处理，"
                "不跳过任何 token。若本段确实续接了，请检查承接节点是否被 bypass。"
            )
        skip = video_tokens_for(carry_aligned) if carry_aligned > 0 else 0
        corrected, skip, ramp = apply_drift_anchor(video, anchor, strength, skip, ramp_tokens)

        if lock_first:
            new_anchor = anchor
            mode = "锁定第 1 段"
        else:
            c_mean, c_std = video_channel_stats(corrected)
            new_anchor = (
                anchor[0] * DRIFT_EMA_KEEP + c_mean * (1.0 - DRIFT_EMA_KEEP),
                anchor[1] * DRIFT_EMA_KEEP + c_std * (1.0 - DRIFT_EMA_KEEP),
            )
            mode = "慢跟随（EMA 0.75）"

        out = dict(latent)
        out["samples"] = type(latent["samples"])([corrected, audio])
        out["_easy_anchor"] = new_anchor
        msg = (f"漂移校正：强度 {float(strength):.2f} ｜ {mode} ｜ "
               f"跳过承接 {skip} token（{carry_aligned} 帧）、渐变 {ramp} 枚")
        logging.info("[easy-ui] EasyH3DriftAnchor %s", msg)
        return (out, msg)


def build_prefix_mask(torch, ref, weights, time_dim: int, mask_shape: str):
    """按权重序列构造 `noise_mask`（0 = 保留输入、采样中不更新；1 = 完全去噪）。

    `time_dim`：video 用 2，audio 用 -1。`compact` 档把非时间维压成 1 靠广播省内存，
    `full` 档逐元素对齐——两者语义等价，留开关只为真机排障。
    """
    ndim = int(getattr(ref, "ndim", 0))
    dim = time_dim if time_dim >= 0 else ndim + time_dim
    if mask_shape == "full":
        mask = torch.ones_like(ref[:, :1])
    else:
        shape = [1] * ndim
        shape[0] = int(ref.shape[0])
        shape[dim] = int(ref.shape[dim])
        mask = torch.ones(tuple(shape), dtype=ref.dtype, device=ref.device)
    n = len(weights)
    if n:
        seq = torch.tensor(quantize_noise_mask(weights), dtype=ref.dtype, device=ref.device)
        if dim == 2:
            mask[:, :, :n] = seq.view(1, 1, n, *([1] * (mask.ndim - 3)))
        else:
            mask[..., :n] = seq
    return mask


class EasyH3LatentCarry:
    """承接：把上段尾部 latent **物理覆写**到本段开头，并用 `noise_mask` 锁住。

    `YL_LatentCarry` 的改名移植（类名 / 显示名都不同，两个节点包同时安装不会互相覆盖）。
    数值口径完全一致：同样的对齐、同样的 token 数、同样的 taper 权重与 1/256 量化。

    为什么需要「物理覆写」而不是只走条件通道：一采从噪声起跑，看不到上段潜状态时
    构图会自己另起一套，后面的高清阶段只能在一个错的构图上修。物理覆写等于把上段
    真实状态直接放进本段的初始 latent。

    三个可选参数：

    - `carry_audio`：音频一起承接。关掉则音频完全重新生成，但仍会给一路全 1 遮罩
      （采样器要求两路 mask 齐备）。
    - `mask_shape`：`compact`（广播）/ `full`（逐元素），语义等价。
    - `taper_steps`：**视频**前缀取值策略。`0` = 整个前缀硬锁；`>0`（默认 4）时更早
      的 token 放开为 1.0 自由重生成、末端 4 枚线性递减到 0 严格锁死。放开远端是为了
      让模型把上段状态调整到与本段上下文自洽（全锁会把整段亮度漂移放大），而接缝质量
      由紧贴新内容的那几枚决定，必须锁死。
    - `audio_feather`：**音频**交接羽化，默认 8 tick≈0.2 s，别关。音频要的不是锁死
      而是平滑：末端若也停在 0，模型接手时看到一堵冻结的墙，会在那里重新起句（实测
      成片开头多一个 ~0.1 s 的同音色短音节）。`>0` 时前缀末端这 8 枚从 0 线性升到
      1.0，边界两侧都是 1.0，中间几枚的分数权重相当于上段音频淡出、新内容淡入。

    链首片段：`pre_seg_latent` 是 `EasyH3Continue` 关闭时给出的空标记 → 原样透传、
    不加 mask，本段等价于一次普通生成。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "pre_seg_latent": ("LATENT", {"tooltip": "上一段的尾部 latent：接「H3 续接 · 上段衔接控制」的 "
                                                         "pass1_latent / pass2_latent；链首时为该节点给出的空标记"}),
                "frames": ("INT", {"default": DEFAULT_CARRY_FRAMES, "min": 1, "max": 4096,
                                   "tooltip": "承接帧数，须为 17k+5（22/39/56…）；"
                                              "从存档尾部切这么多帧，非合法值向下对齐"}),
            },
            "optional": {
                "carry_audio": ("BOOLEAN", {"default": True}),
                "mask_shape": (MASK_SHAPES, {"default": "compact"}),
                "taper_steps": ("INT", {"default": DEFAULT_TAPER_STEPS, "min": 0, "max": 64,
                                        "tooltip": "视频：末端锁死的新旧过渡 token 数；0 = 整个前缀硬锁"}),
                "audio_feather": ("INT", {"default": DEFAULT_AUDIO_FEATHER, "min": 0, "max": 64,
                                          "tooltip": "音频：末端淡出到新内容的 tick 数（40 tick≈1 秒），默认 8，别关。"
                                                     "0 = 整段硬锁，模型会在解锁处重新起句，成片开头多一个短音节"}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "把上段尾部 latent 覆写到本段开头并加 mask（续接）；音频末端羽化，避免解锁处冒出音节。链首（空标记）时原样透传。"

    def run(self, latent, pre_seg_latent, frames, carry_audio=True,
            mask_shape="compact", taper_steps=DEFAULT_TAPER_STEPS,
            audio_feather=DEFAULT_AUDIO_FEATHER):
        # 链首：没有上游 latent → 不覆写、不加 mask
        if is_empty_latent(pre_seg_latent):
            reason = pre_seg_latent.get("_easy_reason", "无上游 latent")
            logging.info("[easy-ui] EasyH3LatentCarry：%s —— 本段不做物理承接", reason)
            return (latent,)

        try:
            import torch  # type: ignore
            from comfy.nested_tensor import NestedTensor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"[easy-ui] 本节点需要 ComfyUI 运行环境：{exc}") from exc

        target_video, target_audio = split_av(latent, "EasyH3LatentCarry.latent")
        src_video, src_audio = split_av(pre_seg_latent, "EasyH3LatentCarry.pre_seg_latent")

        # ── 跨段一致性：latent 是空间网格，无法干净地 resize，只能拒绝 ──
        if int(src_video.shape[1]) != int(target_video.shape[1]):
            raise ValueError(
                f"[easy-ui] 上游 latent 通道数 {int(src_video.shape[1])} 与本段 "
                f"{int(target_video.shape[1])} 不一致"
            )
        if (int(src_video.shape[3]), int(src_video.shape[4])) != (
            int(target_video.shape[3]), int(target_video.shape[4])
        ):
            raise ValueError(
                "[easy-ui] 上游 latent 的空间尺寸与本段不一致："
                f"上游 {int(src_video.shape[4]) * LATENT_TO_PIXELS}x"
                f"{int(src_video.shape[3]) * LATENT_TO_PIXELS}，本段 "
                f"{int(target_video.shape[4]) * LATENT_TO_PIXELS}x"
                f"{int(target_video.shape[3]) * LATENT_TO_PIXELS}。"
                "承接要求跨段分辨率完全一致（不做隐式缩放）——低清档接低清、高清档接高清"
            )

        carry_frames = align_overlap_frames(frames)
        tokens = video_tokens_for(carry_frames)
        if int(src_video.shape[2]) < tokens:
            raise ValueError(
                f"[easy-ui] 上游 latent 只有 {int(src_video.shape[2])} 个 token，"
                f"不足以提供 {tokens} 个（{carry_frames} 帧）。"
                "把上段的「保存尾部帧数」调大，或把本段「承接帧数」调小"
            )
        if int(target_video.shape[2]) < tokens:
            raise ValueError(
                f"[easy-ui] 本段 latent 只有 {int(target_video.shape[2])} 个 token，"
                f"装不下 {tokens} 个（{carry_frames} 帧）重叠——本段太短了："
                f"要么缩短重叠帧数，要么加长本段时长"
            )

        # ── 视频：尾部 tokens 枚覆写本段开头 ──
        video = target_video.clone()
        video[:, :, :tokens] = src_video[:1, :, -tokens:].to(
            dtype=video.dtype, device=video.device
        )
        video_weights = prefix_mask_weights(tokens, taper_steps)
        taper_n = min(max(0, int(taper_steps)), tokens)
        video_mask = build_prefix_mask(torch, video, video_weights, 2, mask_shape)

        samples = [video, target_audio.clone()]
        masks = [video_mask]

        # ── 音频：同样覆写开头（时间轴按 40 tick/s 换算）──
        audio_tokens = 0
        if carry_audio:
            audio_tokens = min(
                audio_tokens_for(carry_frames),
                int(src_audio.shape[-1]),
                int(target_audio.shape[-1]),
            )
            if audio_tokens < 1:
                raise ValueError("[easy-ui] 上游 latent 的音频轨长度不足 1 个 token，无法承接音频")
            audio = samples[1]
            audio[..., :audio_tokens] = src_audio[:1, ..., -audio_tokens:].to(
                dtype=audio.dtype, device=audio.device
            )
            # 音频走「末端淡出」而不是硬锁：硬锁会留下 0→1 的阶跃，模型在解锁处
            # 重新起句（实测成片开头多一个 ~0.1 s 的同音色短音节）。羽化到 1.0 后
            # 边界两侧都是 1.0，mask 连续；中间几枚的分数权重相当于上段音频淡出。
            audio_weights = prefix_feather_weights(audio_tokens, audio_feather)
            masks.append(build_prefix_mask(torch, audio, audio_weights, -1, mask_shape))
        else:
            audio_weights = []
            masks.append(build_prefix_mask(torch, samples[1], [], -1, mask_shape))

        # ── 相位自检：合法段长下「尾 tokens 枚」应正好覆盖 carry_frames 帧 ──
        span = tail_frame_span(tokens, int(src_video.shape[2]))
        if span != carry_frames:
            logging.warning(
                "[easy-ui] EasyH3LatentCarry 相位提醒：上游 latent 尾部 %d 枚覆盖 %d 帧，"
                "而配置的承接帧数是 %d（上游 token 数 %d 不是 5n+2，通常意味着上游段长"
                "不是 17k+5 帧）。承接仍会继续，但锁定的长度与预期不同。",
                tokens, span, carry_frames, int(src_video.shape[2]),
            )

        logging.info(
            "[easy-ui] EasyH3LatentCarry 物理承接 ｜ 承接帧数=%d → token=%d（实际覆盖 %d 帧）"
            " ｜ 音频 token=%s（羽化 %s）｜ mask_shape=%s ｜ taper=%s ｜ 前缀权重=%s ｜ 本段共 %d 帧",
            carry_frames,
            tokens,
            span,
            audio_tokens if carry_audio else "不接",
            ("整段硬锁" if audio_feather <= 0 else f"末端 {min(int(audio_feather), audio_tokens)} 枚淡出")
            if carry_audio else "-",
            mask_shape,
            "硬锁（整段只读）" if taper_n == 0 else f"末端 {taper_n} 枚锁死、远端 {tokens - taper_n} 枚放开",
            [round(w, 4) for w in video_weights],
            frame_count_of_tokens(int(video.shape[2])),
        )
        return ({"samples": NestedTensor(samples), "noise_mask": NestedTensor(masks)},)


NODE_CLASS_MAPPINGS = {
    "EasyH3LatentSave": EasyH3LatentSave,
    "EasyH3LatentLoad": EasyH3LatentLoad,
    "EasyH3Continue": EasyH3Continue,
    "EasyH3TrimHead": EasyH3TrimHead,
    "EasyH3LatentCarry": EasyH3LatentCarry,
    "EasyH3DriftAnchor": EasyH3DriftAnchor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EasyH3LatentSave": "H3 续接 · 保存尾部 latent",
    "EasyH3LatentLoad": "H3 续接 · 读取尾部 latent",
    "EasyH3Continue": "H3 续接 · 上段衔接控制",
    "EasyH3TrimHead": "H3 续接 · 裁掉重叠头部",
    "EasyH3LatentCarry": "H3 续接 · 承接上段 latent",
    "EasyH3DriftAnchor": "H3 续接 · 漂移校正",
}
