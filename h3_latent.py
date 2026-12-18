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

# token 帧数相位：FRAME_PER_TOKEN = (1,4,4,4,4)，按 token 绝对序号 mod 5 取帧数。
# 合法段长 5+17k 的 token 数 = 5k+2，恒落在「相位 2」上；存档切点必须同相位（见 seam_cut_for）。
PHASE_TOKENS_MOD = 5
PHASE_TAIL_MOD = 2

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

    ⚠ 这个函数会先 `align_tail_frames` 把帧数对齐到 5+17n 网格，**只适用于
    「本身就是合法段长」的地方**（承接帧数、存档尾部帧数）。凡是要把
    「任意帧位置」换算成 tick，必须用 `tick_at_frame()`（见下）——网格对齐会
    最多差 4 帧 / 150 ms（2026-12-17 实测踩过）。
    """
    return max(1, round(align_tail_frames(frames) / 24.0 * 40.0))


def archive_audio_tokens(tail_frames: int) -> int:
    """存档要留的音频 tick 数 = 尾部帧数 + 接缝重叠余量（最大 16 帧）。

    下一段音频承接长度 = `tick_at_frame(承接帧 + 接缝重叠帧)`；而接缝重叠
    `seam_skip` 是存档切点相位对齐（`seam_cut_for`，t % 5 == 2）向下让出的帧数，
    最多 4 枚 token = 16 帧。余量必须覆盖最大接缝，否则存档音频被 `min()` 截短，
    接缝处残留静音或音频整体错位（旧版只留 4 帧余量，seam=12 时会差 13 tick）。
    """
    return tick_at_frame(align_tail_frames(tail_frames) + 16)


def tick_at_frame(frames: int) -> int:
    """帧位置 → 音频 tick 数（40 tick/s），**不做 17k+5 网格对齐**。

    这是「帧 ↔ tick」换算的唯一正确口径：`audio_tokens_for()` 会先
    `align_tail_frames` 把帧数拉到最近的 5+17n 网格，最多差 4 帧（150 ms）。
    2026-12-17 实测踩过这个坑：存档的音频切点用 `audio_tokens_for(383)`
    得到 632 tick（= 帧 379.2），而视频切点是帧 383 —— 音频比视频早了 3.8 帧，
    下一段承接时人声与嘴型在接缝处错开约 160 ms，表现为画面抖动。

    帧与 tick 本来就不同栅格（24 fps vs 40 tick/s），换算必然带 ±0.5 tick
    （±12.5 ms）的量化误差——那是不可消除的，只要**所有环节用同一个公式**，
    误差就不会在链路里累积。
    """
    return max(1, int(round(int(frames) * 40.0 / 24.0)))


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


def resolve_continuing(prompt, default=False) -> bool:
    """从本次提交的图里读「是否续接上段」（EasyH3Continue.enabled）。

    与 `resolve_carry_frames` 同一模式：续接与否的唯一事实来源是 Continue 节点的
    开关，其它节点（段长计算 / 音频补齐 / 存档裁剪）需要这个事实时直接读图，
    不必在图里再拉一根 BOOLEAN 连线。

    - 图里没有 Continue 节点 → `default`（链首）
    - 多个 Continue 且开关不一致 → **报错**，不猜
    """
    if not isinstance(prompt, dict):
        return default
    values = set()
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != "EasyH3Continue":
            continue
        values.add(bool((node.get("inputs") or {}).get("enabled")))
    if not values:
        return default
    if len(values) > 1:
        raise ValueError(
            f"[easy-ui] 图里有多个「上段衔接控制」节点，且续接开关不一致：{sorted(values)}。"
            "同一张图里续接与否必须统一，请先统一。"
        )
    return values.pop()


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


def tokens_up_to(frames: int) -> int:
    """帧位置 → 完整覆盖 [0, frames) 的 token 数（即帧位置处的 token 边界序号）。

    `frame_count_of_tokens(t)` 是第 t 枚 token 的结束帧（token 边界）；本函数返回
    不超过 `frames` 的最大边界序号。`frames` 本身是边界时返回值正好切在它上面。
    """
    f = max(0, int(frames))
    t = 0
    while frame_count_of_tokens(t + 1) <= f:
        t += 1
        if t > 100000:  # pragma: no cover - 防御，正常远小于此
            break
    return t


def seam_cut_for(content_end: int) -> tuple:
    """音频窗口结束帧 → 存档切点。返回 `(archive_end, seam_skip_frames)`。

    latent 只能按 token 边界裁，而 `content_end`（承接帧 + 音频窗口帧）通常不在
    边界上。存档必须**向下**取到最近的边界：向上取会把补帧/超出窗口的内容带进
    存档，下一段的承接起点就落在补帧区，接缝必然跳变（2026-12-17 V1.2 实测）。
    落下的差值 `seam_skip` 由 `EasyH3Continue` 透传给下一段，出片时精确跳过——
    接缝零重复、零缺失。

    ⚠ 切点还必须**相位对齐**：`FRAME_PER_TOKEN = (1,4,4,4,4)` 按 token 的绝对序号
    取模，同一枚 token 落在不同位置覆盖的帧数不同。存档尾部 token 会被搬到下一段
    的位置 0 起，若切点 t 不是 `2 mod 5`，尾部 12 枚（42 帧内容）会被当成 39 帧
    解读 —— 时间轴被压缩、相位错位，模型接着生成的第一枚 token 就会跳一下
    （2026-12-18 实测：切在 t=105 时接缝位移 2~4 px、MAE 5~11；相位对齐后应消失）。
    承接 token 数恒为 5k+2（7/12/17…），所以要求 `t % 5 == 2`（等价于「尾部
    token 段的起点落在 5 的整数倍上」），最多向下多让 4 枚 token（≤16 帧）。
    """
    end_frame = int(content_end)
    t = tokens_up_to(end_frame)
    while t >= 2 and t % PHASE_TOKENS_MOD != PHASE_TAIL_MOD:
        t -= 1
    if t < 2:
        raise ValueError(
            f"[easy-ui] 音频窗口结束帧 {end_frame} 太短，凑不出合法的存档切点"
            "（至少要覆盖 2 枚 token / 5 帧，且切点需相位对齐）。请检查音频切片时长。"
        )
    archive_end = frame_count_of_tokens(t)
    return archive_end, end_frame - archive_end


# 视频前缀末端 taper 到 0 的默认 token 数（0 = 整个前缀硬锁）
DEFAULT_TAPER_STEPS = 4
# 音频前缀末端淡出到 1.0 的默认 tick 数（40 tick ≈ 1 秒；0 = 整段硬锁）。
# 8 是实测消掉「解锁处多一个短音节」的唯一有效手段：2026-12-09 的对照里，
# 37+8 开头峰值 0.035，而 36+0 是 0.198。别关。
DEFAULT_AUDIO_FEATHER = 8
# noise_mask 形状档位：compact（广播省内存）/ full（逐元素对齐）
MASK_SHAPES = ["compact", "full"]

# 漂移校正默认值（放在前面：EasyH3LatentSave 的内嵌漂移校正默认参数要用到）
# 锚点校正强度默认值（与 lanxi 的 drift_anchor 默认一致）
DEFAULT_DRIFT_STRENGTH = 0.35
# 跳过承接 token 后，用几枚 token 渐变过渡到全强度
DEFAULT_DRIFT_RAMP = 3
# lock_first 关掉时锚点的 EMA 系数（慢跟随，避免锚点被漂移本身带跑）
DRIFT_EMA_KEEP = 0.75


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
                "drift_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "闭环漂移校正强度（内嵌，采样后、裁档前做）：0=关闭（默认，兼容老图）；"
                                                        "0.25~0.5 推荐（官方口径 0.35）。只校正新生成的 token，承接的前缀逐位不动。"
                                                        "上游已挂「漂移校正」节点（latent 带锚点）时本项自动跳过，不会重复校正"}),
                "drift_ramp_tokens": ("INT", {"default": DEFAULT_DRIFT_RAMP, "min": 0, "max": 64,
                                              "tooltip": "接缝之后几枚 token 渐变到全强度（单位 token，不是帧）"}),
            },
            "optional": {
                "original_audio": ("AUDIO", {"tooltip": "接本段驱动音频切片（如人声分离后的切片）。接上后存档不再从"
                                                      "latent 末端取，而是裁到「承接帧 + 音频窗口」结束时刻的最近"
                                                      "token 边界——把补齐的尾部静音帧排除在存档外，下一段承接的"
                                                      "起点就不会落进补帧区；落下的差值写进元数据 seam_skip_frames，"
                                                      "由下一段 EasyH3Continue 透传、出片时精确跳过。不接 = 老行为"}),
                "prev_seam_skip": ("INT", {"default": 0, "min": 0, "max": 64,
                                           "tooltip": "上段存档的接缝重叠帧（接 EasyH3Continue 的 prev_seam_skip 输出）。"
                                                      "内容止点必须含接缝：出片窗口终点 = 承接 + 接缝 + 窗口，"
                                                      "少算接缝会让下一段出片起点落在上一段出片范围内，造成几帧重复（卡顿）"}),
                "anchor_latent": ("LATENT", {"tooltip": "可选：接「上段衔接控制」的 pass1_latent（用来读回上段存档里的漂移锚点）。"
                                                          "链首接空标记/不接 → 以本段分布建立锚点"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "file")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    # 它常常是整张图的终点（一采/二采两条支路都在这里收口），必须声明为输出节点，
    # 否则 ComfyUI 会判定 `prompt_no_outputs` 而直接 400 —— 同时仍可被下游连线消费。
    OUTPUT_NODE = True
    DESCRIPTION = "保存本段 H3 AV latent（默认只存续接要用的尾部，体积恒定约 5 MB）。接上 original_audio 后存档自动裁到音频窗口结束的最近 token 边界。透传 latent 供后续解码。"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """有文件系统副作用，必须永不缓存（否则同名覆盖时第二次执行不会真正重写）。"""
        return float("NaN")

    def run(self, latent, file, scope=SCOPE_TAIL, tail_frames=DEFAULT_SAVE_TAIL_FRAMES,  # noqa: A002 - 字段名由协议固定
            drift_strength=0.0, drift_ramp_tokens=DEFAULT_DRIFT_RAMP,
            original_audio=None, prev_seam_skip=0, anchor_latent=None, prompt=None):
        try:
            import safetensors.torch as st
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"[easy-ui] 保存 latent 需要 safetensors（ComfyUI 自带）：{exc}") from exc

        if not is_safe_name(file):
            raise ValueError(f"[easy-ui] 保存文件名非法（不得为空、绝对路径或含 ..）：{file!r}")

        video, audio = split_av(latent, "EasyH3LatentSave.latent")
        src_video_shape = shape_str(video)
        src_audio_shape = shape_str(audio)

        # ── 内嵌漂移校正（可选）：采样后、裁档前，把本段新生成的 token 向锚点拉回 ──
        # 与独立节点 EasyH3DriftAnchor 同一套算法（apply_drift_anchor），内嵌在这里是为了
        # 不新增节点：EasyH3LatentSave 本来就在采样之后、解码/存档之前，位置天然合适。
        # 上游已挂漂移校正节点时 latent 会带 `_easy_anchor` → 自动跳过，不会重复校正。
        if float(drift_strength) > 0.0:
            existing = latent.get("_easy_anchor") if isinstance(latent, dict) else None
            if existing is not None:
                drift_note = "上游已校正（latent 带锚点）→ 跳过"
            else:
                anchor = None
                if anchor_latent is not None and not is_empty_latent(anchor_latent):
                    anchor = anchor_latent.get("_easy_anchor")
                if anchor is None:
                    anchor = video_channel_stats(video)
                    drift_note = f"锚点建立（{int(anchor[0].numel())} 通道，链首/无上段锚点）"
                else:
                    carry_aligned = resolve_carry_frames(prompt, 0)
                    skip = video_tokens_for(carry_aligned) if carry_aligned > 0 else 0
                    video, skip, ramp = apply_drift_anchor(video, anchor, drift_strength, skip, drift_ramp_tokens)
                    drift_note = (f"强度 {float(drift_strength):.2f} ｜ 跳过承接 {skip} token"
                                  f"（{carry_aligned} 帧）、渐变 {ramp} 枚")
                out = dict(latent)
                out["samples"] = type(latent["samples"])([video, audio])
                out["_easy_anchor"] = anchor
                latent = out
            logging.info("[easy-ui] EasyH3LatentSave 漂移校正：%s", drift_note)

        # ── 音频窗口裁档：确定存档在 latent 时间轴上的结束位置 ──
        # 不接 original_audio：窗口=None，存档仍从 latent 末端取（老行为）。
        seam_note = ""
        window_frames = None
        content_end = None
        cut = None  # (video_token_end, audio_tick_end)；None = 老行为（从末端切）
        if isinstance(original_audio, dict) and original_audio.get("waveform") is not None:
            sr = int(original_audio.get("sample_rate") or 0)
            wf = original_audio["waveform"]
            if sr <= 0 or int(wf.ndim) < 1:
                raise ValueError("[easy-ui] original_audio 的采样率/波形非法，无法测量音频窗口")
            slice_sec = int(wf.shape[-1]) / float(sr)
            window_frames = max(1, round(slice_sec * 24.0))
            continuing = resolve_continuing(prompt, default=False)
            carry = resolve_carry_frames(prompt, DEFAULT_CARRY_FRAMES) if continuing else 0
            # 内容止点必须与 EasyH3TrimHead 的出片终点同口径：承接 + 接缝重叠 + 窗口。
            # 少算 seam 会让存档止点偏早、下一段出片起点落进本段出片范围（几帧重复 → 卡顿）。
            seam = max(0, int(prev_seam_skip or 0))
            content_end = int(carry) + seam + window_frames
            total_frames = frame_count_of_tokens(int(video.shape[2]))
            if content_end > total_frames:
                raise ValueError(
                    f"[easy-ui] 音频窗口结束帧 {content_end}（承接 {carry} + 窗口 {window_frames}）"
                    f"超出本段 latent 长度 {total_frames} 帧。"
                    "请把段长对齐节点（EasyH3SegmentAudioPad）接回视频长度输入，"
                    "或加长本段时长。"
                )
            archive_end, seam_skip = seam_cut_for(content_end)
            video_token_end = tokens_up_to(archive_end)
            # 音频切点必须覆盖到**内容止点**（content_end），不能跟视频一起切在 archive_end：
            # 下一段的音频承接区 = raw 帧 [0, 承接帧+接缝重叠) = 内容帧 [archive_end-承接帧, content_end)，
            # 尾部这 `seam_skip` 帧的音频不在视频 token 里、但必须在音频里，否则承接时会被
            # 截成更早的一段（音频整体错位 0.5 s、接缝落成静音）。tick_at_frame 不做 17k+5 网格对齐。
            audio_tick_end = tick_at_frame(content_end)
            if video_token_end < video_tokens_for(tail_frames):
                raise ValueError(
                    f"[easy-ui] 存档切点 {archive_end} 帧不足以提供尾部 {tail_frames} 帧。"
                    "请调小「尾部帧数」或改存「Full latent」。"
                )
            if audio_tick_end < archive_audio_tokens(tail_frames):
                raise ValueError(
                    f"[easy-ui] 存档切点 {archive_end} 帧对应的音频 tick（{audio_tick_end}）"
                    f"不足以提供尾部 {tail_frames} 帧 + 接缝余量（{archive_audio_tokens(tail_frames)} tick）。"
                    "请调小「尾部帧数」。"
                )
            cut = (video_token_end, audio_tick_end)
            seam_note = (
                f" ｜ 音频窗口 {window_frames} 帧（{slice_sec:.3f}s）+ 承接 {carry} + 接缝重叠 {seam}"
                f" → 内容止于 {content_end} 帧，存档裁到 {archive_end} 帧（seam_skip={seam_skip}）"
            )
            logging.info("[easy-ui] EasyH3LatentSave：%s", seam_note)

        meta_scope = "full"
        if scope == SCOPE_TAIL:
            if cut is not None:
                video_token_end, audio_tick_end = cut
                tokens = video_tokens_for(tail_frames)
                atokens = archive_audio_tokens(tail_frames)
                video = video[:, :, video_token_end - tokens:video_token_end]
                audio = audio[..., :audio_tick_end][..., -atokens:]
            else:
                tokens = video_tokens_for(tail_frames)
                atokens = archive_audio_tokens(tail_frames)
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
            if cut is not None:
                video_token_end, audio_tick_end = cut
                video = video[:, :, :video_token_end]
                audio = audio[..., :audio_tick_end]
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
        if cut is not None:
            # 接缝簿记：下一段 EasyH3Continue 读 prev_seam_skip 用（老存档没有这几项 → 按 0）
            metadata["window_frames"] = str(window_frames)
            metadata["content_end_frames"] = str(content_end)
            metadata["archive_end_frames"] = str(archive_end)
            metadata["seam_skip_frames"] = str(seam_skip)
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
    meta: dict = {}
    try:
        with st.safe_open(full, framework="pt") as fh:
            meta = dict(fh.metadata() or {})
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
    # 把「上段存档的接缝重叠帧数」随 latent 带下去：下游 EasyH3LatentCarry 要用它
    # 把音频承接长度对齐到本段头静音长度（消除接缝处的静音空洞）。
    # 这个值本来就在存档元数据里（EasyH3Continue 读的是同一个），这里顺路带一份，
    # 免得承接节点再读一次盘。
    out["_easy_seam_skip"] = seam_skip_of(meta)
    return out


# ============================================================
# 3. 门控：是否续接
# ============================================================


def read_latent_metadata(file: str) -> dict:
    """读 latent 文件的 safetensors 元数据（找不到/读不了返回空 dict，不抛错）。"""
    if not is_safe_name(file):
        return {}
    full = resolve_latent_file(file)
    if full is None:
        return {}
    try:
        import safetensors.torch as st
        with st.safe_open(full, framework="pt") as fh:
            return dict(fh.metadata() or {})
    except Exception as exc:  # pragma: no cover - 元数据读不出不阻断主流程
        logging.warning("[easy-ui] 读 latent 元数据失败（%s）：%s", file, exc)
        return {}


def seam_skip_of(meta: dict) -> int:
    """从存档元数据取 seam_skip_frames（本段内容止点与存档切点的差，0 = 无簿记/老档）。"""
    try:
        return max(0, int(float((meta or {}).get("seam_skip_frames") or 0)))
    except (TypeError, ValueError):
        return 0


class EasyH3Continue:
    """上段衔接控制：一条布尔 + 两个文件名 → 两路 LATENT。

    | 输出 | 接哪里 |
    |---|---|
    | `pass1_latent` | 一采（低清 / pass 1）的 `EasyH3LatentCarry.pre_seg_latent` |
    | `pass2_latent` | 二采（高清 / pass 2）的 `EasyH3LatentCarry.pre_seg_latent` |
    | `enabled` | `EasyH3TrimHead`（裁头自动跟随开关） |
    | `prev_seam_skip` | `EasyH3TrimHead` / `EasyH3SegmentAudioPad`：上段存档的接缝重叠帧数 |

    `prev_seam_skip`：上段 `EasyH3LatentSave` 接了 `original_audio` 时，存档从「承接帧+音频
    窗口」结束时刻**向下**取 token 边界，落下的差值记在存档元数据 `seam_skip_frames`。
    下一段出片要精确跳过这些帧（上一段成片已经播过它们）；段长计算也要把它们算进
    总长（`承接帧 + seam_skip + 窗口帧`）。老存档没有这项元数据 → 0，行为退化为老版。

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

    RETURN_TYPES = ("LATENT", "LATENT", "BOOLEAN", "INT")
    RETURN_NAMES = ("pass1_latent", "pass2_latent", "enabled", "prev_seam_skip")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("是否续接上段：关=链首普通生成（不读盘）；开=按文件名读一采/二采（pass 1 / pass 2）尾部 latent，"
                   "只填一路也允许（单采工作流填一采即可）。同时透出上段存档的接缝重叠帧数（prev_seam_skip）。")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def run(self, enabled, pass1_file, pass2_file):  # noqa: A002
        if not enabled:
            reason = "是否续接 = 关（本段作为链首，不读上段 latent）"
            logging.info("[easy-ui] EasyH3Continue：%s", reason)
            return (empty_latent(reason), empty_latent(reason), False, 0)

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

        # 接缝重叠帧数：优先读二采档（最终出片承接的是它），单采读一采档；老档无簿记 → 0
        meta_file = name2 or name1
        seam = seam_skip_of(read_latent_metadata(meta_file))
        if seam > 0:
            logging.info(
                "[easy-ui] EasyH3Continue：上段存档接缝重叠 %d 帧（%s 的 seam_skip_frames），"
                "下一段出片起点将跳过这些帧", seam, meta_file,
            )
        else:
            logging.info("[easy-ui] EasyH3Continue：上段存档无接缝簿记（%s），prev_seam_skip=0", meta_file)

        logging.info(
            "[easy-ui] EasyH3Continue：续接读盘完成（pass1=%s, pass2=%s）",
            name1 or "空（不承接）",
            name2 or "空（不承接）",
        )
        # 第三个口把开关本身传下去，让裁头节点自动跟随，不必用户记住同时改两处
        return (pass1, pass2, True, seam)


# ============================================================
# 4. 裁头：去掉续接重叠段
# ============================================================


class EasyH3TrimHead:
    """出片裁剪：续接时裁掉开头的重叠帧（画面 + 音频），并按音频窗口裁掉尾部补帧。

    为什么需要裁头：本段开头的 N 帧是被上段 latent **物理锁定**的重叠区，成片里上段
    已经播过一遍，不裁就是重复。原 5 段图用 `GetImageRangeFromBatch(22, 1)` 固定裁
    22 帧 + `TrimAudioDuration(0.92, 60)` 固定裁 0.92 秒（= 22/24），**恒裁**——
    它只在「段 2~5 必然续接」的前提下成立。改成单段多次执行后，链首那一次不能裁，
    所以裁不裁必须跟着「是否续接」走，否则链首会被砍掉开头 0.92 秒。

    音频按 `frames / fps` 秒换算成采样点，而不是硬编码 0.92——改引导帧数时不用再手工同步。

    为什么要裁尾（可选 `original_audio`）：段长按 17k+5 帧网格对齐，采样长度总比音频
    窗口多出几个补帧。把 `original_audio`（本段驱动音频切片）接上后，本节点输出精确
    「音频窗口帧数」的画面——成片长度恒等于窗口，不再需要工作流里额外的裁剪节点。
    头部跳过量 = 承接帧 + 上段接缝重叠帧（`prev_seam_skip`，由 EasyH3Continue 透出）：
    上段存档向下取 token 边界时落下的那几帧，上段成片已经播过，这里一并跳过——
    接缝零重复、零缺失，任意段长都成立。

    不接 `original_audio` 时退化为老行为（只裁头）。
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
            "optional": {
                "original_audio": ("AUDIO", {"tooltip": "接本段驱动音频切片。接上后按窗口帧数裁尾："
                                                      "输出 = 音频窗口帧数画面，成片长度恒等于窗口"}),
                "prev_seam_skip": ("INT", {"default": 0, "min": 0, "max": 64,
                                           "tooltip": "上段存档的接缝重叠帧数（接 EasyH3Continue.prev_seam_skip）。"
                                                      "续接时在承接帧之外再多跳过这些帧，消除 token 边界取整"
                                                      "带来的重复帧"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "续接时裁掉开头重叠帧（画面+音频），接上 original_audio 后再按音频窗口裁尾——成片长度恒等于窗口。帧数自动跟随承接节点。"

    @staticmethod
    def _window_frames_of(original_audio) -> "int | None":
        """接了 original_audio → 窗口帧数（round(时长×24)）；没接/非法 → None（不裁尾）。"""
        if not isinstance(original_audio, dict) or original_audio.get("waveform") is None:
            return None
        sr = int(original_audio.get("sample_rate") or 0)
        wf = original_audio["waveform"]
        if sr <= 0 or int(wf.ndim) < 1:
            return None
        return max(1, round(int(wf.shape[-1]) / float(sr) * 24.0))

    def run(self, images, audio, enabled=False, fps=24, original_audio=None,
            prev_seam_skip=0, prompt=None):
        total = int(images.shape[0])
        win = self._window_frames_of(original_audio)

        # ── 头部跳过量：承接帧 + 上段接缝重叠帧（只在续接时生效，链首一律 0）──
        head_skip = 0
        if enabled:
            n = resolve_carry_frames(prompt, 0)
            if n <= 0:
                logging.warning(
                    "[easy-ui] EasyH3TrimHead：本图里找不到「承接上段 latent」，无法确定该裁多少帧 → 不裁头。"
                    "若本段确实续接了，请检查承接节点是否被 bypass。"
                )
            else:
                seam = max(0, int(prev_seam_skip or 0))
                head_skip = n + seam
                logging.info(
                    "[easy-ui] EasyH3TrimHead：裁头 %d 帧 = 承接 %d + 上段接缝重叠 %d",
                    head_skip, n, seam,
                )

        if win is None:
            # ── 老路径：只裁头 ──
            if head_skip <= 0:
                return (images, audio)
            if total <= head_skip:
                raise ValueError(
                    f"[easy-ui] EasyH3TrimHead：本段只有 {total} 帧，不足以裁掉 {head_skip} 帧重叠区。"
                    "请检查续接引导帧数是否大于段时长。"
                )
            kept = images[head_skip:]
            logging.info("[easy-ui] EasyH3TrimHead：画面 %d → %d 帧（裁掉开头 %d 帧）", total, int(kept.shape[0]), head_skip)
            return (kept, self._trim_audio_head(audio, head_skip, fps))

        # ── 新路径：头尾一体，输出 = 音频窗口帧数 ──
        end = head_skip + win
        if total < end:
            raise ValueError(
                f"[easy-ui] EasyH3TrimHead：本段解码出 {total} 帧，但裁头 {head_skip} + 音频窗口 "
                f"{win} = {end} 帧。段长没有按「承接 + 接缝重叠 + 窗口」对齐——"
                "请把 EasyH3SegmentAudioPad 的 duration 接回视频长度输入。"
            )
        kept = images[head_skip:end]
        logging.info(
            "[easy-ui] EasyH3TrimHead：画面 %d → %d 帧（跳过开头 %d 帧重叠区，按音频窗口 %d 帧裁尾）",
            total, int(kept.shape[0]), head_skip, win,
        )
        return (kept, self._trim_audio_span(audio, head_skip, end, fps))

    @staticmethod
    def _trim_audio_head(audio, frames: int, fps: int):
        """老行为：只裁掉开头 frames/fps 秒。"""
        if not isinstance(audio, dict) or "waveform" not in audio:
            return audio
        try:
            import torch  # type: ignore
        except Exception:  # pragma: no cover
            return audio
        waveform = audio["waveform"]
        sr = int(audio.get("sample_rate") or 0)
        if sr <= 0:
            return audio
        offset = int(round(frames / float(max(1, int(fps))) * sr))
        if offset <= 0 or offset >= int(waveform.shape[-1]):
            logging.warning(
                "[easy-ui] EasyH3TrimHead：音频偏移 %d 超出音频长度 %d，音频不裁", offset, int(waveform.shape[-1])
            )
            return audio
        trimmed = dict(audio)
        trimmed["waveform"] = waveform[..., offset:]
        logging.info(
            "[easy-ui] EasyH3TrimHead：音频裁掉 %d 采样点（%.3f 秒 @ %d Hz）",
            offset,
            offset / float(sr),
            sr,
        )
        return trimmed

    @staticmethod
    def _trim_audio_span(audio, start_frames: int, end_frames: int, fps: int):
        """头尾一体：音频与画面同一时刻窗口 [start/fps, end/fps) 秒。"""
        if not isinstance(audio, dict) or "waveform" not in audio:
            return audio
        waveform = audio["waveform"]
        sr = int(audio.get("sample_rate") or 0)
        if sr <= 0:
            return audio
        length = int(waveform.shape[-1])
        off = int(round(start_frames / float(max(1, int(fps))) * sr))
        end = int(round(end_frames / float(max(1, int(fps))) * sr))
        off = max(0, min(off, length))
        end = max(off, min(end, length))
        if end - off >= length:
            return audio
        trimmed = dict(audio)
        trimmed["waveform"] = waveform[..., off:end]
        logging.info(
            "[easy-ui] EasyH3TrimHead：音频裁到 [%.3fs, %.3fs)（%d 采样点 @ %d Hz，画面 %d→%d 帧）",
            off / float(sr), end / float(sr), end - off, sr, start_frames, end_frames,
        )
        return trimmed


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

# 默认值已移到文件顶部常量区（EasyH3LatentSave 的内嵌漂移校正默认参数在类定义时就要取值）。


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


# ============================================================
# 动态掩码（对齐官方 ComfyUI-H3-Latent-Guide-SGUN/dynamic_mask.py）
# ============================================================
#
# 静态 noise_mask 是「整段采样过程一个形状不变」的：taper_steps=0 时前缀全程权重 0
# （100% 锁死），taper>0 时远端放开、末端锁死，但形状不随去噪步变化。
#
# 官方 H3DigitalHuman 的做法是每步重写前缀权重（`H3DynamicMask.update`）：
#   release = 下一个 sigma / 当前 sigma
#   weights = linspace(release, 0.0, prefix_steps)
# 注释原话：「Repaint the disposable prefix more freely away from the locked seam」——
# 把承接前缀当成**可丢弃的过渡区**：远离接缝的 token 拿 ~release（接近 1，几乎自由
# 重绘），越靠近接缝权重越低、贴边那枚严格 0（接缝像素级锁死）。模型因此能把上段状态
# 平滑改写到本段上下文，而不是被一堵冻结的墙顶着整幅重绘（2026-12-18 实测：静态硬锁下
# 22 帧承接后整帧差 11.19，段内基线仅 2.28~3.86）。
#
# 需要 MODEL（装 denoise_mask_function + APPLY_MODEL wrapper）与 SIGMAS（算 release）。
# 两者由 `EasyH3LatentCarry` 的可选输入传入，不接时完全退回静态掩码（老行为）。


class H3DynamicMaskState:
    """动态掩码状态：采样器每步回调 `update`，模型前向时经 wrapper 注入 token 网格掩码。"""

    def __init__(self, core, shapes, prefix_steps: int, sigmas):
        self.core = core
        self.shapes = shapes
        self.prefix_steps = max(0, int(prefix_steps))
        self.sigmas = tuple(float(v) for v in sigmas)
        self.current_mask = None
        self.release = None

    def update(self, sigma, denoise_mask, extra_options=None):
        """`denoise_mask_function` 回调：按当前 sigma 重写视频前缀权重。"""
        import torch  # type: ignore
        import comfy.utils as cu  # type: ignore

        current = float(sigma.reshape(-1)[0])
        following = next((v for v in self.sigmas if v < current - max(1e-7, abs(current) * 1e-6)), 0.0)
        release = min(1.0, max(0.0, following / current)) if current > 0 else 0.0
        output = denoise_mask.clone()
        video, _ = cu.unpack_latents(output, self.shapes)
        # 前缀权重：远端 release → 贴接缝 0.0（与官方同式）
        weights = torch.linspace(release, 0.0, self.prefix_steps, device=video.device, dtype=video.dtype)
        video[:, :, :self.prefix_steps] = weights.view(1, 1, -1, 1, 1)
        self.current_mask = output
        self.release = release
        return output

    def apply_model(self, executor, *args, **kwargs):
        """APPLY_MODEL wrapper：把当前掩码折算成 H3 的 token 网格 denoise_mask。"""
        if self.current_mask is not None:
            kwargs.update(self.core._denoise_mask_values(self.current_mask, self.shapes))
        return executor(*args, **kwargs)


def install_h3_dynamic_mask(model, sigmas, shapes, prefix_steps: int):
    """给 MODEL 装动态掩码，返回 `(patched_model, state)`；能力不足/冲突时抛 ValueError。"""
    import torch  # type: ignore
    from comfy.patcher_extension import WrappersMP  # type: ignore

    core = getattr(model, "model", None)
    if (model is None or not callable(getattr(model, "clone", None))
            or not callable(getattr(model, "set_model_denoise_mask_function", None))
            or not callable(getattr(model, "add_wrapper_with_key", None))
            or not callable(getattr(core, "_denoise_mask_values", None))):
        raise ValueError(
            "[easy-ui] 动态掩码需要带原生 H3 音视频掩码支持的 ComfyUI 与 MODEL；"
            "请更新 ComfyUI，或断开 EasyH3LatentCarry 的 model/sigmas 输入退回静态掩码。"
        )
    if model.model_options.get("denoise_mask_function") is not None:
        raise ValueError(
            "[easy-ui] MODEL 已安装其他动态掩码（如 Differential Diffusion）；"
            "请移除它，或断开 EasyH3LatentCarry 的 model/sigmas 输入。"
        )
    sig_list = [float(v) for v in torch.as_tensor(sigmas).detach().reshape(-1).cpu().tolist()]
    patched = model.clone()
    state = H3DynamicMaskState(patched.model, shapes, prefix_steps, sig_list)
    patched.set_model_denoise_mask_function(state.update)
    patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "easy_h3_dynamic_mask", state.apply_model)
    return patched, state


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
      （仅在**未接 `pad_audio`** 的老路径生效；接了 `pad_audio` 后音频整体锁死，本参数闲置。）

    **补齐音频直通（`pad_audio` + `audio_vae`，2026-12-17）**：`pad_audio` 接
    `EasyH3SegmentAudioPad.pad_audio`（已按本段音频槽长补齐头尾静音的驱动音频）。本节点
    用 `audio_vae` 编码后整体换掉 latent 的音频流 → **音频掩码全 0（整段锁死）**。
    等价于旧工作流的 `音频补齐 → AudioVAEEncode → ConcatAVLatent → Carry 承接 →
    Separate → SolidMask(0)+SetLatentNoiseMask → ConcatAVLatent` 整条链，那 7 个节点
    都可以删。头部仍会按 `carry_audio` 覆写上段音频尾部（保持接缝内容连续）。

    链首片段：`pre_seg_latent` 是 `EasyH3Continue` 关闭时给出的空标记 → 不做物理承接；
    未接 `pad_audio` 时原样透传（老行为），接了 `pad_audio` 时仍会装配音频并锁死。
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
                                                     "0 = 整段硬锁，模型会在解锁处重新起句，成片开头多一个短音节。"
                                                     "仅在未接 pad_audio 的老路径生效"}),
                "pad_audio": ("AUDIO", {"tooltip": "补齐后的驱动音频（接 EasyH3SegmentAudioPad.audio：头部承接区静音"
                                                  "+切片原样，不尾补）。接上后本节点编码并整体替换 latent 的音频流，"
                                                  "音频掩码全 0 锁死"}),
                "audio_vae": ("VAE", {"tooltip": "音频 VAE（接 Get_vae_audio 同一路）。接 pad_audio 时必接"}),
                "model": ("MODEL", {"tooltip": "可选：接主模型（与 sigmas 成对）。接上后启用动态掩码：每个去噪步按 "
                                                "release=下一个sigma/当前sigma 重写前缀权重（远端可重绘、贴接缝锁死），"
                                                "对齐官方 H3DynamicMask。不接 = 静态掩码（老行为）"}),
                "sigmas": ("SIGMAS", {"tooltip": "可选：接 BasicScheduler 的 sigmas（与 model 成对），用于算 release"}),
            },
        }

    RETURN_TYPES = ("LATENT", "MODEL")
    RETURN_NAMES = ("latent", "model")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "把上段尾部 latent 覆写到本段开头并加 mask（续接）。接上 pad_audio（补齐后的驱动音频）后编码并整体替换音频流（音频掩码全 0 锁死），可替代音频编码/AV 合并/锁音频一整条链。"

    @staticmethod
    def _has_audio(audio) -> bool:
        return isinstance(audio, dict) and audio.get("waveform") is not None

    def _encode_reference_audio(self, torch, ref_audio, audio_vae, ref_latent_audio):
        """补齐后的驱动音频 → 重采样 → 编码 → tick 对齐到音频槽。返回 audio_latent。

        目标 tick 数取 `ref_latent_audio`（本段初始 latent 已装配好的音频槽长）——
        它由上游节点按段长算好，天然与视频槽一致。
        """
        try:
            import comfy.audio as comfy_audio  # type: ignore
        except Exception:
            comfy_audio = None

        wf = ref_audio["waveform"]
        sr = int(ref_audio.get("sample_rate") or 0)
        if sr <= 0 or int(wf.ndim) < 2:
            raise ValueError(f"[easy-ui] 补齐音频的采样率/波形非法：sample_rate={ref_audio.get('sample_rate')}")
        vae_sr = int(getattr(audio_vae, "audio_sample_rate", 0) or 0)
        if vae_sr > 0 and vae_sr != sr:
            if comfy_audio is None:
                raise RuntimeError("[easy-ui] 补齐音频采样率与音频 VAE 不一致，且无法导入 comfy.audio 做重采样")
            wf = comfy_audio.resample(wf, sr, vae_sr)
            sr = vae_sr

        target_ticks = int(ref_latent_audio.shape[-1])
        lat = audio_vae.encode(wf.movedim(1, -1))
        if not torch.is_tensor(lat):
            lat = lat.get("samples") if isinstance(lat, dict) else None
        if not torch.is_tensor(lat):
            raise ValueError("[easy-ui] audio_vae.encode 未返回张量，请确认接的是音频 VAE（Get_vae_audio）")
        if int(lat.shape[-1]) != target_ticks:
            if int(lat.shape[-1]) > target_ticks:
                lat = lat[..., :target_ticks]
            else:
                pad = torch.zeros(*lat.shape[:-1], target_ticks - int(lat.shape[-1]),
                                  dtype=lat.dtype, device=lat.device)
                lat = torch.cat([lat, pad], dim=-1)
            logging.warning(
                "[easy-ui] 编码出的音频 tick 数与本段音频槽不一致（%.3fs vs %.3fs），已裁/补到 %d tick",
                int(wf.shape[-1]) / float(sr), target_ticks / 40.0, target_ticks,
            )
        logging.info(
            "[easy-ui] 补齐音频编码完成：输入 %.3fs → %d tick（音频槽 %d tick）",
            int(wf.shape[-1]) / float(sr), int(lat.shape[-1]), target_ticks,
        )
        return lat

    def run(self, latent, pre_seg_latent, frames, carry_audio=True,
            mask_shape="compact", taper_steps=DEFAULT_TAPER_STEPS,
            audio_feather=DEFAULT_AUDIO_FEATHER, pad_audio=None, audio_vae=None,
            model=None, sigmas=None):
        carrying = not is_empty_latent(pre_seg_latent)
        if pad_audio is not None and not self._has_audio(pad_audio):
            logging.warning("[easy-ui] EasyH3LatentCarry：pad_audio 输入为空标记，忽略（本段不装配驱动音频）")
        ref_audio = pad_audio if self._has_audio(pad_audio) else None
        if ref_audio is not None and audio_vae is None:
            raise ValueError(
                "[easy-ui] 接了补齐音频（pad_audio）但没有接音频 VAE（audio_vae）——"
                "两者必须成对接线（都接 Get_vae_audio 那一路 VAE 与 SegmentAudioPad.pad_audio）"
            )

        # 链首且未接补齐音频：没有上游 latent → 不覆写、不加 mask（老行为）
        if not carrying and ref_audio is None:
            reason = pre_seg_latent.get("_easy_reason", "无上游 latent")
            logging.info("[easy-ui] EasyH3LatentCarry：%s —— 本段不做物理承接", reason)
            return (latent, model)

        try:
            import torch  # type: ignore
            from comfy.nested_tensor import NestedTensor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"[easy-ui] 本节点需要 ComfyUI 运行环境：{exc}") from exc

        target_video, target_audio = split_av(latent, "EasyH3LatentCarry.latent")
        if carrying:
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
        if carrying:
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

        # ── 视频：续接时尾部 tokens 枚覆写本段开头；链首原样 ──
        video = target_video.clone()
        if carrying:
            video[:, :, :tokens] = src_video[:1, :, -tokens:].to(
                dtype=video.dtype, device=video.device
            )
            video_weights = prefix_mask_weights(tokens, taper_steps)
        else:
            video_weights = []
        taper_n = min(max(0, int(taper_steps)), tokens)
        video_mask = build_prefix_mask(torch, video, video_weights, 2, mask_shape)

        samples = [video, target_audio.clone()]
        masks = [video_mask]

        if ref_audio is not None:
            # ── 补齐音频直通：编码 → 整体替换音频流，掩码全 0 ──
            audio_lat = self._encode_reference_audio(torch, ref_audio, audio_vae, target_audio)
            head_ticks = 0
            carry_seam = 0
            if carrying and carry_audio:
                # 承接长度必须与本段的**头静音长度完全相等**：
                #   头静音由 EasyH3SegmentAudioPad 造，长度 = round((承接帧 + 接缝重叠帧)×5/3) tick；
                #   承接覆写少了 → 接缝处残留一段静音（接缝重叠 1 帧就是 25 ms、
                #   2 帧就是 50 ms），模型把这段静音读成「停顿」，画面在接缝处僵住一下；
                #   承接覆写多了 → 会把切片开头覆盖成上段音频（吞字 + 音画错位）。
                # 接缝重叠帧数从**上段存档元数据**读（EasyH3Continue 读的是同一个值），
                # 不需要图里再拉一根线。
                try:
                    carry_seam = max(0, int(pre_seg_latent.get("_easy_seam_skip") or 0))
                except Exception:
                    carry_seam = 0
                head_ticks = tick_at_frame(carry_frames + carry_seam)
            audio_lat = audio_lat.to(dtype=samples[1].dtype, device=samples[1].device)
            if carrying and carry_audio and head_ticks > 0:
                need_ticks = head_ticks
                head_ticks = min(head_ticks, int(src_audio.shape[-1]), int(audio_lat.shape[-1]))
                if head_ticks < 1:
                    raise ValueError("[easy-ui] 上游 latent 的音频轨长度不足 1 个 token，无法承接音频")
                if head_ticks < need_ticks:
                    logging.warning(
                        "[easy-ui] EasyH3LatentCarry：上段存档音频只有 %d tick，不足承接所需的 %d tick"
                        "（承接 %d 帧 + 接缝重叠 %d 帧）——接缝处会残留 %d tick（%d ms）静音。"
                        "请用新版重新生成上段（存档已加 4 帧音频余量）。",
                        int(src_audio.shape[-1]), need_ticks, carry_frames, carry_seam,
                        need_ticks - head_ticks, (need_ticks - head_ticks) * 25,
                    )
                audio_lat[..., :head_ticks] = src_audio[:1, ..., -head_ticks:].to(
                    dtype=audio_lat.dtype, device=audio_lat.device
                )
            samples[1] = audio_lat
            # 音频掩码全 0：整段锁死（等价旧链 SolidMask(0)+SetLatentNoiseMask）
            if mask_shape == "full":
                audio_mask = torch.zeros_like(samples[1][:, :1])
            else:
                shape = [1] * int(samples[1].ndim)
                shape[0] = int(samples[1].shape[0])
                shape[-1] = int(samples[1].shape[-1])
                audio_mask = torch.zeros(tuple(shape), dtype=samples[1].dtype, device=samples[1].device)
            masks.append(audio_mask)
            logging.info(
                "[easy-ui] EasyH3LatentCarry：补齐音频已装配并整段锁死（音频 %d tick，头部承接 %s"
                "＝承接 %d 帧 + 接缝重叠 %d 帧，与头静音长度一致）",
                int(samples[1].shape[-1]),
                f"{head_ticks} tick" if carrying and carry_audio else "不接",
                carry_frames,
                carry_seam,
            )
        else:
            # ── 老路径：音频覆写开头（时间轴按 40 tick/s 换算）──
            audio_tokens = 0
            if carrying and carry_audio:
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
        span = tail_frame_span(tokens, int(src_video.shape[2])) if carrying else carry_frames
        if carrying and span != carry_frames:
            logging.warning(
                "[easy-ui] EasyH3LatentCarry 相位提醒：上游 latent 尾部 %d 枚覆盖 %d 帧，"
                "而配置的承接帧数是 %d（上游 token 数 %d 不是 5n+2，通常意味着上游段长"
                "不是 17k+5 帧）。承接仍会继续，但锁定的长度与预期不同。",
                tokens, span, carry_frames, int(src_video.shape[2]),
            )

        # ── 动态掩码（可选）：接了 model + sigmas 才启用 ──
        model_out = model
        dynamic_note = "关（静态掩码）"
        if model is not None or sigmas is not None:
            if model is None or sigmas is None:
                logging.warning(
                    "[easy-ui] EasyH3LatentCarry：model / sigmas 必须成对接线（当前 %s），动态掩码不启用",
                    f"model={'有' if model is not None else '无'} sigmas={'有' if sigmas is not None else '无'}",
                )
            elif carrying and tokens > 0:
                shapes = [tuple(int(x) for x in video.shape), tuple(int(x) for x in samples[1].shape)]
                model_out, _dm = install_h3_dynamic_mask(model, sigmas, shapes, tokens)
                dynamic_note = f"开（前缀 {tokens} token：linspace(release→0)，release=下一个sigma/当前sigma）"
            else:
                dynamic_note = "关（链首无承接前缀，无需动态掩码）"

        logging.info(
            "[easy-ui] EasyH3LatentCarry 物理承接 ｜ 承接帧数=%d → token=%d（实际覆盖 %d 帧）"
            " ｜ 音频=%s ｜ mask_shape=%s ｜ taper=%s ｜ 前缀权重=%s ｜ 动态掩码=%s ｜ 本段共 %d 帧",
            carry_frames if carrying else 0,
            tokens,
            span,
            ("补齐音频直通（整段锁死）" if ref_audio is not None
             else (f"上段尾部 {audio_tokens} token" if carrying and carry_audio else "不接")),
            mask_shape,
            ("补齐音频路径不适用" if ref_audio is not None else
             ("硬锁（整段只读）" if taper_n == 0 else f"末端 {taper_n} 枚锁死、远端 {tokens - taper_n} 枚放开")),
            [round(w, 4) for w in video_weights],
            dynamic_note,
            frame_count_of_tokens(int(video.shape[2])),
        )
        return ({"samples": NestedTensor(samples), "noise_mask": NestedTensor(masks)}, model_out)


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
