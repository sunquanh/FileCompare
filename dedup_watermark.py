# -*- coding: utf-8 -*-
"""照片去水印：把用户框出的区域用四周内容补上（本地、不联网、不覆盖原图）。

浅色半透明水印另有一条“反解”路：框内按局部背景估透明度反解，底纹不动；
白底文档也可整张自动找，照片则只在找到的水印区里动手。
已知难例：蓝水印压蓝天、绿水印压绿草地（色调与背景太近，色度信号弱）；
整块平铺水印（占比超 70% 拒认，本路不覆盖）；任意偏离标准参考色太远
的色调（投票靠方向投影仍能认，但 α 估计会偏）。

设计取舍：
  * 不引入新依赖 —— 只用 numpy + Pillow，和项目其余部分保持一致；
  * 恢复方式用「按最近的边反射回填」：每个待补像素取它最近那条框边的
    镜像内容，四个方向在接缝处都是连续的，所以角落 logo、底部条、相机
    时间戳这类边缘水印补完基本看不到方形痕迹，纹理（草地、墙砖）也接得上；
  * 反射采不到的地方（框贴住图片边、对面也没空间）退回由外向内扩散，
    只会给出平滑过渡，细节会糊——这是无模型方案的硬上限，界面上要提示。

流程分层（检测 → 重建 → 状态）：检测器（detect_light_in_box）只吐
LightDetection（框 + 色系 + 掩膜 + 分数 + 来源 + 拒认原因），重建决策
（reconstruct_light）是唯一决定“反解还是补图”的地方，框选和一键抠
两条入口都走它；每张图最后给一个 LightStatus（干净 / 残留 / 未找到 /
拒绝），处理完不认怂——解不干净、处理不了的都如实报，不悄悄说成功。

只处理使用者自己有版权的照片。
"""
from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps

try:  # 和项目其余部分一样：HEIC 装了才支持
    from dedup_models import enable_heif

    enable_heif()
except Exception:  # pragma: no cover
    pass

# 位置预设：归一化坐标 (x0, y0, x1, y1)，都按画面宽高取比例
PRESETS = {
    "右下角": (0.70, 0.86, 0.985, 0.985),
    "左下角": (0.015, 0.86, 0.30, 0.985),
    "右上角": (0.70, 0.015, 0.985, 0.14),
    "左上角": (0.015, 0.015, 0.30, 0.14),
    "底部整条": (0.0, 0.90, 1.0, 1.0),
    "顶部整条": (0.0, 0.0, 1.0, 0.10),
}

# 只能按框补、用不了像素掩膜的档位（白字按笔画补时要把它们分开）
GEOMETRIC_METHODS = ("mirror", "smooth", "strip", "strip_v", "patchmatch")

METHOD_LABELS = {
    "auto": "自动（横条走竖列复制、竖条走横行复制、方形走反射）",
    "lama": "LaMa 模型修复（最自然，慢）",
    "mirror": "四方向中位数反射",
    "strip": "竖列复制（横向水印条最好）",
    "strip_v": "横行复制（左右侧边栏式竖条最好）",
    "patchmatch": "纹理合成（重复纹理比反射自然，纯 numpy）",
    "smooth": "平滑填充（纯色/渐变背景更干净）",
}


def normalize_box(box) -> tuple:
    """把 (x0, y0, x1, y1) 比例框整理成 x0<x1、y0<y1 且夹在 0~1 内。"""
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)

    def clip(value):
        return min(max(value, 0.0), 1.0)

    return clip(x0), clip(y0), clip(x1), clip(y1)


def box_pixels(box, width, height) -> tuple:
    """比例框 → 像素框 (y0, y1, x0, x1)，至少 1×1。"""
    x0, y0, x1, y1 = normalize_box(box)
    px0 = min(max(int(round(x0 * width)), 0), width - 1)
    py0 = min(max(int(round(y0 * height)), 0), height - 1)
    px1 = min(max(int(round(x1 * width)), px0 + 1), width)
    py1 = min(max(int(round(y1 * height)), py0 + 1), height)
    return py0, py1, px0, px1


def _resize_bilinear(a: np.ndarray, height: int, width: int) -> np.ndarray:
    """双线性缩放到任意尺寸（纯 numpy，对齐角点；同尺寸时是恒等变换）。

    金字塔上下采样都走这里：不用 PIL 是为了保持 float32 精度，也避免
    每次推理都倒一遍 uint8 丢小数。
    """
    src_h, src_w = a.shape[:2]
    if (src_h, src_w) == (height, width):
        return a
    ys = np.linspace(0.0, src_h - 1, height)
    xs = np.linspace(0.0, src_w - 1, width)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None]
    wx = (xs - x0).astype(np.float32)[None, :]
    top = a[y0][:, x0] * (1.0 - wx[..., None]) + a[y0][:, x1] * wx[..., None]
    bot = a[y1][:, x0] * (1.0 - wx[..., None]) + a[y1][:, x1] * wx[..., None]
    return top * (1.0 - wy[..., None]) + bot * wy[..., None]


def _relax_laplace(arr: np.ndarray, fixed: np.ndarray,
                   known: np.ndarray, rounds: int) -> np.ndarray:
    """矩形区域上解 Laplace：unknown 取四邻均值，known 处锁死为 fixed。

    用 edge padding 取邻居，绝不像 np.roll 那样把对边的像素卷绕进来；
    裁剪区最外一圈本来就是 known，边界怎么处理都不影响框内结果。

    这里刻意保持 ω=1 的纯 Jacobi：加权 Jacobi(ω>1) 会把棋盘格高频模态
    （特征值接近 -1）放大到发散，实测会填出 NaN。加速完全交给金字塔层数。
    """
    height, width = known.shape
    padded = np.empty((height + 2, width + 2, arr.shape[2]), dtype=np.float32)
    inner = padded[1:-1, 1:-1]
    cur = arr
    for _ in range(rounds):
        # 自己拼 edge padding 比每轮 np.pad(mode="edge") 少一层 Python 开销
        inner[:] = cur
        padded[0, 1:-1] = cur[0]
        padded[-1, 1:-1] = cur[-1]
        padded[1:-1, 0] = cur[:, 0]
        padded[1:-1, -1] = cur[:, -1]
        padded[0, 0] = cur[0, 0]
        padded[0, -1] = cur[0, -1]
        padded[-1, 0] = cur[-1, 0]
        padded[-1, -1] = cur[-1, -1]
        avg = (padded[:-2, 1:-1] + padded[2:, 1:-1]
               + padded[1:-1, :-2] + padded[1:-1, 2:]) * 0.25
        avg[known] = fixed[known]
        cur = avg
    return cur


def _diffuse_pyramid(arr: np.ndarray, known: np.ndarray,
                     rounds: int = 4096) -> None:
    """coarse-to-fine 多重网格：先在 1/8 分辨率解，上采样作初值，再逐级细化。

    纯 Jacobi 要把边界信息传进框中心，轮数得跟框的边长同量级（几千轮）；
    在 1/8 图上同样的信息只要一两百轮就能铺满，再把这个「已经大致对」的
    解放大回去做几十轮局部松弛即可。总计算量从「全图 × 4096」降到
    「小区域 × 几百」，视觉上都是同一个 Dirichlet 问题的平滑解。
    """
    height, width = known.shape
    if not known.any():
        return                      # 无边界条件时保持原值（和旧实现一致）
    kf_full = known.astype(np.float32)[..., None]
    weighted_full = arr.astype(np.float32) * kf_full

    sizes = [(height, width)]
    # 最多减半三次（1/8）；太小的区域再降采样就没意义了
    while len(sizes) < 4 and min(sizes[-1]) >= 32:
        sizes.append((max(1, sizes[-1][0] // 2),
                      max(1, sizes[-1][1] // 2)))

    coarse = None
    for level, (h, w) in enumerate(reversed(sizes)):
        if (h, w) == (height, width):
            kc = known              # 最细层用精确掩码，保证框外一个像素不动
            fixed = arr.astype(np.float32)
        else:
            kf = _resize_bilinear(kf_full, h, w)[..., 0]
            kv = _resize_bilinear(weighted_full, h, w)
            kc = kf > 1e-4
            fixed = kv / np.maximum(kf[..., None], 1e-4)
        if coarse is None:
            seed = (fixed[kc].mean(axis=0) if kc.any()
                    else arr.mean(axis=(0, 1)))
            guess = np.where(kc[..., None], fixed,
                             np.broadcast_to(seed, (h, w, arr.shape[2])))
        else:
            guess = np.where(kc[..., None], fixed,
                             _resize_bilinear(coarse, h, w))
        # 粗层多松弛几轮，细层只做局部修正；rounds 仍作为调用方的上限
        budget = min(rounds, (160, 64, 24, 12)[min(level, 3)])
        coarse = _relax_laplace(guess, fixed, kc, budget)
    arr[~known] = coarse[~known]


def _diffuse(arr: np.ndarray, known: np.ndarray, rounds: int = 4096) -> None:
    """把 known 之外的值由外向内扩散填上（就地修改）。

    两处性能关键：只在「待补区域包围盒 + 少量边距」的裁剪块里求解，
    不再对整张 4000×3000 的图反复 np.roll；块内改用金字塔由粗到细。
    签名与旧版一致，调用方（_smooth_fill / inpaint 兜底）无需改动。
    """
    # 两次布尔归约就能框出待补区域，比全图 np.nonzero 便宜一个数量级
    rows = np.flatnonzero(~known.all(axis=1))
    if not rows.size:
        return
    cols = np.flatnonzero(~known.all(axis=0))
    height, width = known.shape
    margin = 16                    # 外圈留一圈已知像素当 Dirichlet 边界
    gy0 = max(0, int(rows[0]) - margin)
    gy1 = min(height, int(rows[-1]) + 1 + margin)
    gx0 = max(0, int(cols[0]) - margin)
    gx1 = min(width, int(cols[-1]) + 1 + margin)
    sub_arr = np.ascontiguousarray(arr[gy0:gy1, gx0:gx1], dtype=np.float32)
    sub_known = known[gy0:gy1, gx0:gx1]
    if not sub_known.any():
        return
    _diffuse_pyramid(sub_arr, sub_known, rounds)
    local_unknown = ~sub_known
    region = arr[gy0:gy1, gx0:gx1]
    region[local_unknown] = sub_arr[local_unknown]


def _smooth_fill(arr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> None:
    """整个框交给扩散：纯色/渐变背景干净，纹理会被抹平。"""
    known = np.ones(arr.shape[:2], dtype=bool)
    known[y0:y1, x0:x1] = False
    _diffuse(arr, known)


def _smooth_edge(values: np.ndarray, window: int) -> np.ndarray:
    """沿边方向做盒式平滑，只留下低频亮度/颜色渐变。

    边界差里混着纹理的高频起伏（草叶、字边），直接铺进整块会把反射
    出来的纹理抹成色带；平滑后相当于只校正「框外整体比框内亮一点」
    这类渐变台阶。edge padding 保证首尾不会被补零拉低。
    """
    length = values.shape[0]
    if length <= 2 or window <= 1:
        return values
    w = min(window, length)
    w = w if w % 2 else w - 1
    if w <= 1:
        return values
    pad = (w - 1) // 2
    ext = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.full(w, 1.0 / w, dtype=np.float32)
    cols = [np.convolve(ext[:, c], kernel, mode="valid")
            for c in range(values.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def _reflect_seam_correction(arr: np.ndarray, block: np.ndarray,
                             good: np.ndarray, y0: int, y1: int,
                             x0: int, x1: int) -> None:
    """四边接缝校正：把「外侧实际值 − 填充值」按到各边的距离插回框内。

    _strip_fill 只做了上下两道的线性校正；这里推广到四条边，用 Coons
    双线性片（等价于给矩形边界做一次廉价的 Poisson/调和插值）：边界上
    精确等于该边的差值，向框内平滑过渡。天空、逆光这种整体渐变背景上，
    四边反射回来的内容不再在框边出现一圈台阶。
    只作用于确实由反射填好的像素；没填到的留给后面的扩散，避免把水印
    残值也一起抬亮。
    """
    height, width = arr.shape[:2]
    rows, cols = block.shape[:2]
    channels = block.shape[2]
    zeros_x = np.zeros((cols, channels), dtype=np.float32)
    zeros_y = np.zeros((rows, channels), dtype=np.float32)

    # 外侧紧邻一圈的实际像素 − 框内对应边界行的填充值
    top = (arr[y0 - 1, x0:x1].astype(np.float32) - block[0]
           if y0 > 0 else zeros_x.copy())
    bottom = (arr[y1, x0:x1].astype(np.float32) - block[-1]
              if y1 < height else zeros_x.copy())
    left = (arr[y0:y1, x0 - 1].astype(np.float32) - block[:, 0]
            if x0 > 0 else zeros_y.copy())
    right = (arr[y0:y1, x1].astype(np.float32) - block[:, -1]
             if x1 < width else zeros_y.copy())
    if not any(v.any() for v in (top, bottom, left, right)):
        return

    wx = max(3, min(61, cols // 4))
    wy = max(3, min(61, rows // 4))
    top, bottom = _smooth_edge(top, wx), _smooth_edge(bottom, wx)
    left, right = _smooth_edge(left, wy), _smooth_edge(right, wy)
    # 边界本来就贴合（理想线性渐变上反射能精确复原）时不要再动：量到的
    # 0.1 级差只是离散采样噪声，插回去反而会把完美渐变推出一点误差。
    if float(np.mean([np.abs(v).mean() for v in
                      (top, bottom, left, right)])) < 1.0:
        return

    ty = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
    tx = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    # 四个角点的共识值：相邻两条边各报一个数，取平均保证 Coons 片不自相矛盾
    c_tl = (top[0] + left[0]) * 0.5
    c_tr = (top[-1] + right[0]) * 0.5
    c_bl = (bottom[0] + left[-1]) * 0.5
    c_br = (bottom[-1] + right[-1]) * 0.5

    corr = ((1.0 - ty)[..., None] * top[None, :, :]
            + ty[..., None] * bottom[None, :, :]
            + (1.0 - tx)[..., None] * left[:, None, :]
            + tx[..., None] * right[:, None, :])
    corr -= (((1.0 - ty) * (1.0 - tx))[..., None] * c_tl
             + ((1.0 - ty) * tx)[..., None] * c_tr
             + (ty * (1.0 - tx))[..., None] * c_bl
             + (ty * tx)[..., None] * c_br)
    corr = np.clip(corr, -48.0, 48.0)     # 极端边缘（框边压着强反差）不许带跑整块
    corr[~good] = 0.0
    block += corr


def _reflect_fill(arr: np.ndarray, y0: int, y1: int,
                  x0: int, x1: int, correct: bool = True) -> np.ndarray:
    """四条边各反射一份候选，逐像素取中位数，返回已填好的像素掩码。

    为什么不是「取最近那条边」：那等于把框分成四块斜向区域，每块复制一条
    不同的邻边，交界处会出现明显的菱形拼缝（实测在脸部/裙子上很跳）。中位数
    保留各方向共同的色调（局部颜色大致连续），同时抑制单一方向的重复纹理，
    过渡比 Voronoi 分区自然；单方向缺失时（框贴边）也能自动用剩下的三个。
    """
    height, width = arr.shape[:2]
    ys = np.arange(y0, y1)[:, None].astype(np.int64)
    xs = np.arange(x0, x1)[None, :].astype(np.int64)
    rows = y1 - y0
    cols = x1 - x0
    ys = np.broadcast_to(ys, (rows, cols))
    xs = np.broadcast_to(xs, (rows, cols))
    # (源 y, 源 x, 距离)
    candidates = [
        (y0 - (ys - y0) - 1, xs, ys - y0 + 1),      # 上
        (y1 + (y1 - 1 - ys), xs, y1 - ys),          # 下
        (ys, x0 - (xs - x0) - 1, xs - x0 + 1),      # 左
        (ys, x1 + (x1 - 1 - xs), x1 - xs),          # 右
    ]
    stack = []
    for cand_y, cand_x, _dist in candidates:
        inside = ((cand_y >= 0) & (cand_y < height)
                  & (cand_x >= 0) & (cand_x < width))
        in_box = ((cand_y >= y0) & (cand_y < y1)
                  & (cand_x >= x0) & (cand_x < x1))
        ok_px = inside & ~in_box
        vals = arr[np.clip(cand_y, 0, height - 1),
                   np.clip(cand_x, 0, width - 1)].astype(np.float32)
        vals[~ok_px] = np.nan
        stack.append(vals)
    with warnings.catch_warnings():
        # 框贴死四条边时全是 NaN，这里只是避开告警，后面用 good 掩码决定填不填
        warnings.simplefilter("ignore", RuntimeWarning)
        filled = np.nanmedian(np.stack(stack), axis=0)
    good = ~np.isnan(filled[..., 0])
    block = arr[y0:y1, x0:x1].astype(np.float32)
    block[good] = filled[good]
    if correct:
        # arr 此刻还是原图，四条边外侧的实际值可以直接拿来当边界条件
        _reflect_seam_correction(arr, block, good, y0, y1, x0, x1)
    arr[y0:y1, x0:x1] = np.clip(block, 0, 255)
    return good


def _strip_fill(arr: np.ndarray, y0: int, y1: int,
                x0: int, x1: int) -> np.ndarray:
    """条形水印：整条从上方（或下方）镜像搬下来，并把上下接缝的亮度对齐。

    横向水印字通常只有几十像素高、却横跨半个画面。这时按列整条复制竖向
    邻域，衣服边缘、发丝、手臂轮廓这些「竖结构」会自然接上；四方向取中位数
    反而会把横向的内容差别平均成一条一条的色块（实测在裙子上就是几块补丁）。
    复制完用上下两侧的差值做线性校正，否则接缝处会看到一条亮度差。
    返回已填好的像素掩码（贴边到无竖直空间可用时退回中位数反射）。
    """
    height = arr.shape[0]
    rows = y1 - y0
    if rows <= 0:
        return np.zeros((rows, x1 - x0), dtype=bool)
    if y0 >= rows:
        src = arr[y0 - rows:y0, x0:x1][::-1].astype(np.float32)
        top_gap = arr[y0 - 1, x0:x1].astype(np.float32) - src[0]
        bot_gap = (arr[y1, x0:x1].astype(np.float32) - src[-1]
                   if y1 < height else np.zeros_like(top_gap))
    elif height - y1 >= rows:
        src = arr[y1:y1 + rows, x0:x1][::-1].astype(np.float32)
        bot_gap = (arr[y1, x0:x1].astype(np.float32) - src[-1]
                   if y1 < height else np.zeros_like(src[0]))
        top_gap = (arr[y0 - 1, x0:x1].astype(np.float32) - src[0]
                   if y0 > 0 else np.zeros_like(src[0]))
        top_gap = -top_gap
    else:
        return _reflect_fill(arr, y0, y1, x0, x1)
    ramp = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None, None]
    corr = (top_gap * 0.5) * (1.0 - ramp) + (bot_gap * 0.5) * ramp
    arr[y0:y1, x0:x1] = np.clip(src + corr, 0, 255)
    return np.ones((rows, x1 - x0), dtype=bool)


def _strip_fill_v(arr: np.ndarray, y0: int, y1: int,
                  x0: int, x1: int) -> np.ndarray:
    """竖长条水印（左右侧边栏式）：_strip_fill 转置一下就是横行复制版本。

    transpose 返回的是视图而不是副本，写进去就是写回原图；横纵参数互换后，
    「上方/下方」自然变成「左侧/右侧」，接缝的线性校正也跟着沿 x 方向走。
    返回的掩码同样要转置回 (rows, cols)，供上层判断哪些像素还需要扩散兜底。
    """
    ok = _strip_fill(arr.transpose(1, 0, 2), x0, x1, y0, y1)
    return ok.T


def _patchmatch_fill(arr: np.ndarray, y0: int, y1: int,
                     x0: int, x1: int,
                     iterations: int = 2) -> np.ndarray:
    """简化版 PatchMatch：在框周围找最像的 patch，由外向内一圈圈长进去。

    反射中位数是「每个像素各问一条边」，这里改成「整块一起问周围」：草地、
    布料、砖墙这类重复纹理能保住颗粒走向，不会把四个方向平均成糊块。纯
    numpy、不引新依赖，代价是比反射慢一个数量级，所以只作为显式档位，
    不进 auto 分派。

    步骤：
      1. 框内铺锚点网格，按到框边的距离分环，从最外环往里逐环合成，
         上一环的结果就是下一环的已知上下文；
      2. 每个锚点先扫一组结构化平移（覆盖常见纹理周期的整倍数），再做
         propagation（上/左邻居的最优偏移）+ random search（半径逐轮减半）。
         候选是任意整数坐标、不吸附到网格，周期纹理能找到精确相位；
      3. 匹配只在「已知像素」上算 7×7 采样点的 SSD；源块只要碰到还没填的
         框内像素就一票否决，绝不让水印白块被当成上下文学回去；
      4. 重叠 patch 用抬高的三角窗加权平均，最后复用四边接缝校正。
    返回已填好的像素掩码；没盖到的洞给个中性初值，交给 _diffuse 兜底。
    """
    height, width = arr.shape[:2]
    rows, cols = y1 - y0, x1 - x0
    if rows <= 0 or cols <= 0:
        return np.zeros((max(0, rows), max(0, cols)), dtype=bool)
    # 锚点间距越大，总锚点数越少；patch 取 2*step+1 保证相邻锚点的块有重叠
    step = int(np.clip(np.sqrt(rows * cols) / 40.0, 2, 12))
    ps = min(2 * step + 1, min(height, width))
    max_y, max_x = height - ps, width - ps
    if ps < 3 or max_y < 0 or max_x < 0:
        return _reflect_fill(arr, y0, y1, x0, x1)
    # 框几乎铺满整张图：上下或左右总有一侧找不到够大的已知源块
    if (y0 < ps and y1 > max_y) or (x0 < ps and x1 > max_x):
        return _reflect_fill(arr, y0, y1, x0, x1)

    rng = np.random.default_rng(20240617)  # 固定种子，同样输入给同样结果
    work = np.asarray(arr, dtype=np.float32)  # float32 时是视图，只写框内
    known = np.ones((height, width), dtype=bool)
    known[y0:y1, x0:x1] = False
    block = np.ascontiguousarray(work[y0:y1, x0:x1]).copy()
    filled = np.zeros((rows, cols), dtype=bool)

    # ---- 锚点网格与分环 ----
    ays = np.arange(y0, y1, step, dtype=np.int64)
    axs = np.arange(x0, x1, step, dtype=np.int64)
    na_y, na_x = int(ays.size), int(axs.size)
    gy_idx = np.broadcast_to(np.arange(na_y)[:, None], (na_y, na_x))
    gx_idx = np.broadcast_to(np.arange(na_x)[None, :], (na_y, na_x))
    ring_a = np.minimum(np.minimum(gy_idx, gx_idx),
                        np.minimum(na_y - 1 - gy_idx, na_x - 1 - gx_idx))
    n_rings = int(ring_a.max()) + 1
    ring_p = np.minimum(
        np.minimum(np.arange(rows)[:, None] // step,
                   np.arange(cols)[None, :] // step),
        np.minimum((rows - 1 - np.arange(rows))[:, None] // step,
                   (cols - 1 - np.arange(cols))[None, :] // step))

    field = np.full((na_y, na_x, 2), -1, dtype=np.int64)
    win1 = 0.15 + 0.85 * (1.0 - np.abs(np.linspace(-1.0, 1.0, ps)))
    win = np.outer(win1, win1).astype(np.float32)
    half, center = ps // 2, step // 2
    ii, jj = np.arange(ps)[:, None], np.arange(ps)[None, :]
    si = np.linspace(0, ps - 1, 7).astype(np.int64)
    sy, sx = si[:, None], si[None, :]

    # 结构化平移：近处细扫 + 远处按 1/4 跨度扫，覆盖常见纹理周期的整倍数
    radius = int(max(3 * ps, 32))
    vals = np.unique(np.concatenate([
        np.array([-ps, 0, ps], dtype=np.int64),
        np.linspace(-radius, radius, 5).astype(np.int64)]))
    oy, ox = np.meshgrid(vals, vals, indexing="ij")
    offsets = np.stack([oy.ravel(), ox.ravel()], axis=1)
    chunk = 96

    def _clip_pos(pos: np.ndarray) -> np.ndarray:
        pos[..., 0] = np.clip(pos[..., 0], 0, max_y)
        pos[..., 1] = np.clip(pos[..., 1], 0, max_x)
        return pos

    def _cost(ay, ax, pos, bad_box) -> np.ndarray:
        """(na, m, 2) 个源块左上角 → (na, m) 的 masked SSD。"""
        ty = np.clip(ay[:, None, None] + sy, 0, height - 1)
        tx = np.clip(ax[:, None, None] + sx, 0, width - 1)
        target = work[ty, tx]
        valid = known[ty, tx]
        cnt = np.maximum(valid.sum(axis=(1, 2)).astype(np.float32), 3.0)
        py = pos[..., 0][..., None, None] + sy
        px = pos[..., 1][..., None, None] + sx
        diff = target[:, None] - work[py, px]
        cost = np.sum(diff * diff * valid[:, None, :, :, None],
                      axis=(2, 3, 4)) / cnt[:, None]
        # 源块只要和「还没填的区域」相交就作废：水印白块绝不能进上下文
        by0, by1, bx0, bx1 = bad_box
        sy0, sx0 = pos[..., 0], pos[..., 1]
        cost[(sy0 < by1) & (sy0 + ps > by0)
             & (sx0 < bx1) & (sx0 + ps > bx0)] = np.inf
        return cost

    for ring in range(n_rings):
        bad_rows = np.flatnonzero((~known).any(axis=1))
        bad_cols = np.flatnonzero((~known).any(axis=0))
        if not bad_rows.size:
            break
        bad_box = (int(bad_rows[0]), int(bad_rows[-1]) + 1,
                   int(bad_cols[0]), int(bad_cols[-1]) + 1)
        by0, by1 = bad_box[0], bad_box[1]
        # 所有候选都失效时的安全源：贴着待填区上沿或下沿取一块纯已知内容
        safe_y = (int(np.clip(by0 - ps, 0, max_y)) if y0 >= ps
                  else int(np.clip(by1, 0, max_y)))
        safe = np.array([safe_y, int(np.clip(x0, 0, max_x))], dtype=np.int64)
        sel = np.argwhere(ring_a == ring)
        if not sel.size:
            continue
        na = int(sel.shape[0])
        # patch 以锚点格子的中心为原点，最外环因此有一半落在框外当上下文
        ay = y0 + sel[:, 0] * step + center - half
        ax = x0 + sel[:, 1] * step + center - half
        base = np.stack([ay, ax], axis=1)
        up = field[np.maximum(sel[:, 0] - 1, 0), sel[:, 1]].copy()
        left = field[sel[:, 0], np.maximum(sel[:, 1] - 1, 0)].copy()
        up_ok = (sel[:, 0] > 0) & (up[:, 0] >= 0)
        left_ok = (sel[:, 1] > 0) & (left[:, 0] >= 0)
        idx = np.arange(na)

        def _pick(cost, pos):
            k = np.argmin(cost, axis=1)
            best = pos[idx[:cost.shape[0]], k]
            dead = np.isinf(cost[idx[:cost.shape[0]], k])
            best[dead] = safe
            return best

        # pass 1：结构化平移粗搜，分块控制峰值内存
        cur = np.empty((na, 2), dtype=np.int64)
        for s in range(0, na, chunk):
            e = min(s + chunk, na)
            pos = _clip_pos(base[s:e, None, :] + offsets[None, :, :])
            cur[s:e] = _pick(_cost(ay[s:e], ax[s:e], pos, bad_box), pos)
        # pass 2：propagation + random search
        for it in range(max(1, iterations)):
            r = max(2 * ps, 16) * (0.5 ** it)
            rand = cur[:, None, :] + rng.uniform(-r, r, (na, 3, 2)).astype(np.int64)
            up_c = np.where(up_ok[:, None, None],
                            (up + np.array([step, 0]))[:, None, :],
                            cur[:, None, :])
            left_c = np.where(left_ok[:, None, None],
                              (left + np.array([0, step]))[:, None, :],
                              cur[:, None, :])
            cand = _clip_pos(np.concatenate(
                [cur[:, None, :], up_c, left_c, rand], axis=1))
            cur = _pick(_cost(ay, ax, cand, bad_box), cand)
        field[sel[:, 0], sel[:, 1]] = cur

        # 重叠 patch 加权平均，只写当前环，保证由外向内生长
        ring_mask = ring_p == ring
        acc = np.zeros((rows, cols, 3), dtype=np.float32)
        wsum = np.zeros((rows, cols, 1), dtype=np.float32)
        patches = work[cur[:, 0, None, None] + ii,
                       cur[:, 1, None, None] + jj]
        for k in range(na):
            gy0, gx0 = int(ay[k]) - y0, int(ax[k]) - x0
            py0, px0 = max(0, -gy0), max(0, -gx0)
            ly0, lx0 = max(0, gy0), max(0, gx0)
            ly1, lx1 = min(rows, gy0 + ps), min(cols, gx0 + ps)
            if ly1 <= ly0 or lx1 <= lx0:
                continue
            h, w = ly1 - ly0, lx1 - lx0
            ww = win[py0:py0 + h, px0:px0 + w] * ring_mask[ly0:ly1, lx0:lx1]
            acc[ly0:ly1, lx0:lx1] += patches[k, py0:py0 + h,
                                            px0:px0 + w] * ww[..., None]
            wsum[ly0:ly1, lx0:lx1] += ww[..., None]
        have = (wsum[..., 0] > 1e-6) & ring_mask
        if have.any():
            block[have] = acc[have] / wsum[have]
            filled |= have
            known[y0:y1, x0:x1] = filled
            work[y0:y1, x0:x1] = block

    if not filled.all():
        # 洞里别留着水印本身的颜色，给后面的扩散一个中性初值
        if filled.any():
            neutral = np.median(block[filled], axis=0)
        else:
            # 没填到任何像素时取框外紧邻一圈，别对整张图取中位数（大图几百 MB）
            strips = []
            if y0 > 0:
                strips.append(work[y0 - 1, x0:x1])
            if y1 < height:
                strips.append(work[y1, x0:x1])
            if x0 > 0:
                strips.append(work[y0:y1, x0 - 1])
            if x1 < width:
                strips.append(work[y0:y1, x1])
            neutral = (np.median(np.concatenate(strips), axis=0) if strips
                       else np.full(3, 128.0, dtype=np.float32))
        block[~filled] = neutral
    if filled.any():
        _reflect_seam_correction(arr, block, filled, y0, y1, x0, x1)
    result = np.clip(block, 0, 255)
    if np.issubdtype(arr.dtype, np.integer):
        result = np.rint(result)
    arr[y0:y1, x0:x1] = result
    return filled


def as_box_list(box) -> list:
    """把「一个框」或「一批框」统一成 [(x0, y0, x1, y1), ...]。

    一张图上同时有多个水印（比如左右各一个水印字样 + 右下角 AI 标签）时，
    传 list 就行；只补一次时仍可直接传四个数。
    """
    if box is None:
        return []
    first = box[0] if len(box) else None
    if isinstance(first, (list, tuple)):
        return [tuple(float(v) for v in one) for one in box if len(one) >= 4]
    if len(box) >= 4:
        return [tuple(float(v) for v in box[:4])]
    return []


def pick_method(box, width: int, height: int, method: str = "auto") -> str:
    """auto：横带走竖列复制，竖条走横行复制，接近方形的框走中位数反射。"""
    if method != "auto":
        return method
    y0, y1, x0, x1 = box_pixels(box, width, height)
    rows = max(1, y1 - y0)
    cols = max(1, x1 - x0)
    if cols >= rows * 2:
        return "strip"
    if rows >= cols * 2:
        return "strip_v"
    return "mirror"


def inpaint(rgb: np.ndarray, box, method: str = "auto") -> np.ndarray:
    """把框覆盖的区域补掉，返回新的 uint8 RGB 数组。

    box 可以是一个 (x0, y0, x1, y1) 比例框，也可以是多个框的列表。
    框内内容完全丢弃；框外像素一个都不动。
    method 取 auto / strip / strip_v / mirror / patchmatch / smooth / lama。
    """
    if method == "lama":
        # 模型级修复单独一层：装不了/没模型时直接报错，让界面提示用户
        import dedup_watermark_lama as lama
        return lama.inpaint(rgb, as_box_list(box))
    out = np.array(rgb, dtype=np.uint8, copy=True)
    height, width = out.shape[:2]
    arr = out.astype(np.float32)
    for one in as_box_list(box):
        y0, y1, x0, x1 = box_pixels(one, width, height)
        chosen = pick_method(one, width, height, method)
        if chosen == "smooth":
            _smooth_fill(arr, y0, y1, x0, x1)
        elif chosen in ("strip", "strip_v", "patchmatch"):
            if chosen == "strip":
                ok = _strip_fill(arr, y0, y1, x0, x1)
            elif chosen == "strip_v":
                ok = _strip_fill_v(arr, y0, y1, x0, x1)
            else:
                ok = _patchmatch_fill(arr, y0, y1, x0, x1)
            if not ok.all():
                known = np.ones((height, width), dtype=bool)
                known[y0:y1, x0:x1] = ok
                _diffuse(arr, known)
        else:
            ok = _reflect_fill(arr, y0, y1, x0, x1)
            if not ok.all():
                known = np.ones((height, width), dtype=bool)
                known[y0:y1, x0:x1] = ok
                _diffuse(arr, known)
        out[y0:y1, x0:x1] = np.clip(arr[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    return out


def output_path(src, out_dir=None, suffix: str = "_去水印",
                unique: bool = True) -> Path:
    """输出路径：默认同目录加后缀；unique=False 时不避让（批处理用来判断是否已做过）。"""
    src = Path(src)
    target_dir = Path(out_dir) if out_dir else src.parent
    stem = src.stem + suffix
    candidate = target_dir / (stem + src.suffix)
    if not unique:
        return candidate
    index = 2
    while candidate.exists():
        candidate = target_dir / f"{stem}({index}){src.suffix}"
        index += 1
    return candidate


def _open_for_edit(src):
    """读图：按 EXIF 方向摆正、取 RGB 数组，并把要跟着走的元数据带出来。

    返回 (arr, alpha, meta)：alpha 只有源图带透明通道时才有值（PNG/WebP
    的水印处理在 RGB 上做，透明度不该被顺手丢掉）；meta 是
    (icc_profile, exif)，方向标签已归 1——像素已经被 exif_transpose 转正，
    再带着原始方向值会让看图软件又转一次。
    """
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        alpha = None
        if (im.mode in ("RGBA", "LA", "PA")
                or (im.mode == "P" and "transparency" in im.info)):
            alpha = im.getchannel("A").copy()
        exif = im.getexif()
        if len(exif):
            exif[0x0112] = 1        # 像素已摆正，方向标签必须归 1
        else:
            exif = None
        meta = (im.info.get("icc_profile"), exif)
        arr = np.asarray(im.convert("RGB"))
    return arr, alpha, meta


def _save_result(image, target, quality: int = 95, meta=None, alpha=None,
                 strip_gps: bool = False) -> None:
    """按扩展名保存，把源图的 ICC / EXIF 写回，alpha 该带就带回。

    GPS 只在明确要求时才抹：默认保留拍摄信息，发图前要抹地点的人自己关。
    透明通道只在 PNG/WebP/TIFF 这类装得下的格式上贴回，JPEG 装不下就不贴。
    """
    suffix = target.suffix.lower()
    if alpha is not None and suffix in (".png", ".webp", ".tif", ".tiff"):
        image.putalpha(alpha)
    kwargs = {}
    if meta is not None:
        icc, exif = meta
        if icc:
            kwargs["icc_profile"] = icc
        if exif is not None:
            if strip_gps:
                exif.pop(0x8825, None)
            data = exif.tobytes()
            if data:
                kwargs["exif"] = data
    if suffix in (".jpg", ".jpeg"):
        image.convert("RGB").save(target, quality=quality, subsampling=0,
                                  **kwargs)
    elif suffix == ".webp":
        image.save(target, quality=quality, **kwargs)
    else:
        image.save(target, **kwargs)


def remove_watermark_file(src, box, dst=None, method: str = "auto",
                          quality: int = 95, strip_gps: bool = False) -> Path:
    """处理一张图，写到 dst（默认同目录加后缀，绝不覆盖原图）。

    元数据跟着走：ICC 色彩配置和 EXIF 都写进输出，方向标签归 1（像素已被
    exif_transpose 摆正）；strip_gps=True 时去掉 GPS 信息。PNG/WebP 的
    透明通道原样保留——补图只动 RGB，透明度没理由被一起抹掉。
    """
    src = Path(src)
    arr, alpha, meta = _open_for_edit(src)
    fixed = inpaint(arr, box, method)
    target = Path(dst) if dst else output_path(src)
    target.parent.mkdir(parents=True, exist_ok=True)
    _save_result(Image.fromarray(fixed, "RGB"), target, quality, meta,
                 alpha=alpha, strip_gps=strip_gps)
    return target


def iter_photos(folder):
    from dedup_models import PHOTO_EXT

    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix.lower() in PHOTO_EXT:
            yield path


def target_dir(path, out_dir=None, subdir: bool = False) -> Path:
    """单张图的输出目录。

    out_dir 为主时统一存那里；否则存原图旁边，subdir=True 再加一层
    `_去水印`。零散选来的若干张照片往往来自不同文件夹，所以必须按张算，
    不能拿第一张的目录当全体。
    """
    if out_dir:
        return Path(out_dir)
    parent = Path(path).parent
    return parent / "_去水印" if subdir else parent


def batch_remove(paths, box, out_dir=None, method: str = "auto",
                 quality: int = 95, cancel=None, on_progress=None,
                 subdir: bool = False, strip_gps: bool = False) -> dict:
    """批量处理；返回 {"done", "failed", "skipped", "total"}。

    同名输出已存在就跳过——重复点一次不会生成一堆 `_去水印(2)(3)`。
    strip_gps 透传给 remove_watermark_file：转发前要抹掉拍摄地点时打开。
    """
    paths = list(paths)
    done = skipped = 0
    failed = []
    total = len(paths)
    for index, path in enumerate(paths, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            target = output_path(path, target_dir(path, out_dir, subdir),
                                 unique=False)
            if target.exists():
                skipped += 1
            else:
                remove_watermark_file(path, box, target, method, quality,
                                      strip_gps=strip_gps)
                done += 1
        except Exception as exc:  # 单张失败不影响整批
            failed.append((str(path), str(exc)))
        if on_progress is not None:
            on_progress(index, total, str(path))
    return {"done": done, "failed": failed, "skipped": skipped,
            "total": total}


# ---------------------------------------------------------------- 浅色水印
# 半透明水印的参考色（亮黄），用来反推覆盖率 α
LIGHT_REF = (252.0, 248.0, 196.0)

# 常见浅色水印的参考色：反解时要知道水印是什么颜色
TINT_REFS = {
    "黄": (252.0, 248.0, 196.0),
    "蓝": (196.0, 236.0, 252.0),
    "粉": (252.0, 214.0, 238.0),
    "绿": (214.0, 250.0, 214.0),
}


def _tint_score(arr: np.ndarray, name: str) -> np.ndarray:
    """单个色系的“偏向程度”：正数越大表示越像那种淡色。"""
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    if name == "黄":
        return (r + g) * 0.5 - b
    if name == "蓝":
        return b - (r + g) * 0.5
    if name == "粉":
        return r - g
    if name == "绿":
        return g - (r + b) * 0.5
    return np.zeros(arr.shape[:2], dtype=np.float32)


def _tint_scores(rgb: np.ndarray) -> dict:
    arr = rgb.astype(np.float32)
    return {name: _tint_score(arr, name)
            for name in ("黄", "蓝", "粉", "绿")}


def _tint_cast(trend: np.ndarray) -> bool:
    """纸面自己是否带色偏（趋势中位 < -8）。抽样 1/8：中位数对抽样不敏感。"""
    return float(np.median(trend[::8, ::8])) < -8.0


def _tint_dir(score: np.ndarray, trend: np.ndarray,
              relative: bool) -> np.ndarray:
    """方向门：“确实往这个色上偏”。

    白纸上只看绝对值（纸面不偏色，值为正就是黄）；整页带色偏的拍屏
    （蓝灰底的代码页）里，水印笔画自身的偏色量仍是负的——实测纸面 -55、
    笔画 -15——只看绝对值会把整页水印判掉，真值召回只有 0.26；改成
    “比纸面黄 _TINT_REL_MARGIN 级”后掩膜召回 0.39→0.45（余量再放小到
    12 时召回 0.54，但解冷从 0.07 升到 0.11，过不了基线）。

    relative 由调用方算一次传进来（见 _tint_cast）：大图上这道门要在缩图和
    原分辨率各用一次，自己再算一遍趋势中位数是白花的时间。
    """
    gate = score > 0.5
    if relative:
        gate = gate | (score > trend + _TINT_REL_MARGIN)
    return gate


def _tint_hit(score: np.ndarray, trend: np.ndarray, resid: np.ndarray,
              limit: float, relative: bool) -> np.ndarray:
    """“比纸面偏色够多”的像素：残差过线 + 方向门（见 _tint_dir）。"""
    return (resid > limit) & _tint_dir(score, trend, relative)


def looks_like_photo(rgb: np.ndarray, limit: int = 25) -> bool:
    """照片护栏：文档截图的中位色度近 0（白纸），人像/风景随便就 30~60。

    只抽 1/16 的像素就行——中位数对抽样不敏感，而全图算一遍要 0.8 秒：
    批量大图时这一步本来就是快进快出的分支，不值得付全价。
    """
    sample = rgb[::4, ::4]
    if not sample.size:
        return False
    r = sample[..., 0].astype(np.int16)
    g = sample[..., 1].astype(np.int16)
    b = sample[..., 2].astype(np.int16)
    high = np.maximum(np.maximum(r, g), b)
    low = np.minimum(np.minimum(r, g), b)
    return float(np.median(high - low)) > limit


# 整张纸面判据（照片护栏的放行条件）。整页铺满淡色水印的截图裁块，九格
# 并集必然超过 _PHOTO_MASK_MAX，但它其实是一张纸：实测手机拍屏的代码页
# 亮面(luma>170) 0.85、亮面色度落在中位 ±18 的 0.94，文档页 0.97/1.00；
# 三张干净照片亮面只有 0.18/0.02/0.00。两条同时过线才当纸面。
_PAPER_BRIGHT = 0.55
_PAPER_PALE = 0.25
# 纸面要有字：拍屏的代码页/文档页面上深色笔画占 0.8%~9.4%；蓝天、白墙、
# 纯色背景是 0.00（基准里的 photo_blue_sky / clean_photo 就栽在这儿——
# 亮、色度也均匀，只靠前两条会把它们当纸面，于是跳过照片护栏、没人管）。
_PAPER_INK = 0.005


def _paper_page(rgb: np.ndarray, limit_bright: float = _PAPER_BRIGHT,
                limit_pale: float = _PAPER_PALE) -> bool:
    """这张图的主体是不是纸面/浅色屏幕，而不是照片纹理。

    照片护栏用它：纸面照片（拍屏的代码页、拍文档）一律走文档路径（整图
    一次检测 + 反解 + 自检），真正的照片才退回一个像素不动。抽样 1/4 就
    够——亮面占比、色度一致度这类量对抽样不敏感，12 MP 上也只要几十毫秒。
    """
    luma, chroma = _luma_chroma(np.ascontiguousarray(rgb[::4, ::4]))
    if luma.size == 0:
        return False
    bright = luma > 170.0
    bright_share = float(bright.mean())
    if bright_share < limit_bright:
        return False
    if float((luma < 128.0).mean()) < _PAPER_INK:
        return False          # 没有字：蓝天、白墙是照片，不是纸面
    # “不饱和”不能用绝对色度切：整页都有色偏的屏摄（蓝调屏幕、暖光台灯）
    # 纸面色度本来就有 30~60，硬门 chroma<35 会把一整页代码判成照片纹理，
    # 于是原样放过——用户拍屏照片“点了基本没变化”就是这么来的。改成
    # “亮面色度是否一致”：落在亮面中位 ±18 以内就算同一张纸，色偏多深
    # 都不影响（实测屏摄页 0.58→0.94，拍屏变体 0.44→0.64）。
    pale_chroma = np.asarray(chroma[bright], dtype=np.float32)
    median_chroma = float(np.median(pale_chroma))
    consistent = float((np.abs(pale_chroma - median_chroma) < 18.0).mean())
    return consistent >= limit_pale


_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _luma_chroma(rgb: np.ndarray):
    """一次算好亮度与色度，返回 (luma float32, chroma uint8)。

    大图上最大的坑是 ``arr.max(axis=2)``：跨通道归约是跳着读的，12 MP 一次要
    3.5 秒，而一次一键抠会反复调它 8 次（detect_tint / 反解 / 灰水印 / 照片
    护栏各自算一遍）。换成“先转 int32 再两两比较”后同样的图只要 0.2 秒；
    亮度用 77/150/29 的整数权重（≈ Rec.601 × 256），和浮点公式差不到 1/255。
    """
    # tensordot 一次点乘三个通道（就是调 BLAS），12 MP 只要 0.09 秒；
    # 先转 int32 再整数加权要 0.60 秒（uint16 反而更慢，0.97 秒）。
    luma = np.tensordot(rgb, _LUMA_WEIGHTS, axes=([2], [0]))
    r8, g8, b8 = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    high = np.maximum(np.maximum(r8, g8), b8)
    low = np.minimum(np.minimum(r8, g8), b8)
    return luma, high - low


def _robust_threshold(score: np.ndarray, floor: float = 3.0,
                      cap: float = 8.0) -> float:
    """用中位数绝对偏差估噪声，阈值随图片自动定：干净白底上能抓到 ⩽3 的淡差。"""
    med = float(np.median(score))
    mad = float(np.median(np.abs(score - med)))
    return float(np.clip(4.0 * 1.4826 * mad, floor, cap))


def _local_trend(score: np.ndarray, valid: np.ndarray,
                 radius: int = 48) -> np.ndarray:
    """局部“纸面基准”：只用 valid 像素算的归一化均值趋势。

    score 减掉它就是相对周围纸面的偏色：整片彩色、渐变色块、整条高亮行
    都是低频，减完归零，不再把全图门限抬上去，极淡的水印（只差 1.5~3）
    也就不会再沉到门限以下；水印笔画是紧凑的高频结构，减完还剩大半。
    和 detect_light_in_box 里“全投影减去自身模糊”是同一个思路，只是这里
    在 1/8 分辨率上算趋势，12 MP 也只要几十毫秒。

    为什么不按 128×128 分块取中位数：块内取常数、或把块中位数插值回去，
    遇到“灰表头压着暖色纸”这种色调边界时整片暖纸相对基准都是正的（实测
    15% 的画面被判成淡黄）；均值趋势下大块区域的残差为零，只剩边界一圈。
    """
    height, width = score.shape
    step = 8 if min(height, width) >= 64 else 1
    small = np.asarray(score[::step, ::step], dtype=np.float32)
    vs = np.asarray(valid[::step, ::step], dtype=bool)
    if not vs.any():
        return np.zeros_like(score, dtype=np.float32)
    r = max(2, int(round(radius / step)))
    acc, cnt = _box_blur_known(small, vs, r)
    trend = acc[..., 0]
    # 窗口里没有 valid 像素（整片彩色/整块高亮）：退回全图中位，不能拿 0 当基准
    trend = np.where(cnt >= 1, trend, float(np.median(small[vs])))
    if step > 1:
        # 趋势本来就是低频量，最近邻放大到原尺寸：8 像素一级台阶只有零点几
        # 级色阶，够不着阈值
        trend = np.repeat(np.repeat(trend, step, axis=0), step, axis=1)
    return np.ascontiguousarray(trend[:height, :width], dtype=np.float32)


def _stroke_density(mask: np.ndarray, min_neighbours: int = 3) -> float:
    """掩膜里“像笔画”的像素占比：3×3 内至少 min_neighbours 个邻居也是掩膜。

    真实水印字是连成条的（实测文档 0.99、平铺 1.00、屏摄 0.86）；白纸上的
    彩色噪点、照片里的零星偏色是散的（实测 0.00~0.07）。少了这一条，一张
    干净屏摄图会被投成“粉”并整幅反解——基准里它于是改了 56% 的像素。
    """
    if not mask.any():
        return 0.0
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    crop = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    height, width = crop.shape
    # 3×3 邻居计数用积分图：原来 8 次错位切片相加，12 MP 掩膜上每次 0.6 秒
    # （错位视图不连续，每次都要缓冲拷贝）；积分图两次整数累加 + 四角相减
    # 结果逐像素一致，只要 0.15 秒。crop 放在 (2,2) 起，左上留出两行两列
    # 零边界，窗口和 = 右下 - 上 - 左 + 左上，再减掉中心自己就是 8 邻居。
    sat = np.zeros((height + 3, width + 3), dtype=np.int32)
    sat[2:height + 2, 2:width + 2] = crop
    sat.cumsum(0, out=sat)
    sat.cumsum(1, out=sat)
    # 只对掩膜里的像素取值（几十万个），不在整张 12 MP 图上做四角相减
    ys, xs = np.nonzero(crop)
    total = (sat[ys + 3, xs + 3] - sat[ys, xs + 3]
             - sat[ys + 3, xs] + sat[ys, xs])
    return float(((total - 1) >= min_neighbours).mean())


# 浅色水印的三道门（够亮、不饱和、绿通道不低）。检测、掩膜召回、大图
# 降采样都按同一套数值，改的时候只改这里。
_PALE_LUMA = 140.0
_PALE_CHROMA = 45.0
_PALE_GREEN = 120
# 整页带色偏时，“偏这个色”改按“比局部纸面黄多少”判（见 _tint_hit）。
# 16→12：拍屏代码页上笔画与纸面的黄度差只有十几级，16 的门把半截笔画挡在
# 掩膜外（召回 0.45→0.54）。此前不敢放到 12 是因为解冷会从 0.07 升到 0.11；
# 现在投影带“黄度不低于纸面”护栏（见 _project_light_watermark），多解出来
# 的像素不会再被扣成发蓝，实测 cold 反而从 0.077 降到 0.020。
_TINT_REL_MARGIN = 12.0
# 照片路径的整图护栏。网格检测逐格只占自己的一小块（格内 25% 上限），但九格
# 加起来可以是很大一片：真实干净照片（毕业典礼、宿舍合影，1600×1200）实测
# 并集 15%~18%，而且九格各投各的色系（蓝/绿/黄/深黄各来一份）；合成水印
# 照片只有 1.5%~4.7%。逐格阈值分不开这两类（干净照片每格都过线），整图
# 占比能。超过 8% 一律当照片纹理，一个像素不动。
_PHOTO_MASK_MAX = 0.08
# 投票按“多强”而不是“多少”：整页偏色（蓝调屏摄页、光照渐变）会给出十几万个
# 但只比门限高两三级的像素，真水印笔画是少量、却比门限高好几倍的高频结构。
# 票数 = 过线像素里残差最强那批的中位残差 ÷ 该色系的自噪声门限（同一张屏摄
# 图上黄 9.96 / 蓝 5.61，而像素数是蓝 19 万 > 黄 6 万，按数量投票必输）。
_TINT_TOP_PIXELS = 2000
_TINT_MIN_STRENGTH = 1.5       # 票数（残差 / 门限）至少 1.5 才算找到水印


def detect_tint(rgb: np.ndarray, gmin: int = _PALE_GREEN,
                luma_gate: float = _PALE_LUMA, stats=None) -> str:
    """判断这张图上的浅色水印偏哪种颜色（黄/蓝/粉/绿），全没就返回空串。"""
    arr = rgb.astype(np.float32)
    g = arr[..., 1]
    luma, chroma = stats if stats is not None else _luma_chroma(rgb)
    pale = (luma > luma_gate) & (chroma < _PALE_CHROMA) & (g >= gmin)
    if not pale.any():
        return ""
    best, best_strength = "", 0.0
    min_count = max(200, luma.size // 1000)
    scores = _tint_scores(arr)
    for name, score in scores.items():
        # 减掉局部纸面趋势：整片彩色抬高不了门限，极淡的水印也能进投票
        resid = score - _local_trend(score, pale)
        limit = _robust_threshold(resid[pale], floor=2.0, cap=8.0)
        # 还要“绝对方向上真的偏这个色”：局部基准只能说明它比周围纸面淡，
        # 而彩色纸上的白字、高光边缘同样“更不像那个底色”（实测蓝灰底
        # 屏幕照片会被投成淡黄），它们自身的偏色其实是 0。
        hit = (resid > limit) & pale & (score > 0.5)
        count = int(hit.sum())
        # 连贯度门：真水印是连着的笔画，噪点是散的（见 _stroke_density）
        if count and _stroke_density(hit) < 0.5:
            continue
        # 占比太小就不算水印（至少千分之一）
        if count < min_count:
            continue
        # 强度：过线像素里最强的那些的中位残差，换成“自噪声门限的倍数”。
        # 取过线像素而不是全图最高的像素：小图上水印只有几百像素，全图
        # 前 2000 名会把大半名额让给零残差的纸面，强度被稀释成 0。
        hit_resid = resid[hit]
        k = min(_TINT_TOP_PIXELS, int(hit_resid.size))
        top = np.partition(hit_resid, -k)[-k:]
        strength = float(np.median(top)) / limit if limit else 0.0
        if strength > best_strength:
            best, best_strength = name, strength
    return best if best_strength >= _TINT_MIN_STRENGTH else ""


def _tint_residual(rgb: np.ndarray, tint: str, stats=None):
    """检测用的那把尺子：偏色分数、去趋势残差、够亮门、自定阈值。

    detect_light_watermark 只吃“过没过线”，而大图降采样和掩膜召回要中间量
    自己下软门；抽出来共用，省得三处各写一遍同样的门限与阈值（改一处漏两处
    是这类检测代码最常见的坑）。没有任何“够亮”像素时返回 None。
    """
    luma, chroma = stats if stats is not None else _luma_chroma(rgb)
    pale = ((luma > _PALE_LUMA) & (chroma < _PALE_CHROMA)
            & (rgb[..., 1] >= _PALE_GREEN))
    if not pale.any():
        return None
    score = _tint_score(rgb.astype(np.float32), tint)
    trend = _local_trend(score, pale)
    resid = score - trend
    limit = _robust_threshold(resid[pale], floor=2.0, cap=8.0)
    return score, resid, pale, limit, trend


def detect_light_watermark(rgb: np.ndarray, diff=None, gmin: int = _PALE_GREEN,
                           luma_gate: float = _PALE_LUMA,
                           tint=None, stats=None) -> np.ndarray:
    """找浅色（淡黄/淡蓝/淡粉/淡绿）半透明水印的像素。

    判据：相对周围纸面的偏色 + 够亮 + 不饱和。低饱和是为了避开彩色 logo、
    选中框这类真·彩色元素；基准取局部纸面趋势（_local_trend），
    所以整片彩色（图表、高亮行）不再把门限抬高，交替底色的表格上也能抓住
    相对周围只差 1.5~3 的极淡水印；阈值仍由图自身的噪声自动定。
    """
    g = rgb[..., 1]
    luma, chroma = stats if stats is not None else _luma_chroma(rgb)
    pale = (luma > luma_gate) & (chroma < _PALE_CHROMA) & (g >= gmin)
    name = tint if tint is not None else detect_tint(rgb, gmin, luma_gate,
                                                    stats=(luma, chroma))
    if not name:
        return np.zeros(luma.shape, dtype=bool)
    arr = rgb.astype(np.float32)
    score = _tint_score(arr, name)
    if diff is not None:
        # 复检残影时调用方给的是绝对差门（要问“还剩多少偏色”），照旧直接用
        return (score > float(diff)) & pale
    trend = _local_trend(score, pale)
    resid = score - trend
    limit = _robust_threshold(resid[pale], floor=2.0, cap=8.0)
    return _tint_hit(score, trend, resid, limit, _tint_cast(trend)) & pale


def estimate_tint_ref(rgb: np.ndarray, mask: np.ndarray,
                      fallback=None, tint=None,
                      top_pct: float = 5.0) -> tuple:
    """从掩膜里最亮的一小撮像素自估水印参考色，替代写死的 TINT_REFS。

    取掩膜内亮度最高 5% 像素的中位色 —— 它们是「最淡的水印压在白底」，
    偏色方向可信、离群少（抗锯齿/黑字边缘被排除），但色度被 α 稀释过：
    直接拿它当 W 会让 (I-B)/(W-B) 系统性偏大，实测蓝色水印被过矫正到
    比原来更蓝。所以先估纸面亮度（浅色水印总有一个通道几乎不衰减，用
    观测色的最大通道近似），再把这一点偏色按固定参考色的色度幅度还原。
    结果是：色相方向跟图走（各家 App 水印色自适应），色度幅度与反解公式
    的标定保持一致（α 不漂移）。

    护栏：偏色太弱、放大倍数离谱、色相方向与固定色系相反、结果过暗时，
    一律退回固定参考色。
    """
    if fallback is None:
        fallback = TINT_REFS.get(tint, LIGHT_REF) if tint else LIGHT_REF
    base = np.asarray(fallback, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return tuple(float(v) for v in base)
    arr = np.asarray(rgb, dtype=np.float32)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    vals, lum = arr[mask], luma[mask]
    # 12 MP 的扫描页上掩膜能有上百万像素，argpartition 逐个算要 2 秒；
    # 取“最亮的 5% 的中位色”只需要一个抽样代表值，封顶 20 万个像素足够。
    if vals.shape[0] > 200_000:
        pick = np.linspace(0, vals.shape[0] - 1, 200_000).astype(np.int64)
        vals, lum = vals[pick], lum[pick]
    k = min(vals.shape[0], max(1, int(np.ceil(vals.shape[0] * top_pct / 100.0))))
    obs = np.median(vals[np.argpartition(lum, -k)[-k:]], axis=0).astype(np.float32)
    paper = float(obs.max())
    delta = obs - paper                       # 相对纸面的偏色（各通道 ≤0）
    chroma_obs = float(-delta.min())
    chroma_base = float(base.max() - base.min())
    if chroma_obs < 2.0 or chroma_base < 2.0:
        return tuple(float(v) for v in base)
    scale = float(np.clip(chroma_base / chroma_obs, 0.5, 12.0))
    base_delta = base - float(base.max())
    denom = float(np.linalg.norm(delta) * np.linalg.norm(base_delta))
    if denom > 0 and float(np.dot(delta, base_delta) / denom) < 0.3:
        return tuple(float(v) for v in base)   # 偏色方向反了，多半是误检
    ref = np.clip(paper + delta * scale, 0.0, 255.0)
    if float(ref.min()) < 120.0:
        return tuple(float(v) for v in base)
    return tuple(float(v) for v in ref)


def _choose_tint_ref(rgb: np.ndarray, mask: np.ndarray, tint: str,
                     strength: float = 1.0) -> tuple:
    """在「固定参考色 / 自估参考色 / 两者折中」里选反解后残影最小的那个。

    α 与水印色度在单张图上无法分离（观测到的偏色是 α·(W-B)），所以纯自估
    偶尔会跑偏。这里用图自身做闭环：反解完看水印区还剩多少偏色（残影和
    过矫正都会让 |偏色| 变大），挑最小的。固定表因此只在确实更好时才被
    替换，标准四色不会有任何回归。
    """
    base = TINT_REFS.get(tint, LIGHT_REF)
    # 只比“哪个参考色反解后残影更小”，是均值型判定，不必上全分辨率：
    # 12 MP 整幅反解一次要 2 秒，三个候选就是 6 秒；抽 1/3 像素后 0.7 秒，
    # 选出的参考色再拿去全分辨率反解（这一步的精度才真正影响像素）。
    step = 3 if rgb.shape[0] * rgb.shape[1] > 2_000_000 else 1
    probe_rgb = rgb[::step, ::step] if step > 1 else rgb
    probe_mask = mask[::step, ::step] if step > 1 else mask
    if probe_mask.sum() < 200:
        probe_rgb, probe_mask = rgb, mask
    estimated = estimate_tint_ref(probe_rgb, probe_mask, tint=tint)
    mid = tuple((np.asarray(base, dtype=np.float32)
                 + np.asarray(estimated, dtype=np.float32)) * 0.5)
    best, best_cost = base, float("inf")
    for ref in (base, estimated, mid):
        fixed = undo_light_watermark(probe_rgb, strength, ref=ref, tint=tint,
                                     mask=probe_mask)
        cost = float(np.abs(_tint_score(fixed.astype(np.float32),
                                        tint)[probe_mask]).mean())
        if cost < best_cost:
            best, best_cost = ref, cost
    return best


def _run_spans(mask: np.ndarray):
    """每个像素到所在连续段左/右、上/下断点的距离（四张图）。

    注意这不是“整段长度”：长直线中间的值大、两个端头小。_run_lengths 取
    每对里较小的那个，刚好是“到最近断点的距离”（区分笔画和长直线够用）；
    而要判“这一整条是不是长直线”，得把两个方向加起来减一（见
    _neutral_mask）——只看最近断点的话，长直线的两个端头各 max_run 像素
    会被当成短笔画漏过去。
    """
    height, width = mask.shape
    # int16 而不是默认的 int64：大图上这四道 accumulate 原本占 2.8 秒，窄类型
    # 把内存带宽降下来一半又一半（结果完全一样；超宽图才退回 int32）
    dtype = np.int16 if max(height, width) < 32000 else np.int32
    rows = np.broadcast_to(np.arange(width, dtype=dtype),
                           (height, width))
    left = rows - np.maximum.accumulate(np.where(mask, 0, rows + 1),
                                        axis=1) + 1
    right = np.minimum.accumulate(
        np.where(mask, width, rows - 1)[:, ::-1], axis=1)[:, ::-1] - rows + 1

    cols = np.broadcast_to(np.arange(height, dtype=dtype)[:, None],
                           (height, width))
    up = cols - np.maximum.accumulate(np.where(mask, 0, cols + 1),
                                      axis=0) + 1
    down = np.minimum.accumulate(
        np.where(mask, height, cols - 1)[::-1], axis=0)[::-1] - cols + 1
    return left, right, up, down


def _run_lengths(mask: np.ndarray):
    """每个像素到最近断点的距离（横、竖各一张），用来区分“笔画”和“长直线”。"""
    left, right, up, down = _run_spans(mask)
    return np.minimum(left, right), np.minimum(up, down)


def _neutral_mask(rgb: np.ndarray, stats=None) -> np.ndarray:
    """淡灰色水印：没有偏色，只是比纸面暗一点点。

    难点：灰色网格线和灰色水印亮度几乎一样，只能看形状——网格线很长、
    笔画很短。所以要求横、竖两个方向的连续段都不长。
    """
    luma, chroma = stats if stats is not None else _luma_chroma(rgb)
    background = float(np.percentile(luma, 90))
    deficit = background - luma
    candidate = (chroma < 6.0) & (deficit > 1.5) & (deficit < 40.0)
    left, right, up, down = _run_spans(candidate)
    # 60 像素以上的连续段算“长直线”（表格线、扫描行），不算笔画。这里必须
    # 用整段长度（左 + 右 - 1）：只看“到最近断点的距离”时，一条长直线的
    # 两个端头各有 60 像素会被当成短笔画，重铺背景时就把线的两端刷成纸色
    # （实测一张 1300×1000 的文字页上，水印洗得干净但 845 个线色像素被改）。
    return (candidate & ((left + right - 1) < 60)
            & ((up + down - 1) < 60))


def _near_dark(mask: np.ndarray, luma: np.ndarray, radius: int = 8) -> np.ndarray:
    """掩膜里的像素附近有没有深色内容（正文笔画、表格线、阴影）。

    重铺背景是从 ~mask 估出来的平滑色，铺到“字的抗锯齿边”上就是把字刷掉
    一半：合成文字页实测 10536 个 AA 像素被重铺，改动中位 73 级。AA 边在
    亮度/色度上和淡灰水印一模一样（中性、比纸暗二十几级），唯一的分界是
    位置——水印盖在空白纸上，AA 边紧贴笔画。
    大图降到 1/2 分辨率算（同 _flatten_background 与残影补洞那两处），半径
    同步减半；只看附近的已知像素（掩膜自身不算“深色内容”，否则粗笔画会
    自己把自己挡住）。
    """
    known = ~mask
    step = 2 if luma.size > 4_000_000 else 1
    known_small = known[::step, ::step]
    dark_small = (luma[::step, ::step] < 145) & known_small
    frac = _box_blur_known(dark_small.astype(np.float32), known_small,
                           max(3, radius // step))[0][..., 0]
    if step > 1:
        frac = _upsample2(frac, luma.shape)
    return frac > 0.0


def _nearest4_fill(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """四方向“最近的已知像素”取中位数。

    只对掩膜里的像素取值：笔画穿过表格线时，上下给的是白底、左右给的是线色，
    中位数落回白底，不会像各向扩散那样把线色刷成一块。
    """
    height, width = mask.shape
    if not mask.any():
        return np.array(arr, dtype=np.uint8, copy=True)
    known = ~mask
    ys, xs = np.nonzero(mask)
    # 只算“有水印像素的那些行/列”。全图建索引再 accumulate 要开 4 张 12 MP
    # 的 int64 数组（每张 96 MB），实测 4.4 秒；而一张扫描页上的残影往往
    # 只占几十行，抽出来算不到 0.4 秒，结果逐像素一致。
    rows = np.unique(ys)
    cols = np.unique(xs)
    row_pos = np.searchsorted(rows, ys)
    col_pos = np.searchsorted(cols, xs)
    idx_w = np.arange(width, dtype=np.int32)
    idx_h = np.arange(height, dtype=np.int32)
    sub_rows = known[rows]
    left = np.maximum.accumulate(np.where(sub_rows, idx_w, -1), axis=1)[row_pos, xs]
    right = np.minimum.accumulate(np.where(sub_rows, idx_w, width)[:, ::-1],
                                  axis=1)[:, ::-1][row_pos, xs]
    sub_cols = known[:, cols]
    up = np.maximum.accumulate(np.where(sub_cols, idx_h[:, None], -1),
                               axis=0)[ys, col_pos]
    down = np.minimum.accumulate(np.where(sub_cols, idx_h[:, None], height)[::-1],
                                 axis=0)[::-1][ys, col_pos]
    cands = []
    for yy, xx, ok in ((ys, left, left >= 0),
                       (ys, right, right <= width - 1),
                       (up, xs, up >= 0),
                       (down, xs, down <= height - 1)):
        pick = arr[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)]
        cands.append(np.where(ok[:, None], pick, np.nan).astype(np.float32))
    # 手写 NaN 中位数：np.nanmedian 内部走 masked array，12 MP 上仅这一层
    # 包装就要 1 秒。把 NaN 换成 +inf 排序后取中间两个即可（4 个候选）。
    stack = np.stack(cands)
    finite = ~np.isnan(stack[..., 0])
    count = finite.sum(axis=0)
    stack[~finite] = np.inf
    stack.sort(axis=0)
    lo = np.maximum((count - 1) // 2, 0)
    hi = np.maximum(count // 2, 0)
    med = (np.take_along_axis(stack, lo[None, :, None], axis=0)[0]
           + np.take_along_axis(stack, hi[None, :, None], axis=0)[0]) * 0.5
    out = arr.copy()
    good = count > 0
    out[ys[good], xs[good]] = np.clip(med[good], 0, 255).astype(np.uint8)
    return out


def _undo_exclude(arr: np.ndarray, ref: np.ndarray, luma: np.ndarray,
                  mask) -> np.ndarray:
    """估局部背景时要排除的像素：给了掩膜就用它，没给就先粗找一遍。

    背景里一旦混进水印色，B̂ 被拉向水印，α 系统性偏小、解不干净，所以
    排除区必须比掩膜略大（膨胀 2 像素把抗锯齿边缘一起排除）。
    没传掩膜时用最亮的一成像素当纸面粗估 α，把明显偏色的像素当排除区：
    只是个引导量，不求准，够让第一版 B̂ 落在纸上就行。
    """
    if mask is not None:
        return _grow_mask(np.asarray(mask, dtype=bool), 2)
    paper = np.median(arr[luma >= np.percentile(luma, 90.0)], axis=0)
    w = ref - paper
    den = float(np.dot(w, w))
    if den < 64.0:
        return np.zeros(luma.shape, dtype=bool)
    return (arr - paper) @ w / den > 0.05


def _local_paper(arr: np.ndarray, unknown: np.ndarray, radius: int = 12):
    """只用水印外的已知像素估局部底层色 B̂（纸面、灰表头、暖色底都算进来）。

    _box_blur_known 是归一化盒滤波：窗口里没有已知像素的位置会摊到最近的
    已知色上，所以水印笔画很密（60 px 大字）时也能越过笔画取到两侧纸面。
    大图降一半分辨率算——B̂ 本来就是平滑量，省掉 3/4 的积分图开销。
    返回 (background, count)；没有可用像素时返回 None。
    """
    known = ~unknown
    height, width = arr.shape[:2]
    if int(known.sum()) < 64:
        return None
    if known.size <= 1_000_000:
        return _box_blur_known(arr, known, radius)
    # B̂ 是“这张纸是什么颜色”级别的平滑量：1/2、1/4 分辨率都够用，而三通道
    # 积分图的代价按面积走，12 MP 上 1/4 比分半又快一倍
    step = 2 if known.size <= 4_000_000 else 4
    sub = arr[::step, ::step]
    background, count = _box_blur_known(sub, known[::step, ::step],
                                        max(2, radius // step))
    background = np.repeat(np.repeat(background, step, axis=0), step, axis=1)
    count = np.repeat(np.repeat(count, step, axis=0), step, axis=1)
    return background[:height, :width], count[:height, :width]


def undo_light_watermark(rgb: np.ndarray, strength: float = 1.0,
                        ref=None, tint=None, mask=None) -> np.ndarray:
    """把半透明浅色水印“解”掉，而不是“补”掉。

    I = (1-α)·B + α·W，逐像素用局部背景 B̂ 做投影估 α：
    α = ⟨I-B̂, W-B̂⟩ / ‖W-B̂‖²，再反解 B = (I - αW)/(1-α)。

    为什么必须用局部 B̂：原先把背景当中性色，直接拿 (R-B)/(Wr-Wb)、
    (G-B)/(Wg-Wb) 的均值估 α，等于丢掉 (1-α)(Br-Bb) —— 灰表头、淡蓝底、
    暖色纸上 α 全估偏，只能靠 clip((luma-200)/40, 0.35, 1) 硬压修正强度，
    表头亮度 210~225 时只有 0.35 的力度，黄印解不干净、还留一道浅影。
    换成局部背景后，背景自身的色偏被投影吸收，那个补偿系数整个不需要了。

    中性变暗（灰色表格线、阴影）不能当成水印：它的色度偏离是 0，投影却
    因为 ‖W-B̂‖ 里那个大负分量而偏大，所以再加一道色度同向门——只认色度
    往 W 那边偏的像素，正文和表格线压根不动。
    strength 是修正强度（1.0 全解，0.5 只解一半）。
    ref 显式传入时优先（传自估值）；否则按 tint 查固定表。mask 是水印像素
    （不给就自己粗找，见 _undo_exclude）。
    """
    if ref is None:
        ref = TINT_REFS.get(tint, LIGHT_REF) if tint else LIGHT_REF
    arr = rgb.astype(np.float32)
    wref = np.asarray(ref, dtype=np.float32)
    luma = np.tensordot(arr, _LUMA_WEIGHTS, axes=([2], [0]))
    unknown = _undo_exclude(arr, wref, luma, mask)
    paper = _local_paper(arr, unknown, 12)
    if paper is None:
        return np.array(rgb, dtype=np.uint8, copy=True)   # 全图都是“水印”：无从反解
    background, count = paper
    lost = count <= 0
    if lost.any():
        # 窗口里一个已知像素都没有（整片都被排除）：退回整图中位色，
        # 别拿积分图的 0 当纸面（那会把像素解到溢出）
        rest = arr[~unknown]
        background[lost] = (np.median(rest, axis=0) if rest.size
                            else arr.mean(axis=(0, 1)))
    w = wref - background
    den = np.einsum("ijk,ijk->ij", w, w)
    dev = arr - background
    dot = np.einsum("ijk,ijk->ij", dev, w)
    alpha = np.clip(dot / np.maximum(den, 64.0) * float(strength), 0.0, 0.6)
    alpha[(luma < 150.0) | (alpha < 0.015)] = 0.0
    if mask is None:
        # 没有掩膜时会整幅反解，必须挡掉“中性变暗”（灰色表格线、阴影）：
        # 它们的色度偏离是 0，投影却因为 ‖W-B̂‖ 里那个大负分量而偏大。
        # 色度同向门 = Σ_c(dev_c-d̄)(w_c-w̄) = dev·w - 3·d̄·w̄，不用另开数组。
        # 有掩膜时已经限定在掩膜内，这一趟 12 MP 的求均值可以省掉。
        chroma_dot = dot - 3.0 * (dev.mean(axis=2) * w.mean(axis=2))
        alpha[chroma_dot <= 0.0] = 0.0
    if mask is not None:
        # 只在“水印像素（含抗锯齿外扩一圈）”上反解：局部背景在色调边界上
        # 必然估不准，放开就是边界两侧互相“纠正”、把好像素洗出色偏。
        # 掩膜外的像素本来就该一个都不动。
        alpha[~unknown] = 0.0
        # α 是水印本身的属性（半透明度），不是像素的属性：同一枚水印处处
        # 相同。逐像素投影却被纹理/摩尔纹噪声主导——实测屏摄样本的“逐像素
        # 最优 α”中位数竟是 -0.23，现公式在它上面反解反而把误差从 6.39 推到
        # 6.09。拿掩膜内的稳健中位当区域值，只保留逐像素的“哪块算水印”
        # 支持（α=0 的像素仍然一个不动）。三个带真值样本上一致变好：
        # 屏摄 6.09→3.92、黄印文档 2.47→1.83、平铺文档 1.25→0.86。
        support = alpha > 0.0
        if int(support.sum()) >= 200:
            region = float(np.median(alpha[support]))
            # 逐像素 α 只给外沿用：笔画外沿是部分覆盖，像素自己的投影本来就
            # 比芯子小，按区域值套上去会矫正过头（实测屏摄笔画外 1px 的环
            # 误差 0.46→3.90），按 0 又留着那圈淡影。芯子仍用区域值——它是
            # 纹理/摩尔纹噪声最小的稳健量，换成逐像素投影会让细笔画解不净
            # （实测黄印文档 hit 0.88→0.84）。分界沿用原来的 0.35·区域α：
            # 过线的是芯子，没过线的是外沿，各用各的 α。
            alpha = np.where(alpha >= 0.35 * region, region, alpha)
    denom = np.clip(1.0 - alpha, 0.05, 1.0)
    # 逐通道就地在 arr 上算：(arr - α·W) / (1-α)。原来走的是
    # (arr - alpha[...,None]*W)/denom[...,None]，要多开两个 12 MP×3 通道的
    # 临时数组（各 144 MB），整次反解 0.7 秒里一半花在分配和填零上。
    for ch, wc in ((arr[..., 0], wref[0]), (arr[..., 1], wref[1]),
                   (arr[..., 2], wref[2])):
        np.subtract(ch, alpha * wc, out=ch)
        np.divide(ch, denom, out=ch)
    np.clip(arr, 0, 255, out=arr)
    # 护栏：反解不该把像素打得比原像素暗太多（参考色估错、蓝灰底被误认成
    # 蓝水印时，(I-αW)/(1-α) 会把背景打成近黑）。暗超 40 的恢复原值。
    fixed_luma = np.tensordot(arr, _LUMA_WEIGHTS, axes=([2], [0]))
    too_dark = (alpha > 0) & (fixed_luma < luma - 40.0)
    arr[too_dark] = rgb[too_dark]
    # 试过两条过冲护栏（封顶到纸面 +8、只允许“更靠近纸面”的像素生效）：
    # 基准上 doc_yellow 0.46→0.51、doc_tiled 0.40→0.39，总均值持平，
    # 收益抵不上多两趟全图运算，所以不带。屏摄那例的过冲仍待解。
    return arr.astype(np.uint8)


def _tile_paper(arr: np.ndarray, unknown: np.ndarray, tile: int = 48):
    """分块取“纸面像素”的中位色当局部纸色 B̂。

    为什么不用 _local_paper 的半径 12 盒滤波：拍屏大字水印的笔画十几像素宽，
    半径 12 的窗口落到笔画芯里可能一个已知像素都没有（实测 0.2% 的掩膜像素），
    退回全图中位色时，整页的暗角/色偏就被抹成一个值；而这个值一旦比真实纸面
    暖，投影就会把纸也当成水印扣掉。分块中位在“这一块纸是什么颜色”这个尺度
    上是稳健的，块内被水印盖满时再从相邻块借。

    三处防“纸色被水印污染”（拍屏代码页上块中位偏暖 10~20 级，投影就扣不
    够、留下黄字影）：
    - 块内只取纸面候选：亮、低饱和、离深色内容（正文/代码/表格线）2 像素
      以外。文字的抗锯齿边很亮但偏彩，混进中位会把纸色拉蓝（实测有 -44 的块）。
    - 纸面候选不足 24 个的块直接作废（整块是正文/代码/暗底），不再退回
      “所有已知像素”——那会把深色文字（偏黄比纸高 8~10）算进中位。
    - 贴着掩膜、块中位又明显高于 7×7 邻域中位（> +4.5，说明已知像素里大半
      还是水印）的块判为污染，作废后由半径 2 块、1/d² 权重的归一化卷积从
      干净块插值补进来；对线性光照渐变无偏，也能跨过 3 块宽的笔画。

    只给“方向投影”用，不参与逐像素 α 反解；块不用太大——48 px 已经比纸面
    的渐变尺度细。
    """
    height, width = arr.shape[:2]
    unknown = np.asarray(unknown, dtype=bool)
    known = ~unknown
    if int(known.sum()) < 64:
        return None
    luma, chroma = _luma_chroma(arr)
    # 纸面候选：亮、不艳、离深色内容 2 像素以外。色度上限按页面亮面分布放
    # 宽——暖黄纸本身 chroma 就有 50，写死 35 会让整页一块纸面候选都没有
    # （doc_slate_band 的框选整片带因此退化成普通反解，err 0.03→0.09）；只挡
    # 比纸更艳的彩色内容（蓝色关键字、绿色数字）。
    # 上限取亮面色度的 95 分位再留 8 级、且不低于 48：拍屏蓝灰底代码页上
    # 干净纸面 chroma 实测 45~46（顶角偏蓝处），按“中位 + 8”（≈34）会被
    # 整片挡在候选之外，块里只剩水印笔画和抗锯齿边（它们 chroma 只有 20~30，
    # 反而过线），纸色 B 被拉低 6~8 级 → 投影扣到偏暖的纸色就停手，顶角
    # “0110”淡黄笔画留下一层 5~8 级的黄影（实测掩膜内残黄 >5 的像素占比
    # 28.6% → 5.0%）。彩色内容 chroma 普遍 60 以上、且深色字边 2 像素内
    # 已被排除，48 这条线挡得住。
    bright = known & (luma > 170.0)
    if int(bright.sum()) >= 64:
        cb = chroma[bright]
        ccap = max(48.0, float(np.percentile(cb, 95.0)) + 8.0)
        pale = bright & (chroma < ccap) & ~_grow_mask(luma < 150.0, 2)
    else:
        pale = np.zeros_like(known)
    rows = -(-height // tile)
    cols = -(-width // tile)
    tiles = np.zeros((rows, cols, 3), dtype=np.float32)
    tyel = np.zeros((rows, cols), dtype=np.float32)
    good = np.zeros((rows, cols), dtype=bool)
    near = np.zeros((rows, cols), dtype=bool)
    # 逐行把整行切成 cols×tile 的块：候选计数、贴边判定一次向量化算完，
    # 只有候选够数的块才做中位；每块的 rgb 和黄度合成 (n,4) 只排一次序，
    # 结果与原来逐块两次 np.median 逐位一致（12 MP 上 2.9 秒 → 2.4 秒）。
    padded_w = cols * tile
    for ty in range(rows):
        y0 = ty * tile
        y1 = min(height, y0 + tile)
        hh = y1 - y0
        row_pale = np.zeros((hh, padded_w), dtype=bool)
        row_pale[:, :width] = pale[y0:y1]
        sel3 = row_pale.reshape(hh, cols, tile)
        counts = sel3.sum(axis=(0, 2))
        row_unk = np.zeros((hh, padded_w), dtype=bool)
        row_unk[:, :width] = unknown[y0:y1]
        near[ty] = row_unk.reshape(hh, cols, tile).any(axis=(0, 2))
        ok = counts >= 24
        if not ok.any():
            continue
        good[ty] = ok
        a_row = np.zeros((hh, padded_w, 3), dtype=np.float32)
        a_row[:, :width] = arr[y0:y1]
        # (hh, cols, tile, 3) → (cols, hh*tile, 3)：每块在内存里连续
        a_blk = a_row.reshape(hh, cols, tile, 3).transpose(1, 0, 2, 3).reshape(
            cols, hh * tile, 3)
        y_row = (a_row[..., 0] + a_row[..., 1]) * 0.5 - a_row[..., 2]
        y_blk = y_row.reshape(hh, cols, tile).transpose(1, 0, 2).reshape(
            cols, hh * tile)
        s_blk = sel3.transpose(1, 0, 2).reshape(cols, hh * tile)
        for tx in np.flatnonzero(ok):
            m = s_blk[tx]
            n = int(m.sum())
            vals = np.empty((n, 4), dtype=np.float32)
            vals[:, :3] = a_blk[tx][m]
            vals[:, 3] = y_blk[tx][m]
            # 自己按列取中位：np.median 每块要过 nan 检查 / 轴归一化 / 包装
            # 层，4600 块光开销 0.5 秒；partition 一次排四列，偶数列取中间
            # 两个的平均（与 np.median 同为 float32 运算，逐位一致）
            half = n // 2
            if n % 2:
                vals.partition(half, axis=0)
                med = vals[half]
            else:
                vals.partition((half - 1, half), axis=0)
                med = (vals[half - 1] + vals[half]) * np.float32(0.5)
            tiles[ty, tx] = med[:3]
            tyel[ty, tx] = float(med[3])
    if not good.any():
        return None
    # 7x7 邻域（336px）中位：对线性光照渐变无偏，又能跨过 3 块宽（144px）的笔画
    gv = np.where(good, tyel, np.nan).astype(np.float32)
    pad = np.pad(gv, 3, mode='constant', constant_values=np.nan)
    win = sliding_window_view(pad, (7, 7)).reshape(rows, cols, 49)
    has = np.isfinite(win).any(axis=2)
    base = np.full((rows, cols), np.nan, dtype=np.float32)
    if has.any():
        base[has] = np.nanmedian(win[has], axis=1)
    polluted = good & near & np.isfinite(base) & (tyel > base + 4.5)
    good &= ~polluted
    if not good.any():
        return None
    fill = np.median(tiles[good], axis=0)
    # 污染块用“归一化卷积 + 距离权重”插值（半径 2 块，1/d^2 权重），比逐圈
    # 4 邻域均值更贴纸面渐变：顶边暗角处纸色比下一行暖 4 级，借下一行会偏蓝
    w8 = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            w8.append((dy, dx, 1.0 / (dy * dy + dx * dx)))
    for _ in range(6):
        if good.all():
            break
        acc = np.zeros_like(tiles)
        cnt = np.zeros((rows, cols), dtype=np.float32)
        for dy, dx, w in w8:
            ys = slice(max(0, dy), rows + min(0, dy))
            xs = slice(max(0, dx), cols + min(0, dx))
            yd = slice(max(0, -dy), rows + min(0, -dy))
            xd = slice(max(0, -dx), cols + min(0, -dx))
            g = good[ys, xs]
            acc[yd, xd] += tiles[ys, xs] * (g * w)[..., None]
            cnt[yd, xd] += g * w
        add = ~good & (cnt > 0)
        if not add.any():
            break
        tiles[add] = acc[add] / cnt[add][:, None]
        good |= add
    tiles[~good] = fill
    paper = np.empty((height, width, 3), dtype=np.float32)
    for ty in range(rows):
        y0, y1 = ty * tile, min(height, (ty + 1) * tile)
        # 先把这一行块横向铺成 (width, 3) 的小条，再整块赋值给这一带的
        # 每一行：原来每行 repeat 成 (48, 4128, 3) 再切片，12 MP 上光这一步
        # 要 1 秒多（np.repeat 沿 axis=1 是逐元素循环）；现在只铺 50 KB
        paper[y0:y1] = np.repeat(tiles[ty], tile, axis=0)[:width]
    return paper


def _tile_paper_any(arr: np.ndarray, unknown: np.ndarray, tile: int = 48):
    """分块取“所有已知像素”的中位色当局部背景。

    给 _unblend_band（框选整片色带）用：框里可能是照片（皮肤、牛仔布、天空），
    根本没有“纸面”，不能按 _tile_paper 的亮纸候选筛——实测人像白字框里亮
    像素全是水印本身，按纸面筛会把背景估成白色、方向算错，白字框被误判成
    “整片色带”走投影反解，白字变成橙蓝块（baseline 本来是白字按笔画补）。
    这里保持旧口径：块内已知像素中位，块被盖满时用已知邻居均值补。
    """
    height, width = arr.shape[:2]
    known = ~np.asarray(unknown, dtype=bool)
    if int(known.sum()) < 64:
        return None
    rows = -(-height // tile)
    cols = -(-width // tile)
    tiles = np.zeros((rows, cols, 3), dtype=np.float32)
    good = np.zeros((rows, cols), dtype=bool)
    for ty in range(rows):
        y0, y1 = ty * tile, min(height, (ty + 1) * tile)
        for tx in range(cols):
            x0, x1 = tx * tile, min(width, (tx + 1) * tile)
            sel = known[y0:y1, x0:x1]
            if int(sel.sum()) < 24:
                continue
            tiles[ty, tx] = np.median(arr[y0:y1, x0:x1][sel], axis=0)
            good[ty, tx] = True
    if not good.any():
        return None
    fill = np.median(tiles[good], axis=0)
    while not good.all():
        acc = np.zeros_like(tiles)
        cnt = np.zeros((rows, cols), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, dy), rows + min(0, dy))
            xs = slice(max(0, dx), cols + min(0, dx))
            yd = slice(max(0, -dy), rows + min(0, -dy))
            xd = slice(max(0, -dx), cols + min(0, -dx))
            acc[yd, xd] += tiles[ys, xs] * good[ys, xs][..., None]
            cnt[yd, xd] += good[ys, xs]
        add = ~good & (cnt > 0)
        if not add.any():
            break
        tiles[add] = acc[add] / cnt[add][:, None]
        good |= add
    tiles[~good] = fill
    paper = np.empty((height, width, 3), dtype=np.float32)
    for ty in range(rows):
        y0, y1 = ty * tile, min(height, (ty + 1) * tile)
        # 先把这一行块横向铺成 (width, 3) 的小条，再整块赋值给这一带的
        # 每一行：原来每行 repeat 成 (48, 4128, 3) 再切片，12 MP 上光这一步
        # 要 1 秒多（np.repeat 沿 axis=1 是逐元素循环）；现在只铺 50 KB
        paper[y0:y1] = np.repeat(tiles[ty], tile, axis=0)[:width]
    return paper


def _watermark_ray(arr: np.ndarray, mask: np.ndarray, paper: np.ndarray,
                   tint: str):
    """从掩膜芯部自己估水印方向 I-B̂（水印色在单张图上的实际走向）。

    固定参考色 TINT_REFS 只是“淡黄”的一个先验。拍屏这例真值是
    I-B=(1,-4,-40)、固定参考色减纸面是 (49,33,-39)，夹角 58.7°——按先验
    反解会把 R/G 抬上去、B 扣过头，颜色反而偏。方向是图里量得出来的：拿
    掩膜里黄度最高的那一撮芯部像素，中位 (I-B̂) 就是水印方向。

    只取黄度上四分位，纸面噪点和抗锯齿边（黄度低）不参与，方向不受稀释。
    """
    keep = np.asarray(mask, dtype=bool)
    core = keep & ~_grow_mask(~keep, 2)
    if int(core.sum()) < 50:
        core = keep
    score = _tint_score(arr, tint)
    vals = score[core]
    if vals.size < 50:
        return None
    thr = float(np.percentile(vals, 70.0))
    sel = core & (score >= thr)
    if int(sel.sum()) < 30:
        return None
    return np.median((arr - paper)[sel], axis=0).astype(np.float32)


def _project_light_watermark(rgb: np.ndarray, tint: str, ref=None,
                             mask=None, stats=None) -> np.ndarray:
    """沿水印真实方向逐像素扣色：out = I - ((I-B̂)·d̂)·d̂。

    半透明水印满足 I = (1-α)B + αW，所以 I-B 一定沿着 W-B。只要方向 d 和
    局部纸色 B̂ 是对的，把 (I-B̂) 在 d 上的分量整段扣掉就回到纸色——不需要
    把 α 和 W 分开估。逐像素投影天然按每个像素自己的覆盖率走：弱覆盖像素
    扣得少，不会被一个“区域 α”按满覆盖压暗（实测区域中位 0.33 套到弱像素
    上，纸面被压暗 19 级）；纸面像素的 (I-B̂) 几乎垂直于 d，扣完不动。

    方向估不出来（掩膜太小、黄度全平）、与固定参考色一致（旧路径本来
    就对，实测文档页按投影走解冷会升）或完全对不上（多半是误检）时，
    一律退回旧的反解路径，不会比原来更差。
    """
    if mask is None or not np.asarray(mask, dtype=bool).any():
        return np.array(rgb, dtype=np.uint8, copy=True)
    keep = np.asarray(mask, dtype=bool)
    arr = rgb.astype(np.float32)
    unknown = _grow_mask(keep, 2)
    paper = _tile_paper(arr, unknown)
    if paper is None:
        return undo_light_watermark(rgb, tint=tint, ref=ref, mask=mask)
    paper_med = np.median(paper[keep], axis=0).astype(np.float32)
    base = (np.asarray(ref, dtype=np.float32) if ref is not None
            else np.asarray(TINT_REFS.get(tint, LIGHT_REF), dtype=np.float32))
    fallback = base - paper_med
    ray = _watermark_ray(arr, keep, paper, tint)
    denom = float(np.linalg.norm(ray) * np.linalg.norm(fallback)) \
        if ray is not None else 0.0
    if denom <= 0.0:
        return undo_light_watermark(rgb, tint=tint, ref=ref, mask=mask)
    cos = float(np.dot(ray, fallback) / denom)
    # 方向与先验一致（相差 < 23°）或完全对不上：都退回旧路径。旧路径在
    # “先验本来就是对”的文档页上已经调好（实测 doc 样本按投影走会让解冷
    # 从 0.12 升到 0.21）；只有“先验明显错了、而图里量出来的方向可信”
    # 这一段（拍屏页实测夹角 58.7°）才用投影。
    if cos >= 0.92 or cos < 0.25:
        return undo_light_watermark(rgb, tint=tint, ref=ref, mask=mask)
    if float(np.linalg.norm(ray)) < 8.0:
        return undo_light_watermark(rgb, tint=tint, ref=ref, mask=mask)
    norm = float(np.linalg.norm(ray))
    if norm < 8.0:
        return undo_light_watermark(rgb, tint=tint, ref=ref, mask=mask)
    d = ray / norm
    dev = arr - paper
    raw_proj = np.einsum("ijk,k->ij", dev, d)
    src_luma = np.tensordot(arr, _LUMA_WEIGHTS, axes=([2], [0]))
    # 深色墨迹（正文、代码、表格线）不能按纸面投影扣：它的 (I-B̂) 是墨迹自身
    # 的暗，不是水印。d 常常几乎是 -B（实测 (0.06,-0.08,-0.995)），拿墨迹的
    # 大投影去扣等于往蓝通道里灌 200 多级：绿色数字 (29,85,50) 被扣成
    # (17,100,240)、红色字符串变紫。和 undo_light_watermark 的亮度门对齐：
    # luma<150 的像素不参与投影，改走下面的“墨迹按扩散 α 反解”。
    ink = src_luma < 150.0
    paper_px = keep & ~ink
    # 封顶：局部纸色估错（掩膜外沿、纸色突变）时不让单个像素扣出一大口
    cap = (max(24.0, 1.6 * float(np.percentile(raw_proj[paper_px], 99.0)))
           if bool(paper_px.any()) else 24.0)
    proj = np.clip(raw_proj, 0.0, cap)
    # 黄度下限护栏：暗角/阴影里的像素本身比纸暗，投影会把“暗”当成“黄”扣过头
    # （顶边实测 178,188,187 → 178,191,228，黄度 -4→-43）；局部纸色估得偏暖时
    # 也会这样。扣完的黄度不许低于纸面黄度 → proj ≤ (黄度-纸面黄度)/方向黄度分量。
    yel = (arr[..., 0] + arr[..., 1]) * 0.5 - arr[..., 2]
    pyel = (paper[..., 0] + paper[..., 1]) * 0.5 - paper[..., 2]
    yel_d = float((d[0] + d[1]) * 0.5 - d[2])
    if abs(yel_d) > 0.2:
        proj = np.minimum(proj, np.maximum(0.0, (yel - pyel) / yel_d))
    proj[~unknown | ink] = 0.0
    # 方向门：黄色水印只会把 R、G 相对纸面抬高（不会“更绿”）。彩色文字
    # （绿色数字、红色字符串）的抗锯齿边比纸面更绿也更暗，它们被检测掩膜
    # 沾到时会顺着 -B 方向被灌蓝（实测绿色数字边缘 (123,175,156)→蓝 240）。
    proj[dev[..., 0] < dev[..., 1] - 8.0] = 0.0
    out = arr - proj[..., None] * d
    np.clip(out, 0, 255, out=out)
    # 护栏：别把像素扣得比原图暗太多（纸色/方向估偏时）
    fixed_luma = np.tensordot(out, _LUMA_WEIGHTS, axes=([2], [0]))
    too_dark = (proj > 0) & (fixed_luma < src_luma - 40.0)
    out[too_dark] = arr[too_dark]
    # 二次抑制：投影只扣掉沿 d 的分量，纸面上残留的正交偏黄仍会留下淡淡字影
    # （拍屏页实测 30% 原本偏黄的笔画像素解完仍比局部纸色黄 6~10 级）。只动
    # 离纸色很近的亮纸像素（|out-纸色|<24：彩色代码字、文字抗锯齿边离纸色
    # 几十级，一概不碰，也不碰字边 1 像素内），把高出纸面黄度的部分再沿 d
    # 压回去；封顶 14 级、留 1 级余量，不把纸扣冷。
    if abs(yel_d) > 0.2:
        out_yel = (out[..., 0] + out[..., 1]) * 0.5 - out[..., 2]
        excess = out_yel - pyel - 1.0
        # “三通道离纸色都不到 24”：逐通道比较再与起来，不先拼出整张
        # |out-paper| 再跨通道归约——那条路要分配 150 MB 临时图、跳着读
        # 三个通道，12 MP 上一步就要 1.5 秒（现在 0.06 秒）。
        close = np.abs(out[..., 0] - paper[..., 0]) < 24.0
        close &= np.abs(out[..., 1] - paper[..., 1]) < 24.0
        close &= np.abs(out[..., 2] - paper[..., 2]) < 24.0
        extra_sel = (unknown & ~ink & ~too_dark & (src_luma > 160.0)
                     & close & (excess > 0.0) & ~_grow_mask(ink, 1))
        if extra_sel.any():
            extra = np.where(extra_sel,
                             np.clip(excess / yel_d, 0.0, 14.0), 0.0)
            out = out - extra[..., None] * d
            np.clip(out, 0, 255, out=out)
        # 页面级淡黄残留：投影只作用在掩膜外扩 2px 内，水印的大块淡笔画（拍屏
        # 页上实测有一个直径 300px 的淡黄圆环，真值斜带之外、用户截图里同样
        # 看得见）在掩膜外整片留着。只动“平滑亮纸面”（亮 >185、色度正常、
        # 离深色内容 4px 以外、局部标准差 <2.2——彩色关键字、文字抗锯齿边全
        # 被挡在外面），量它比局部纸面黄多少，半径 3 平滑后仍 >3 级的沿同一
        # 条水印方向压回纸面黄度（封顶 16、留 0.8 级余量，不把纸扣冷）。
        base_y = _local_paper_yellow(rgb, keep) * 0.5
        chroma = stats[1] if stats is not None else _luma_chroma(rgb)[1]
        bright = src_luma > 185.0
        if int(bright.sum()) >= 64:
            ccap = max(35.0, float(np.median(chroma[bright])) + 8.0)
            pale2 = (bright & (chroma < ccap) & (rgb[..., 1] >= 120)
                     & ~_grow_mask(src_luma < 185.0, 4)
                     & (_local_std(src_luma, 4) < 2.2))
            if int(pale2.sum()) >= 100:
                y_out = (out[..., 0] + out[..., 1]) * 0.5 - out[..., 2]
                ex_map = y_out - base_y
                ex_s = _box_blur_known(
                    ex_map, np.ones(ex_map.shape, dtype=bool), 3)[0][..., 0]
                sel2 = pale2 & (ex_s > 3.0)
                if int(sel2.sum()) >= 100:
                    ramp = np.clip((ex_s - 3.0) / 2.0, 0.0, 1.0)
                    rem = np.where(sel2, ramp * np.maximum(ex_s - 0.8, 0.0),
                                   0.0)
                    extra2 = np.clip(rem / yel_d, 0.0, 16.0)
                    out = out - extra2[..., None] * d
                    np.clip(out, 0, 255, out=out)
    # 墨迹上的水印：I = (1-α)B_ink + αW 在墨迹上同样成立，只是 B_ink 是墨
    # 色不是纸色，没法逐像素解。α 是水印自身的透明度（同一笔处处相同），
    # 从周围“离墨迹 2 像素以外”的纸面水印像素扩散过来，再按 (I-αW)/(1-α)
    # 反解——墨迹颜色按原比例恢复，不发蓝、不发紫。只从离墨迹远一点的纸面
    # 取 α：紧贴彩色字的那一圈抗锯齿常被误检成水印，拿它会把没被水印压到
    # 的字也压黑（实测绿色数字被压到 (5,79,27)）。
    ink_hit = ink & unknown
    if ink_hit.any():
        near_ink = _grow_mask(ink, 2)
        # 与纸色的距离：逐通道算，不再用 np.linalg.norm(..., axis=2) 跨通道
        # 归约（12 MP 上那一步 0.55 秒，现在 0.04 秒）。
        s0 = paper[..., 0] - float(base[0])
        s1 = paper[..., 1] - float(base[1])
        s2 = paper[..., 2] - float(base[2])
        scale = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
        alpha = np.where(keep & ~near_ink & unknown,
                         np.clip(raw_proj, 0.0, cap)
                         / np.maximum(scale, 8.0), 0.0)
        known = alpha > 0.0
        if known.any():
            a_fill, cnt = _box_blur_known(alpha.astype(np.float32),
                                          known, 6)
            a_fill = np.asarray(a_fill, dtype=np.float32)[..., 0]
            cnt = np.asarray(cnt).reshape(a_fill.shape)
            wref = np.asarray(base, dtype=np.float32)
            a_ink = np.where(ink_hit & (cnt > 0),
                             np.clip(a_fill, 0.0, 0.6), 0.0)
            # 色域上限：反解后任何通道不能为负 → α ≤ min_c(I_c / W_c)
            w0 = max(float(wref[0]), 1.0)
            w1 = max(float(wref[1]), 1.0)
            w2 = max(float(wref[2]), 1.0)
            cap_a = np.minimum(np.minimum(arr[..., 0] / w0, arr[..., 1] / w1),
                               arr[..., 2] / w2)
            a_ink = np.minimum(a_ink, cap_a * 0.85)
            a_ink[a_ink < 0.03] = 0.0
            use = a_ink > 0.0
            if use.any():
                denom = np.maximum(1.0 - a_ink, 0.05)[..., None]
                rec = (arr - a_ink[..., None] * wref) / denom
                out = np.where(use[..., None], np.clip(rec, 0, 255), out)
    return out.astype(np.uint8)


def _box_blur_known(arr: np.ndarray, known: np.ndarray, radius: int):
    """只对已知像素做归一化盒滤波（积分图实现），得到“周围背景”。

    性能要点（12 MP 上一次调用原来要 0.9~1.1 秒）：
    - 直接乘进带边界的零缓冲区，省掉 astype / 乘 / pad 三次全图拷贝；
    - 累加和原地做（out=自己），不再额外分配两张 150 MB 的临时图；
    - 四角相减只分配一张结果图，其余原地加减；
    - known 全是 True 时（局部标准差、整图平滑）窗口计数就是行列窗口长度
      的乘积，直接算出来，省掉整整一遍积分图——这是最常走的那条路。
    数值与旧实现逐位一致（同为 float32 累加顺序、同一套四角切片）。
    """
    if arr.ndim == 2:
        arr = arr[..., None]
    height, width = known.shape
    pad = radius + 1
    shape = (height + 2 * pad, width + 2 * pad)
    weighted = np.zeros(shape + (arr.shape[2],), dtype=np.float32)
    np.multiply(np.asarray(arr, dtype=np.float32), known[..., None],
                out=weighted[pad:pad + height, pad:pad + width])
    weighted.cumsum(0, out=weighted)
    weighted.cumsum(1, out=weighted)
    span = 2 * radius + 2

    # 窗口是连续的：用切片取四个角，不要用 fancy 索引（
    # total[y1][:, x1] 会先把整行块拷一遍，12 MP 上四个角就是四次全图拷贝，
    # 原实现光这一步要 8 秒）。pad = radius + 1，所以左上从 0 开始、
    # 右下从 2·radius+2 开始，四个切片直接相减即可。
    def rect(total):
        out = (total[span:span + height, span:span + width]
               - total[:height, span:span + width])
        out -= total[span:span + height, :width]
        out += total[:height, :width]
        return out

    acc = rect(weighted)
    if known.dtype == bool and known.all():
        # 窗口实际覆盖原图行 y-r .. y+r+1（四角切片取的是累加和的闭区间
        # 差，跨度 span=2r+2），列同理；这里按同一口径算窗口长度
        ys = np.arange(height)
        xs = np.arange(width)
        row = (np.minimum(height, ys + radius + 2)
               - np.maximum(0, ys - radius)).astype(np.float32)
        col = (np.minimum(width, xs + radius + 2)
               - np.maximum(0, xs - radius)).astype(np.float32)
        cnt = row[:, None] * col[None, :]
    else:
        counts = np.zeros(shape, dtype=np.float32)
        counts[pad:pad + height, pad:pad + width] = known
        counts.cumsum(0, out=counts)
        counts.cumsum(1, out=counts)
        cnt = rect(counts)
    np.divide(acc, np.maximum(cnt, 1e-6)[..., None], out=acc)
    return acc, cnt


def _upsample2(small: np.ndarray, shape) -> np.ndarray:
    """最近邻放大两倍并裁到原尺寸（只用于“周围背景”这种平滑量）。"""
    big = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    return big[:shape[0], :shape[1]]


def _local_std(gray: np.ndarray, radius: int = 6) -> np.ndarray:
    """局部标准差（判“这块是不是平坦”用）。

    大图上降到 1/2 分辨率、半径同步减半：它只用来看“纹理多不多”，粗一倍
    不影响门限，却能省掉 3/4 的积分图开销（12 MP 上两次累加和约 1 秒）。
    """
    step = 2 if gray.size > 4_000_000 else 1
    small = gray[::step, ::step] if step > 1 else gray
    r = max(2, int(round(radius / step)))
    known = np.ones(small.shape, dtype=bool)
    mean = _box_blur_known(small, known, r)[0][..., 0]
    mean2 = _box_blur_known(small * small, known, r)[0][..., 0]
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    if step == 1:
        return std
    std = np.repeat(np.repeat(std, step, axis=0), step, axis=1)
    return std[:gray.shape[0], :gray.shape[1]]


def _flatten_background(fixed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """把水印所在处的“平坦背景”重新铺平。

    反解能去掉颜色，但会把纸上那层薄薄的阴影（水印遮过的位置）留下一点
    亮度差，在浅灰渐变背景上一眼看得出。这里只对“非常平坦 + 附近完全没
    有深色内容 + 本身很亮”的像素，用周围未受水印影响的像素估出背景填回；
    表头、正文、表格线所在的位置一概不碰，宁可少填不弄花。
    """
    grow = _grow_mask(mask, 2)
    if not grow.any():
        return fixed
    known = ~grow
    luma = fixed.mean(axis=2, dtype=np.float32)
    # “周围背景”本来就要平滑，降到 1/2 分辨率算（半径同步减半）再放大回来，
    # 12 MP 上两次三通道积分图从 4.5 秒降到 1.2 秒，肉眼看不出差别。
    step = 2 if luma.size > 4_000_000 else 1
    if step > 1:
        background, count = _box_blur_known(
            fixed[::step, ::step], known[::step, ::step], 6)
        background = _upsample2(background, fixed.shape[:2])
        # 半分辨率上抽样的 known 与全分辨率不是一一对应的：某个位置周围
        # 其实有已知像素，它的抽样格却可能整格都是“未知”。计数为 0 的格子
        # 拿到的是积分图的 0，铺上去就是纯黑——所以计数也要一起放大回来。
        count = _upsample2(count, fixed.shape[:2])
    else:
        background, count = _box_blur_known(fixed, known, 12)
    std = _local_std(luma, 6)
    # count == 0 表示窗口里一个已知像素都没有（周围一整圈都是掩膜），
    # 这时盒滤波拿到的是积分图的 0，铺上去就是一片黑——“打黑出横杠”的
    # 根源之一，直接不填。
    flat = ((std < 0.8) & ~_near_dark(grow, luma, 10) & (luma > 195) & grow
            & (count > 0))
    out = fixed.astype(np.float32)
    out[flat] = background[flat]
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def _deyellow_text(fixed: np.ndarray, source: np.ndarray, mask: np.ndarray,
                   stats=None, radius: int = 4) -> np.ndarray:
    """压在文字上的笔画：只中和“偏黄量”，亮度一点都不动。

    掩膜里那批深色像素（代码文字、表格线）一直没被反解：按区域 α 扣除时，
    α 是在纸面上估的，字上的真实 α 小得多，硬拿纸面的 α 去反解会把字压黑
    （实测 109→50，同页未覆盖文字是 115）——看着比黄还糟。

    用户对字上那层黄的观感只需要“颜色回去”：保持亮度 L 不变，沿“R、G 降，
    B 升”的中和方向扣掉偏黄量，扣到本地未覆盖文字的水平为止。色度 > 35 的
    像素（蓝色关键字、绿色数字、红色字符串）不碰，只动中性文字。
    """
    if mask is None or not mask.any():
        return fixed
    luma, chroma = stats if stats is not None else _luma_chroma(source)
    arr = source.astype(np.float32)
    yellow = (arr[..., 0] + arr[..., 1]) * 0.5 - arr[..., 2]
    dark = luma < 140.0
    far = dark & ~_grow_mask(mask, 24)
    if not far.any():
        return fixed
    base = float(np.median(yellow[far]))          # 本页未覆盖文字的偏黄量
    over = np.clip(yellow - base, 0.0, 30.0)
    sel = _grow_mask(mask, radius) & dark & (chroma < 35) & (over > 6.0)
    if not sel.any():
        return fixed
    # 保亮度方向解：dR = dG = -p、dB = q，p + q = k（黄度降 k）、
    # -0.886p + 0.114q = 0（亮度不变）→ q = 7.77p
    p = over / 8.77
    out = fixed.astype(np.float32).copy()
    out[sel, 0] = arr[sel, 0] - p[sel]
    out[sel, 1] = arr[sel, 1] - p[sel]
    out[sel, 2] = arr[sel, 2] + 7.77 * p[sel]
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 框内反解（照片水印）
# 半透明浅色水印压在照片上时，全图反解有两个死结：一是背景不再是白纸，
# 全局门限（亮度>140、色度<45）抓不到压在深色草地/肤色上的黄字；二是照片
# 护栏为保皮肤、汗光、天空直接放过整张图。所以改成“框内”做：框由用户拖、
# 或由下面的网格检测给出；框内用框外一圈的中位色当地背景，逐像素按“偏离
# 背景朝水印色方向的投影”估 α 再反解，框外一个像素不动。
#
# 投影分两路：全投影 (I-B)·(W-B)/|W-B|，像素 I=(1-α)B+αW 时正好等于
# α·|W-B|（反解用）；色度投影是去掉亮度分量后再算，用来认——亮度渐变
# （比如天空由亮到暗）会让全投影误报，色度投影对它免疫；反过来，全投影
# 的符号还能挡掉“变暗的树叶”这类反向偏离。

# 框内反解的候选色系：标准四色 + 深黄。品牌黄水印比表里的浅黄深得多
# （如 (255,226,130)），只用标准色投票时暖墙上的深黄只能检出几十像素、
# 直接被数量门拒掉；多一个候选，投票自己会选更贴近的那支。
BOX_TINT_REFS = {
    "黄": (252, 248, 196),
    "深黄": (255, 226, 130),
    "蓝": (196, 236, 252),
    "粉": (252, 214, 238),
    "绿": (214, 250, 214),
}


def _box_ring_mask(shape, y0, y1, x0, x1, pad):
    """框外一圈的布尔掩膜（供估计局部背景用）。"""
    height, width = shape
    ring = np.zeros((height, width), dtype=bool)
    ry0 = max(0, y0 - pad)
    ry1 = min(height, y1 + pad)
    rx0 = max(0, x0 - pad)
    rx1 = min(width, x1 + pad)
    ring[ry0:ry1, rx0:rx1] = True
    ring[y0:y1, x0:x1] = False
    return ring


def _local_background(arr, ring):
    """环内像素逐通道中位数（抗离群：环里混进一点文字/树叶不影响中位）。"""
    if not ring.any():
        return None
    vals = arr[ring]
    if vals.shape[0] < 20:
        return None
    return np.median(vals, axis=0).astype(np.float32)


def _blur3(arr):
    """3×3 均值模糊（edge padding）：算投影前先压一遍纹理噪声。

    水印笔画是低频大结构，模糊不伤它；草叶、噪点是高频，模糊后投影的
    噪声能降到三分之一，阈值才立得住。
    """
    if arr.ndim == 2:
        arr = arr[..., None]
    pad = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = (pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
           + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
           + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]) / 9.0
    return out


def _blur_f(arr2d, radius):
    """2D 浮点数组的大半径均值模糊（积分图实现，边缘按有效窗口平均）。

    用来给投影去趋势：亮度渐变是低频，模糊后就是它自己，相减归零；
    水印笔画是紧凑的高频结构，模糊后只剩一小部分，相减后还留大半。
    （PIL 的 BoxBlur 不支持 F 模式，所以这里手写积分图。）
    内存：float64 积分图，12MP 图上单格约 50MB，4 色循环峰值约 100MB
    临时内存；框很大时留意。
    """
    if radius <= 0:
        return np.asarray(arr2d, dtype=np.float32)
    a = np.asarray(arr2d, dtype=np.float64)
    h, w = a.shape
    r = int(radius)
    # 积分图直接建在四周留 r 行/列零边界的缓冲区里，窗口四角全是切片：
    # 原来用花式索引 ii[y1+1][:, x1+1]，按行索引会先拷一张 h×w 的
    # float64 整表，四次索引四张拷贝，九格检测 91 次调用光这一步 2 秒。
    # 零边界与原来的边界截断（y0=clip(y-r,0,h-1)）逐像素等价，仍是同一
    # 顺序的 float64 累加，结果逐位一致。
    ii = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float64)
    ii[r + 1:r + 1 + h, r + 1:r + 1 + w] = a
    ii.cumsum(0, out=ii)
    ii.cumsum(1, out=ii)
    span = 2 * r + 1
    s = ii[span:span + h, span:span + w] - ii[:h, span:span + w]
    s -= ii[span:span + h, :w]
    s += ii[:h, :w]
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h - 1)
    y1 = np.clip(ys + r, 0, h - 1)
    x0 = np.clip(xs - r, 0, w - 1)
    x1 = np.clip(xs + r, 0, w - 1)
    cnt = (y1 - y0 + 1)[:, None] * (x1 - x0 + 1)[None, :]
    return (s / cnt).astype(np.float32)


def _projections(arr, bg, ref):
    """逐像素算两路投影，返回 (全投影, 色度投影)。

    全投影 = (I-B)·(W-B)/|W-B|；色度投影是去掉亮度分量后再算，亮度渐变
    投出来是 0。

    按通道手写点积：`(dev * w).sum(axis=2)` 的归约轴只有 3，numpy 走的是
    逐像素内循环，1200×1600 上一对投影要 44 ms；拆成 r*w0+g*w1+b*w2 后
    9 ms（九格检测 180 次调用省 6 秒多）。数值逐位一致：同为 float32、
    同为从左到右相加，均值同样按 (r+g+b)/3 算。
    """
    w = np.asarray(ref, dtype=np.float32) - bg
    norm = float(np.sqrt(np.dot(w, w)))
    if norm < 1.0:
        shape = arr.shape[:2]
        return (np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32))
    r = arr[..., 0] - bg[0]
    g = arr[..., 1] - bg[1]
    b = arr[..., 2] - bg[2]
    full = (r * w[0] + g * w[1] + b * w[2]) / norm
    wc = w - w.mean()
    norm_c = float(np.sqrt(np.dot(wc, wc)))
    if norm_c < 1.0:
        return full, np.zeros(arr.shape[:2], dtype=np.float32)
    m = (r + g + b) / np.float32(3.0)
    chroma = ((r - m) * wc[0] + (g - m) * wc[1] + (b - m) * wc[2]) / norm_c
    return full, chroma


@dataclass
class LightDetection:
    """一处浅色水印的检测结果：检测器只吐这个，重建只认这个。

    box 是归一化框；tint 是赢的色系（"" 表示没认出）；mask 全图尺寸
    （只有框内可能为真）；score 是检出强度——框内检出像素的中位去趋势
    投影除以阈值，>1 才过线，越大越笃定；source 说明框从哪来
    （"box" 用户框选 / "grid" 一键抠网格 / "doc" 文档全局）；
    rejected 是拒认原因（"" 表示没拒；只有“平铺水印占比超 70%”才会拒，
    其余情况没认出就是没认出，不算拒）；bg 是这次检测用的背景色（RGB
    三元组 float，None 表示没检出）——反解直接用它，不再重算环背景。
    """

    box: tuple
    tint: str = ""
    mask: np.ndarray = field(default=None, repr=False)
    score: float = 0.0
    source: str = "box"
    rejected: str = ""
    bg: tuple = None

    @property
    def found(self) -> bool:
        return bool(self.tint) and self.mask is not None and bool(self.mask.any())


@dataclass
class LightStatus:
    """一张图的处理结论：只报结果，不报过程。

        status：clean（水印已清，纹理保留）；partial（反解没解干净，不得不
    整块补图，纹理被重建）；unchanged（没找到水印）；rejected（平铺水印或
    框过大，明确不处理）。detail 是一句人话。

    status 说的是**水印结论**，不是“这张图的像素有没有变”：屏摄页的水波纹
    是前置处理，压掉它可能改动七成画面（整幅条纹都要重建），但只要没找到
    水印仍报 unchanged，并在 detail 里写明“屏摄水波纹已陷波（N 组频率），
    未找到水印”。要判断图有没有被改，比较数组，不要看 status。
    """

    status: str  # "clean" | "partial" | "unchanged" | "rejected"
    detail: str = ""
    # partial 时剩下的可见黄斑（归一化 x0, y0, x1, y1）：界面直接预填成框，
    # 用户再点一次「一键去水印」就只动这些框——全局路径解不动压在字上的笔画。
    boxes: list = field(default_factory=list)


def detect_light_in_box(rgb, box, tint=None, source="box", sens=0.0,
                        radius_div=None):
    """框内局部检测浅色水印，返回 LightDetection。

    背景取框外一圈中位色，色调在框内投票，阈值按框内投影分布自定——
    压在深色草地/肤色上的黄字也能被认出来，全图投“蓝”的蓝天照片不再
    把黄水印带跑。认不出（占比太小）时 tint 为 ""、mask 全假；
    占比超过七成（多半是整块底色被当成水印，比如一整片黄沙滩）时
    rejected 记“平铺水印”，同样不认。

    两遍：第一遍用框外环背景投票；检出后，用掩膜外一圈（膨胀 10px
    减掉掩膜本身）重估背景，再投一次色系。格子大、背景有渐变时环中
    位色会偏（sky 蓝的格子环中位色比文字处真实背景 R 低 16），偏了的
    偏差近乎无色，色度符号门会把真水印误杀（蓝压蓝天被投成“绿”）。
    掩膜紧贴的邻域才是文字处真正的背景，第二遍的色系和背景都以它
    为准。邻域像素太少（<100）时不重投，留第一遍的结果。
    第二遍没检出时也留第一遍——新背景只影响这一格的判断，不降级。

    只对「框 + 外扩一圈」这一块做浮点运算：以前是整图 astype(float32)
    再在全图尺寸上算环掩膜、模糊、膨胀，12 MP 照片光这一句就是 144 MB
    分配，九格网格要重复九次。框外的像素除了当背景环不参与任何判断，
    裁出来是纯内存/时间收益，判定过程逐像素不变（返回的掩膜仍是全图尺寸）。
    """
    height, width = rgb.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return LightDetection(box, source=source)
    pad = max(8, int(min(y1 - y0, x1 - x0) * 0.25))
    cy0, cx0 = max(0, y0 - pad), max(0, x0 - pad)
    cy1, cx1 = min(height, y1 + pad), min(width, x1 + pad)
    arr = rgb[cy0:cy1, cx0:cx1].astype(np.float32)
    ch, cw = arr.shape[:2]
    by0, bx0, by1, bx1 = y0 - cy0, x0 - cx0, y1 - cy0, x1 - cx0
    ring = _box_ring_mask((ch, cw), by0, by1, bx0, bx1, pad)
    bg = _local_background(arr, ring)
    if bg is None:
        # 框贴边、圈外没像素：退回框的最外一圈当背景
        edge = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        edge[0, :] = edge[-1, :] = True
        edge[:, 0] = edge[:, -1] = True
        bg = np.median(arr[by0:by1, bx0:bx1][edge], axis=0).astype(np.float32)

    def run(bg):
        """用给定背景投一次色系，返回 (色系, 裁剪区掩膜, 分数, 拒绝原因, bg)。

        掩膜是裁剪区（框 + 环）尺寸的布尔图，只有框内可能为真——第二遍
        要在框外一圈取邻域像素，所以不能只留框内的那一小块。
        """
        crop = _blur3(arr[by0:by1, bx0:bx1])
        # 默认按笔画尺度（短边 1/8）。radius_div 给整片区域用：拍屏页的
        # 水印是一条 64px 宽的实心带，框高 505 时 1/8 只有 63，和带同宽——
        # 带芯被当成低频背景减光，种子掩膜的中位投影只剩 1.0（全是噪声）；
        # 放到 1/3（168）后是 16.1，掩膜才真的落在带上。但细笔画水印
        # （2~3px）被 3 倍半径一减就没了（实测四个用户框用例直接检不出），
        # 所以不按来源改默认值，只给 _unblend_band 里的粗尺度那一递用。
        div = 8 if radius_div is None else max(1, int(radius_div))
        radius = max(8, min(crop.shape[:2]) // div)
        names = (tint,) if tint else tuple(BOX_TINT_REFS)
        best_name, best_count, best_score = "", 0, 0.0
        cands = []
        best_mask = np.zeros((ch, cw), dtype=bool)
        for name in names:
            ref = BOX_TINT_REFS[name]
            full, chroma = _projections(crop, bg, ref)
            # 判据 = 去趋势后的全投影：亮度渐变（天空、墙面）被模糊吃掉，
            # 只剩紧凑的水印笔画；再加色度投影 >0 的符号门，挡掉亮绿草叶
            # 这类“只亮不带黄色调”的偏离（暖墙上的黄水印色度信号本来就弱，
            # 只看色度强度会漏，所以色度只作符号门，不作阈值）。
            score = full - _blur_f(full, radius)
            # 灵敏度旋钮：门限整体往下推（0 原样，1 推 45%），给“保守/激进”
            # 一个可调档。合成薄笔画确实要降门限才回得来（细尺度去趋势在
            # 基准上零收益、还把屏摄图检出弄没了，所以不做）；降太多会吃掉
            # 照片护栏，所以默认 0。
            limit = (_robust_threshold(score, floor=5.0, cap=12.0)
                     * (1.0 - 0.45 * float(np.clip(sens, 0.0, 1.0))))
            # α 门：只有半透明（α≤0.75）才配反解。白字徽标这类不透明的
            # （α≈1）投影也很大，但底下什么都没剩、反解不出东西，只能整块补；
            # 逐像素筛，混在一个框里的白字和水印能各走各的路。α 用没模糊过的
            # 原图算：模糊会把笔画边的 α 稀释到 0.5 左右，白字轮廓就漏网了。
            local = (score > limit) & (chroma > 0.0)
            if local.any():
                # 只对过线像素算没模糊过的全投影（α 门）：原来整框再跑一遍
                # _projections（连色度投影一起算），九格检测多花 0.6 秒。
                # 口径与原式逐位一致：_projections 返回的全投影已经除过一次
                # norm，这里按原样再除 max(norm, 1) 后才和 0.75 比（norm<1 时
                # _projections 给全零、门恒过，这里同样跳过）。
                wref = np.asarray(ref, dtype=np.float32) - bg
                norm = float(np.sqrt(np.dot(wref, wref)))
                if norm >= 1.0:
                    sub_raw = arr[by0:by1, bx0:bx1][local]
                    raw = ((sub_raw[:, 0] - bg[0]) * wref[0]
                           + (sub_raw[:, 1] - bg[1]) * wref[1]
                           + (sub_raw[:, 2] - bg[2]) * wref[2]) / norm
                    local[local] = (raw / norm <= 0.75)
            count = int(local.sum())
            dev = 0.0
            # 偏离幅度门（逐色系）：这个色系的掩膜相对背景的中位偏离太小，
            # 说明它只是底色本身的波动，不是真水印——不让它参与赢家投票。
            # 否则一个假阳性色系会靠数量赢过真水印，再在事后把整格判死
            # （第四批实测：小格子里的整掩膜中位偏离——假阳性底色只有
            # 个位数，真水印 47~119；那是小格口径，不是本框的量法）。
            # 门限 15→8（第十一批）：用户真图大框上极淡黄水印的最强信号
            # 像素偏离只有 10.2（α 很低、颜色贴近底色），15 会把它连同底色
            # 一起拦掉；降到 8 后黄（10.2）能过，矩阵 24 格仍 0 不合格、
            # 远角损伤 0.00，未见误伤。黄与绿（10.3）的胜负只差约 1% 像素，
            # 仍偏脆弱，留待后续观察。
            if count:
                # 偏离门改看信号最强的像素：掩膜常混进大量底色渐变像素，
                # 整掩膜中位被底色拉走（实测黄掩膜 27.8 万像素、中位偏离
                # 仅 6.4）；真水印只占其中一小撮笔画。取 score 最高的前
                # 10%（至少 100 像素）算中位色，再判偏离与亮度。
                sub_scores = score[local]
                sub = arr[by0:by1, bx0:bx1][local]
                k = max(100, count // 10)
                if count > k:
                    idx = np.argpartition(sub_scores, -k)[-k:]
                    sub = sub[idx]
                med = np.median(sub, axis=0)
                dev = float(np.max(np.abs(med - bg)))
                if dev < 8.0:
                    continue
                # 亮度门（逐色系）：掩膜中位亮度比背景暗太多，说明是深色
                # 文字/内容，不是浅色水印。实测：真实裁块的深色 SQL 文字
                # 亮度下降约 45~144，淡黄水印只降 9~17，矩阵 24 格水印全是
                # 更亮（下降为负）；门限 30 介于两者之间。
                bg_luma = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                med_luma = 0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2]
                if bg_luma - med_luma > 30.0:
                    continue
                # 掩膜上限门（逐色系）：单个色系掩膜占框超 30%，说明它是底色
                # 渐变、不是水印——不让它参与赢家投票。否则蓝灰底会靠数量压过
                # 真水印（实测：用户真图框里蓝掩膜占框 34.6%，黄水印只有几万像素）。
                if count > (y1 - y0) * (x1 - x0) * 0.30:
                    continue
            cands.append((name, count, dev, local,
                          float(np.median(score[local])) / limit
                          if count else 0.0))
        if not cands:
            return "", None, 0.0, "", bg
        # 两段式投票：先按像素数选（历史标定就是它），只有计数冠军的信号
        # 太弱时才改按 强度 × 数量。拍屏页的底色噪声就属于后者：粉最强
        # 10% 只偏离 9，却靠 34,726px 压过偏离 53 的黄（27,900px），按粉
        # 反解 left15 只从 0.692 掉到 0.680，看着像“已处理”。反过来，只
        # 要计数冠军的偏离还像个水印（≥12），就照旧按数量——全局改成质量
        # 投票实测会把薄笔画用例的色系投到蓝/绿上。拍屏页的粉是 9、真水印
        # 黄是 53；合成薄笔画的计数冠军是 13（仍算有信号，不该被改掉）。
        win = max(cands, key=lambda c: c[1])
        if win[2] < 12.0:
            win = max(cands, key=lambda c: c[1] * c[2])
        best_name, best_count, _dev, local, best_score = win
        best_mask[:] = False
        best_mask[by0:by1, bx0:bx1] = local
        # 占比太小不算水印（框内至少千分之一且 ≥100 像素）；占比超过七成
        # 多半是整块底色被当成水印（比如一整片黄沙滩），也不认、且明确拒。
        # 注：去趋势会把均匀填充吃掉，均匀色块的掩膜到不了七成，这条目前
        # 几乎触发不了，作安全网保留。
        total = (y1 - y0) * (x1 - x0)
        if best_count < max(100, total // 1000):
            return "", None, 0.0, "", bg
        if best_count > total * 0.7:
            return ("", None, 0.0, "平铺水印（占比超 70%），不处理", bg)
        return best_name, best_mask, best_score, "", bg

    def wrap(name, mask, score, bg):
        """把裁剪区掩膜嵌回全图尺寸，产出 LightDetection。"""
        full = np.zeros((height, width), dtype=bool)
        full[cy0:cy1, cx0:cx1] = mask
        return LightDetection(box, tint=name, mask=full, score=score,
                              source=source, bg=tuple(float(v) for v in bg))

    name1, mask1, score1, rejected1, bg1 = run(bg)
    if rejected1:
        return LightDetection(box, source=source,
                              bg=tuple(float(v) for v in bg1),
                              rejected=rejected1)
    if not name1:
        return LightDetection(box, source=source,
                              bg=tuple(float(v) for v in bg1))
    # 第二遍：掩膜外一圈重估背景，再投一次色系。_grow_mask 是出界不卷回
    # 的方形膨胀，中位数扛得住邻域里混进的几个离群像素。
    nb = _grow_mask(mask1, 10) & ~mask1
    if int(nb.sum()) < 100:
        return wrap(name1, mask1, score1, bg1)
    bg2 = np.median(arr[nb], axis=0).astype(np.float32)
    if float(np.max(np.abs(bg2 - bg1))) <= 5.0:
        # 背景几乎没动：环背景本来就准，换背景只会让 α 估计多一点
        # 波动（紧框在 sky 上实测差 1~2 个点），不重投，留第一遍。
        # 格子的大偏差（R 差 16）照修——阈值 5 介于两者之间。
        return wrap(name1, mask1, score1, bg1)
    name2, mask2, score2, _, bg2b = run(bg2)
    if name2:
        return wrap(name2, mask2, score2, bg2b)
    return wrap(name1, mask1, score1, bg1)


def _estimate_box_ref(arr, det, fixed_ref):
    """从检出掩膜估计水印参考色：方向取实测色，幅度取写死表。

    写死色是“标准”水印色，真水印往往比它淡得多（拍屏幕照片的黄水印
    中位色 (194,206,182)，写死的“深黄”是 (255,226,130)，R 高出 60，
    反解时 R 会被多减、掩膜区越解越暗）。直接拿中位色当参考色也不行：
    它是水印和背景的混合色，幅度太小，α 被高估、框误差反而变差
    （矩阵实测 3~10 倍）。折中：方向（色相）信实测色，幅度
    （|W-B|）信写死表——α 标定不变，R 不再多减。护栏：中位偏离太小
    或方向与写死色相反时返回 None（调用方退回写死表）。
    方向取法分两档：整掩膜中位偏离 >= 15 时用它（掩膜干净、中位
    就是水印色，最准）；偏离 < 15 时掩膜里混进大量底色像素、中位
    被底色拉走（用户真图黄掩膜 39.5 万像素、中位与背景只差 (7,4,-1)，
    估出的参考色贴近底色、反解残留 38%），改取偏离背景最大的前 10%
    （至少 100 像素）的中位色——那才是水印笔画本身。
    注：这里的 15 只是“中位色是否可信”的干净掩膜线，与检测偏离门
    （现为 8）用途不同，数值相同纯属巧合，改一处时别误改另一处。
    """
    if det.mask is None or not det.mask.any() or det.bg is None:
        return None
    bg = np.asarray(det.bg, dtype=np.float32)
    sub = np.asarray(arr, dtype=np.float32)[det.mask]
    med = np.median(sub, axis=0)
    if float(np.max(np.abs(med - bg))) < 15.0:
        dev = np.max(np.abs(sub - bg), axis=1)
        k = max(100, len(sub) // 10)
        if len(sub) > k:
            sub = sub[np.argpartition(dev, -k)[-k:]]
        med = np.median(sub, axis=0)
    d = med - bg
    n = float(np.sqrt(np.dot(d, d)))
    wv = np.asarray(fixed_ref, dtype=np.float32) - bg
    m = float(np.sqrt(np.dot(wv, wv)))
    if n < 1.0 or m < 1.0:
        return None
    if float(np.dot(d, wv)) / (n * m) < 0.0:
        return None
    est = bg + d / n * m
    return tuple(float(v) for v in np.clip(est, 0, 255))


def _band_amplitudes(proj, paper, arr, d, mask, unknown, bg_y, bins=8):
    """沿带分箱重估幅值（局部纸色基线）并按箱封顶，返回 (幅值图, 纸色黄度图)。

    全局一条 ray、一个 cap 时，剩下的黄斑全挤在带最强的那一端（拍屏页左下
    四块占强黄残留的 69%）。问题不在 ray 的方向，在纸色基线：带内的块纸色
    本身偏黄，估高几级就把这一段每个像素的投影一起吃掉几级，整段一起欠
    着；按全局 p99 定的 cap 又是照最强端配的，弱端用不上，强端也补不回来。

    这里只把纸色基线局部化，不碰 ray：把掩膜当成一条斜条，沿它的主轴切
    bins 段，每段取带两侧紧邻的已知像素中位色，沿横向位置线性插值出段内
    纸色 paper_hat，段内幅值改用 (I − paper_hat)·d（等价于在原投影上加一
    个随横向位置变化的偏移），封顶也按段算。段与段之间的纸色估计做三点平
    滑，免得相邻段的幅值在段缝上跳一级。

    估不出来（掩膜太小、某段两侧没有足够已知像素）时返回 None，调用方退
    回全局 cap，行为与改动前一致。
    """
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 400:
        return None
    cy = ys.astype(np.float64) - ys.mean()
    cx = xs.astype(np.float64) - xs.mean()
    var_y = float(np.mean(cy * cy))
    var_x = float(np.mean(cx * cx))
    cov = float(np.mean(cy * cx))
    if var_y + var_x < 1e-6:
        return None
    # 主轴 = 协方差矩阵最大特征向量的方向角；斜带按 x/y 切段会切出斜边
    ang = 0.5 * np.arctan2(2.0 * cov, var_y - var_x)
    uy, ux = float(np.cos(ang)), float(np.sin(ang))
    gy = np.arange(height, dtype=np.float32)[:, None]
    gx = np.arange(width, dtype=np.float32)[None, :]
    su = gy * uy + gx * ux          # 沿带
    sv = -gy * ux + gx * uy         # 跨带
    su_m = ys * uy + xs * ux
    edges = np.unique(np.percentile(su_m, np.linspace(0.0, 100.0, bins + 1)))
    if edges.size < 3:
        return None
    known = ~np.asarray(unknown, dtype=bool)

    def slab_of(i):
        e0, e1 = float(edges[i]), float(edges[i + 1])
        if i == edges.size - 2:
            return (su >= e0) & (su <= e1)      # 末段含右边界
        return (su >= e0) & (su < e1)

    # 先量每段两侧的纸色，再统一平滑：段边是斜的，逐段当场算会在段缝
    # 上留一条幅值台阶。
    parts = []
    for i in range(edges.size - 1):
        slab = slab_of(i)
        in_slab = slab & mask
        if int(in_slab.sum()) < 200:
            continue
        v0, v1 = (float(v) for v in np.percentile(sv[in_slab], (5.0, 95.0)))
        if v1 - v0 < 6.0:
            continue
        half = max(4.0, 0.35 * (v1 - v0))
        lo = slab & known & (sv >= v0 - half) & (sv < v0)
        hi = slab & known & (sv > v1) & (sv <= v1 + half)
        if int(lo.sum()) < 60 or int(hi.sum()) < 60:
            continue
        parts.append((i, v0, v1,
                      np.median(arr[lo], axis=0).astype(np.float32),
                      np.median(arr[hi], axis=0).astype(np.float32)))
    if not parts:
        return None
    lo_ref = np.stack([one[3] for one in parts])
    hi_ref = np.stack([one[4] for one in parts])
    if lo_ref.shape[0] >= 3:
        lo_ref[1:-1] = (lo_ref[:-2] + 2.0 * lo_ref[1:-1] + lo_ref[2:]) * 0.25
        hi_ref[1:-1] = (hi_ref[:-2] + 2.0 * hi_ref[1:-1] + hi_ref[2:]) * 0.25
    cap_all = max(24.0, 1.6 * float(np.percentile(proj[mask], 99.0)))
    p = np.clip(proj, 0.0, cap_all)
    ty = np.full(mask.shape, float(bg_y), dtype=np.float32)
    for k, (i, v0, v1, _lo, _hi) in enumerate(parts):
        slab = slab_of(i)
        # 横向位置 → 段内纸色。带宽几十像素，纸色在这么短的距离上基本
        # 是直线变化，线性插值够用，也不需要知道逐个像素的 α。
        t = np.clip((sv[slab] - v0) / (v1 - v0), 0.0, 1.0)[:, None]
        ph = lo_ref[k] * (1.0 - t) + hi_ref[k] * t
        # 纸色偏移换算成投影偏移。只补不欠：插值纸色比块纸色更暖（δ<0）时
        # 一律不动——那说明这一段的块纸色本来就没估高，减幅值只会把黄留在
        # 原地（实测带最强端的十分位 frac>15 从 0.25 反弹到 0.34、left15
        # 0.0472→0.0600），夹到 >=0 后两端都不欠、也没多出新黄。
        delta = np.clip(np.einsum("nk,k->n", ph - paper[slab], d), 0.0, 32.0)
        pj = proj[slab] + delta
        inner = mask[slab]
        cap = (max(24.0, 1.6 * float(np.percentile(pj[inner], 99.0)))
               if inner.any() else cap_all)
        p[slab] = np.clip(pj, 0.0, cap)
        ty[slab] = ph @ np.array([1.0, 1.0, -2.0], dtype=np.float32)
    return p, ty


def _unblend_band(rgb, det, box, sens=0.0):
    """框内“整片实心色带”水印的逐像素投影反解，返回 (fixed, mask) 或 None。

    拍屏页的淡黄水印不是笔画而是一条 64px 宽的实心斜带，亮度和纸面差不
    多、只是 B 低 17（真值实测 I-B=(1,-4,-40)）；写死的淡黄先验减纸面是
    (48,32,-40)，夹角 65°，按先验算出来的 α 只有 0.10，反解等于没解
    （实测 left15 0.692→0.680，用户看到的就是“还是黄的”）。方向本身在框
    里量得出来：拿首轮掩膜芯部估方向、分块中位估纸色，再沿方向把掩膜扩成
    整片带，最后按投影整段扣掉——口径与 _project_light_watermark 一致，只
    是纸色和方向都在框内估，不靠全图。幅值与封顶再沿带分箱重估一次
    （_band_amplitudes）：全局一个 cap 时厚的那一端会整段欠着。

    扩掩膜的门限取“掩膜外稳健噪声”与“芯部中位投影的 45%”里较小的那个：
    只看噪声门会把框内代码文字的边缘也吞进来（实测掩膜从 6.6 万涨到 15
    万像素，left15 只到 0.343）；加上后一条后是 6.6~8.8 万像素、left15
    0.023。只处理用户框住的范围（外扩 8px 容差），带不出框。

    方向与先验一致（夹角 < 23°）时返回 None：文档页的先验本来就对，旧的
    α 反解已按它调好，不要抢。
    """
    height, width = rgb.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    if y1 - y0 < 16 or x1 - x0 < 16:
        return None
    # 种子用粗尺度重检一次：默认半径按笔画取，实心带在那一尺度上只剩
    # 边沿，种子的中位投影 1.0，扩区域时门限会被噪声拉低。粗尺度只在
    # 这条分支里用，不影响普通框选的召回。
    pad = 64
    my0, my1 = max(0, y0 - pad), min(height, y1 + pad)
    mx0, mx1 = max(0, x0 - pad), min(width, x1 + pad)
    sub = rgb[my0:my1, mx0:mx1].astype(np.float32)

    def probe(src):
        """用一份检测结果当种子，量出掩膜芯部的方向；不可用返回 None。"""
        if src is None or not src.found:
            return None
        m = np.zeros(sub.shape[:2], dtype=bool)
        m[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0] = src.mask[y0:y1, x0:x1]
        if int(m.sum()) < 200:
            return None
        pp = _tile_paper_any(sub, _grow_mask(m, 2))
        if pp is None:
            return None
        r = _watermark_ray(sub, m, pp, src.tint)
        if r is None or float(np.linalg.norm(r)) < 8.0:
            return None
        return m, pp, r, src

    # 粗尺度按细检测的色系再检一次；但框大一圈时细检测可能投成底色噪声
    # （实测 +64 的框投“粉”），所以不带色系再投一次，取方向更强的那条：
    # 真水印的方向幅度是几十，噪声只有个位数。
    best = None
    for cand in (detect_light_in_box(rgb, box, tint=det.tint, source="box",
                                     sens=sens, radius_div=3),
                 detect_light_in_box(rgb, box, source="box", sens=sens,
                                     radius_div=3)):
        got = probe(cand)
        if got is not None and (best is None
                                or float(np.linalg.norm(got[2]))
                                > float(np.linalg.norm(best[2]))):
            best = got
    if best is None:
        best = probe(det)
    if best is None:
        return None
    seed, paper, ray, src = best
    norm = float(np.linalg.norm(ray))
    bg = (np.asarray(src.bg, dtype=np.float32) if src.bg is not None
          else np.median(paper[seed], axis=0).astype(np.float32))
    bg_y = float(bg[0] + bg[1] - 2.0 * bg[2])
    prior = (np.asarray(BOX_TINT_REFS.get(det.tint, LIGHT_REF), dtype=np.float32)
             - bg)
    pn = float(np.linalg.norm(prior))
    if pn < 1.0:
        return None
    if float(np.dot(ray, prior)) / (norm * pn) >= 0.92:
        return None
    d = ray / norm
    inside = np.zeros(sub.shape[:2], dtype=bool)
    inside[max(0, y0 - my0 - 8):y1 - my0 + 8,
           max(0, x0 - mx0 - 8):x1 - mx0 + 8] = True
    mask = seed
    for _ in range(3):
        proj = np.einsum("ijk,k->ij", sub - paper, d)
        away = ~_grow_mask(mask, 16)
        vals = proj[away]
        if vals.size < 100:
            break
        noise = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
        limit = min(max(6.0, 4.0 * noise),
                    0.45 * float(np.median(proj[mask])))
        new = (proj > limit) & inside
        if int(new.sum()) == 0 or float(new.mean()) > 0.35:
            break
        mask = new
        paper = _tile_paper_any(sub, _grow_mask(mask, 2))
        if paper is None:
            return None
    proj = np.einsum("ijk,k->ij", sub - paper, d)
    unknown = _grow_mask(mask, 2)
    got = _band_amplitudes(proj, paper, sub, d, mask, unknown, bg_y)
    if got is None:
        cap = max(24.0, 1.6 * float(np.percentile(proj[mask], 99.0)))
        p = np.clip(proj, 0.0, cap)
        target_y = np.full(mask.shape, bg_y, dtype=np.float32)
    else:
        p, target_y = got
    p[~unknown] = 0.0
    out = sub - p[..., None] * d
    # 护栏：扣得比原图暗太多说明纸色/方向估偏了，保留原值
    src_luma = np.tensordot(sub, _LUMA_WEIGHTS, axes=([2], [0]))
    fix_luma = np.tensordot(out, _LUMA_WEIGHTS, axes=([2], [0]))
    bad = (p > 0) & (fix_luma < src_luma - 40.0)
    out[bad] = sub[bad]
    # 残留用同一把尺子量：沿同一条方向扣完还剩多少投影。在 fixed 上重跑
    # detect_light_in_box 会把页面底色噪声当成残留（实测报 70~384%），
    # 触发整框补图，left15 从 0.023 反弹到 0.31。
    away = ~_grow_mask(mask, 16)
    vals = proj[away]
    noise = (1.4826 * float(np.median(np.abs(vals - np.median(vals))))
             if vals.size >= 100 else 0.0)
    left = np.einsum("ijk,k->ij", out - paper, d)
    residual_crop = mask & (left > max(6.0, 4.0 * noise))
    full = np.zeros((height, width), dtype=bool)
    full[my0:my1, mx0:mx1] = mask
    residual = np.zeros((height, width), dtype=bool)
    residual[my0:my1, mx0:mx1] = residual_crop
    # 护栏二：黄度不得低于纸面。黄水印是半透明覆盖，揭掉之后任何像素的黄
    # 度只会向纸面靠、不该比纸面更冷；投影法在带内的深色文字上会把墨迹自
    # 身的深度当成“黄”整段扣掉（拍屏页实测真值里 17.6% 的像素比纸面冷 12
    # 以上、p1 到 -346，看上去就是一行行发蓝的字）。抬黄度只需压低 B，且
    # 只钳这一步真正改过的像素：没水印的正文本来就比纸面黄度低，全图钳会
    # 把它们一起改掉（实测 damage 0.0033 -> 0.0421）。放在残留复检之后，
    # 是因为钳制会把部分像素推回黄色，先钳会让残留复检误判成没解完。
    # 目标曾一律用框内实测背景色 bg（从带外量的单一色）：带内的块纸色本身
    # 偏黄，拿它当基准线会把钳完的像素留在“还黄 >15”里（实测 left15 0.045
    # -> 0.079）。现在只在“纸色比环背景更蓝”的那一段把纸色当更松的下限，
    # 黄的那一端仍以 bg 为准，不把已经解对的像素按回去。
    out_y = out[..., 0] + out[..., 1] - 2.0 * out[..., 2]
    # 基准改成“不比当地纸面更冷”：分段估出的纸色有时比框外环背景更蓝
    # （纸面沿带有渐变），仍拿 bg_y 当线会把刚解对的那一段又按回黄；纸色
    # 比环背景暖时仍用环背景，保守不变。
    goal_y = np.minimum(bg_y, target_y)
    cold = (p > 0.0) & (out_y < goal_y)
    bmax = (out[..., 0] + out[..., 1] - goal_y) * 0.5
    out[..., 2] = np.where(cold, np.minimum(out[..., 2], bmax), out[..., 2])
    fixed = np.array(rgb, dtype=np.uint8, copy=True)
    fixed[my0:my1, mx0:mx1] = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    return fixed, full, residual


def undo_light_in_box(rgb, box, tint=None, ref=None, strength=1.0, sens=0.0,
                      source="box"):
    """框内反解浅色水印。

    返回 (fixed, mask, residual)：fixed 是全图 uint8（只有框内动过），
    mask 是框内检出的水印像素，residual 是反解后框内仍检出的水印像素
    （用来决定要不要再补）。框太小、框占图超过七成、或框内认不出水印
    时原样返回，不动任何像素。
    """
    height, width = rgb.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    empty = np.zeros((height, width), dtype=bool)
    unchanged = np.array(rgb, dtype=np.uint8, copy=True)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return unchanged, empty, empty
    if (y1 - y0) * (x1 - x0) > height * width * 0.7:
        return unchanged, empty, empty
    # source 要一路传：去趋势半径按来源取（用户框 1/3、网格 1/8），这里
    # 重新检测时若丢掉 source，网格格子也会拿到用户框的半径，一键抠的
    # 照片用例跟着变（实测 photo_yellow damage 0.032->0.165）。
    det = detect_light_in_box(rgb, box, tint=tint, source=source, sens=sens)
    if not det.found:
        return unchanged, empty, empty
    name, mask = det.tint, det.mask
    # 只给用户框：网格格子是自动切的，“整片区域”这个前提不成立（实测
    # 用到格子上一键抠会把 photo_blue_sky damage 从 0 拉到 0.064）。
    band = (_unblend_band(rgb, det, box, sens=sens)
            if det.source == "box" else None)
    if band is not None:
        return band
    arr = rgb.astype(np.float32)
    crop = arr[y0:y1, x0:x1]
    sub = mask[y0:y1, x0:x1]
    if ref is None:
        # 参考色：方向取掩膜中位色（实测水印色相），幅度取写死表
        # （α 标定）。_choose_tint_ref 是给白底文档做的（按“纸面亮度”
        # 自估），用在照片框上同样会估跑偏。估不出时退回写死表。
        fixed = BOX_TINT_REFS.get(name, LIGHT_REF)
        ref = _estimate_box_ref(arr, det, fixed) or fixed
    # 反解用检测那遍的背景：框外环背景在大格子 + 渐变底色上会偏
    # （sky 蓝的格子环中位色比文字处 R 低 16），偏了的偏差近乎无色，
    # α 估计和色度判断都跟着错。检测里第二遍已用掩膜外一圈重估过
    # 背景，直接用它；没给时才退回环背景。
    bg = (np.asarray(det.bg, dtype=np.float32) if det.bg is not None
          else _local_background(
              arr, _box_ring_mask((height, width), y0, y1, x0, x1,
                                  max(8, int(min(y1 - y0, x1 - x0) * 0.25)))))
    if bg is None:
        return unchanged, empty, empty
    w = np.asarray(ref, dtype=np.float32) - bg
    norm = float(np.sqrt(np.dot(w, w)))
    if norm < 1.0:
        return unchanged, empty, empty
    smooth = _blur3(crop)
    full, _ = _projections(smooth, bg, ref)
    alpha = np.clip(full / norm, 0.0, 0.6) * float(strength)
    alpha[~sub] = 0.0
    # 整块底色门：真水印是压在上的一小块（笔画/带），框里总有大片纸面
    # （投影≈ 0）——实测真水印框只有 30~39% 的像素被推离纸面色；而一整片
    # 淡蓝/淡黄底会把框里 55~72% 的像素一起推离。只把底色压平不算清掉
    # 水印（实测一张屏摄图的淡蓝角落：反解只改 3.7% 的像素、却报 clean）。
    # 报 clean 会让框选路线把这个框当成处理成功，换一张别的水印图也不
    # 退回整张找。只在用户框上判：网格格子是自动切的，一键抠不受影响。
    if source == "box":
        if not bool(np.any(alpha > 0.02)):
            return unchanged, empty, empty
        if float((full > 0.02 * norm).mean()) > 0.5:
            return unchanged, empty, empty
    denom = np.clip(1.0 - alpha, 0.05, 1.0)
    fixed_crop = crop.copy()
    for ch in range(3):
        fixed_crop[..., ch] = (crop[..., ch] - alpha * float(ref[ch])) / denom
    # 护栏：反解不该把像素打得比背景暗太多。参考色/α 一旦估错
    # （比如蓝灰底被误认成蓝水印、亮参考色反解），(I-αW)/(1-α) 会
    # 把背景打成近黑的横杠。反解后的合理结果应贴近背景 bg；比 bg
    # 暗超过 40 的像素视为估错，直接保留原值。
    bg_luma = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
    fixed_luma = (0.299 * fixed_crop[..., 0] + 0.587 * fixed_crop[..., 1]
                  + 0.114 * fixed_crop[..., 2])
    too_dark = sub & (fixed_luma < bg_luma - 40.0)
    fixed_crop[too_dark] = crop[too_dark]
    out = arr.copy()
    out[y0:y1, x0:x1] = np.clip(fixed_crop, 0, 255)
    fixed = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    # 反解后框内再检一次：还有多少没解掉（没检出就是空掩膜，不是 None）
    res_det = detect_light_in_box(fixed, box, tint=name, source=source,
                                  sens=sens)
    residual = res_det.mask if res_det.mask is not None else empty
    return fixed, mask, residual


_WHITE_REF = np.asarray((255.0, 255.0, 255.0), dtype=np.float32)
# 补完之后框里还能认出这么多（相对补前）白字笔画，就当成“盖不全”：补出来
# 的就是半截字加条纹，回退不动。实测同一张人像：左侧（压在草地/头发上）
# 补完剩 2%，右侧（压在浅色皮肤上）剩 5%——后者是看得见的淡鬼影，重试也就
# 到这一档；再往后每一遍都出方块接缝，还不如留着。
# （补前那道“覆盖率”门限删了：bench 与真实样本上一共只触发过 2 次，覆盖率
# 都是 0.9998~0.9999，从没拒过任何一次，是死代码。真正拦下右侧那处的是这
# 道补后残留门。）
_WHITE_LEFTOVER_MAX = 0.10
# 补前白字笔画少于这个像素数就不看白字（噪点、高光，不是字）。
_WHITE_STROKE_MIN = 200
# 残留比这个少就不值得再补一遍：人眼看不出，但多补一遍要十几秒。实测左侧
# 那处 6% 的残留就是“字没了、还留一点淡影”，2% 后基本看不见。
_WHITE_RETRY_MIN = 0.03
# 平坦处（局部标准差低于这个值）的笔画掩膜多让出几像素，让 LaMa 没有亮边
# 可接。半径 10 → 右框还剩 5%、11 → 4%；再往上（12/14）开始补出方块接缝，
# 所以停在 11。
_WHITE_FLAT_STD = 16.0
_WHITE_FLAT_GROW = 11
# 没有模型时要把话说到能照着做：模型文件名和该放的目录。
_WHITE_MODEL_HINT = "没装 LaMa 模型（把 lama_fp32.onnx 放进 models 文件夹）"


def _white_candidates(crop, seed, cycles=3):
    """白参考逐像素估 α、迭代铺底，挑“像白字笔画”的像素。

    返回 (细笔画掩膜, 细之前占框比例)；一个都没挑出来时返回 (None, 0.0)。
    seed 是“已知是水印笔画”的像素（铺底时连同外沿一起排除，否则取到的
    底色本身已经掺了白，α 被低估、字心留淡影）。三条判据缺一不可：
    * 亮度比的是“当地底色”而不是固定值：白字压在深色头发上时像素亮度只有
      111，拿 130 当门会把压在头发上的那个字整个漏掉（实测“测试水印”的
      “印”字漏了，补完只剩它一个还站着）。
    * 颜色比底色“淡”：白字盖到哪里，那里就变淡；亮面反光（蓝裙子上的高光）
      本身就带色，靠这一条排掉。底色本身近乎无色（深色头发、阴影、灰底）或
      很艳（蓝裙、牛仔布、草地）时“比底色淡一点”不成立（深色底色度只有几
      个点，噪声就能抵消；艳底色度 100 叠白后仍有 70，过不了绝对门 45），
      这两类改看“三通道各自反解出的 α 一致且在半透明区间”——白覆盖对三个
      通道是同一个 α，彩色反光/高光不是（实测深色底覆盖 0.22→0.91、艳底
      人像“测试水印”/徽标漏掉的“成”字和框线都补回来了）。补充分支只给
      底色亮度 <190 的像素：亮纸面（屏摄代码页约 205）上 255-底色 只剩十
      几级，字边抗锯齿的几级波动会被放大成 α≈0.2 的“白字”，实测会把整页
      纸边和黄色水印边缘全选进来（12,885 像素，其中 1 万是误检）。
    * α 封顶 0.55：半透明白字落在这一档，不透明的白（衣服、云）不动。
    * 比当地底色亮过 8：边界抬低一点（实试过 4）选出来的是反光和淡纹理，
      不是字，回退成 8。
    """
    got = None
    raw_frac = 0.0
    for _ in range(cycles):
        bg, _ = _box_blur_known(crop, ~_grow_mask(seed, 3), 10)
        bg = np.asarray(bg, dtype=np.float32)
        luma = np.tensordot(crop, _LUMA_WEIGHTS, axes=([2], [0]))
        luma_bg = np.tensordot(bg, _LUMA_WEIGHTS, axes=([2], [0]))
        # 深色内容（正文笔画、表格线）会把周围底色拉暗，紧贴它的亮边因此被
        # 算成 α 0.15~0.3 的“白字”；先把“比当地底色暗 35 级”的像素也排除
        # 出铺底样本、重估一遍底色（屏摄代码页框选实测笔画计数 6,081 →
        # 453，回到基线“没有白字”的量级）。压在黑发上的白字不受影响：
        # 它的当地底色本来就是黑发。
        dark = luma < luma_bg - 35.0
        if dark.any():
            known = ~(_grow_mask(seed, 3) | _grow_mask(dark, 2))
            bg = np.asarray(_box_blur_known(crop, known, 10)[0], dtype=np.float32)
            luma_bg = np.tensordot(bg, _LUMA_WEIGHTS, axes=([2], [0]))
        d = _WHITE_REF - bg
        alpha = np.clip(np.sum((crop - bg) * d, axis=2)
                        / np.maximum(np.sum(d * d, axis=2), 1.0), 0.0, 0.98)
        mx, mn = crop.max(axis=2), crop.min(axis=2)
        chroma = mx - mn
        chroma_bg = bg.max(axis=2) - bg.min(axis=2)
        base = ((alpha > 0.04) & (alpha < 0.55) & (chroma < 45.0)
                & (chroma < chroma_bg - 4.0) & (luma > luma_bg + 8.0))
        # 深色底/艳底的补充分支（原判据原样保留，只做并集）：
        denom = np.maximum(255.0 - bg, 8.0)
        ach = (crop - bg) / denom
        amin = ach.min(axis=2)
        amax = ach.max(axis=2)
        white_ish = (amin > 0.03) & (amax - amin < 0.16)
        neutral_bg = chroma_bg < 20.0
        desat = ((chroma < chroma_bg - 4.0)
                 | (neutral_bg & (chroma < 45.0))
                 | ((~neutral_bg)
                    & (chroma < chroma_bg * (1.0 - 0.4 * alpha) + 4.0)))
        alt = ((alpha > 0.04) & (alpha < 0.55) & white_ish & desat
               & (luma > luma_bg + 8.0) & (luma_bg < 190.0))
        raw = base | alt
        # 紧贴深色内容（正文笔画、表格线）的亮边不是白字：底色被深色拉低后
        # 那几级抗锯齿会被算成 α 0.15~0.3 的“白字”（屏摄代码页框选实测
        # 12,885 像素里一万个是字边，整页纸边全被选进来）。判据是“比当地
        # 底色暗 35 级以上”，不是绝对亮度——压在黑发上的白字，当地底色
        # 本来就是黑发，不会把自己挡住。
        near = _grow_mask(luma < luma_bg - 35.0, 2)
        if near.any():
            raw &= ~near
        # 亮纸面（屏摄代码页约 205）上 255-底色 只剩十几级，字边抗锯齿的几级
        # 波动会被放大成 α≈0.2 的“白字”，实测会把整页纸边和黄色水印边缘全
        # 选进来；补充分支只给底色亮度 <190 的像素。
        raw_frac = float(raw.mean())
        got = _thin_strokes(raw)
        if not got.any():
            return None, 0.0
        seed = _grow_mask(got, 2)
    return got, raw_frac


def _white_mark_mask(arr, box, det):
    """框里“白色/浅灰半透明字”的笔画掩膜；框里不是白字时返回 None。

    白字压在有纹理的照片上（草地、头发、衣服）时，光反解那条线按色表参考色
    （黄/粉/蓝）算，分不出白字：检测只盖到笔画的一小撮（实测一张人像的
    “测试水印”只有 3.6% 的笔画进掩膜），反解也解不净。这里换个问法——白字
    = “比底色亮、近乎无色、细笔画”，用白参考逐像素估 α，迭代几轮把底色铺
    出来再挑笔画；铺底时把笔画外沿的抗锯齿带也算未知（外扩 3）。最后外扩
    5 像素（压在平坦皮肤上时 11 像素，见下面那段注释）交给 LaMa 按像素补：
    只换掉笔画，四周纹理不动。盖没盖全不在这里判，
    交给补后残留那道门（见 reconstruct_light 的白字分支）。
    """
    height, width = arr.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    if (y1 - y0) < 12 or (x1 - x0) < 12:
        return None
    if det.mask is None or not det.mask.any():
        return None
    crop = arr[y0:y1, x0:x1].astype(np.float32)
    got, raw_frac = _white_candidates(crop, det.mask[y0:y1, x0:x1])
    # 超过框的一半不是字，是整块亮面（白衣服、天空）。门从两成放到五成：
    # 框紧贴大字时真字本来就能占到框的两三成（实测深色底“WATERMARK”占
    # 21%、人像“AI生成”徽标含框线占 29%），两成的门会把它们整框拒掉。
    if got is None or raw_frac > 0.50:
        return None
    # 笔画密度是这道门的主判据：真字是连成条的（实测这种白字 0.98~0.99），
    # 照片里的高光/纹理选出来的是散点（0.0~0.5）。不能拿“和检测掩膜重叠”
    # 当判据：检测投的色系（黄/粉）挑的是笔画里偏色的那一张，白参考挑的是
    # 近乎无色的那一张，两张本来就不重合（实测左字重叠不到一半）。
    if _stroke_density(got) < 0.9:
        return None
    if float(got.mean()) < 0.03:
        # 网格检测给的框是一整格（比字大几倍），占比天然就低；那种情况下
        # 改看绝对像素数，否则一键抠永远进不了白字路径
        if det.source != "grid" or int(got.sum()) < 600:
            return None
    # 外扩再交出去：笔画边缘是半透明的抗锯齿带，比笔画本体淡一截，选不进来；
    # 只扩 3 时补完还会剩一圈白边，几乎能看出字（实测扩 5 才干净）。
    # 压在半透明浅皮肤上的那几笔（对比度最低）还要多扩：模型会把掩膜外那一
    # 圈亮边当成“要接上去的笔画”，往里画出短亮的横条，补完就剩一道道亮斑
    # （实测残留 17%）。平坦处多让出 11 像素，这些亮斑降到 4%（看得见但
    # 不像字）；有纹理的地方（肩带、头发、草地）不多让——那里扩得越大，模型
    # 补出来的方块接缝越明显（实测扩 14 反而出亮方块）。
    # 外扩在整张图上做再裁回框：_shift_or 在框角上会把相邻边的内容卷过来，
    # 只在框里算时扩出来的形状和整图算的不一样（实测残留 8% 对 5.5%）。
    luma = np.tensordot(arr.astype(np.float32), _LUMA_WEIGHTS, axes=([2], [0]))
    got_full = np.zeros((height, width), dtype=bool)
    got_full[y0:y1, x0:x1] = got
    flat = np.zeros((height, width), dtype=bool)
    flat[y0:y1, x0:x1] = (_local_std(luma, 6)[y0:y1, x0:x1]
                           < _WHITE_FLAT_STD)
    full = _grow_mask(got_full, 5)
    extra = _grow_mask(got_full & flat, _WHITE_FLAT_GROW)
    full |= extra
    if det.source == "grid":
        # 网格格子铺的是整张图的一角，平坦区多让 11 像素会把相邻笔画连成一整块
        # （实测天空格掩膜 10.9 万像素、合成大字格 5.7 万，是笔画的 7~10 倍），
        # 补出来就是一大片重画。外扩超过笔画 5 倍时退回只扩 5 像素（实测人像
        # 三个框是 3.1~5.0 倍，不受影响）；连只扩 5 像素都超过 5 倍，说明这格
        # 铺满大字或整片亮面，按笔画补会把字缝间的背景一并抹掉（实测合成大字
        # 那一格掩膜 3 万像素只盖住 4.4 千真字，误伤 0.034→0.092），不补。
        g5 = _grow_mask(got_full, 5)
        if int(full.sum()) > int(got_full.sum()) * 5.2:
            full = g5
        if int(full.sum()) > int(got_full.sum()) * 5.2:
            return None
    return full


def _white_widen(filled, box, mask):
    """把“补完还认得出”的笔画加进掩膜，返回新掩膜；没东西可加时返回 None。

    残留门的判据和这里量的是同一套（亮 8、α 0.04~0.55、比底色淡、细笔画），
    所以“补完还剩多少”和“再补哪些”是同一批像素，不会各算各的。只扩不
    缩：旧掩膜原样保留，新增部分外扩 7 像素再交出去（和主掩膜同一口径）。
    平坦处（主掩膜已经多让出 11 像素的地方）不加：那里再补一遍，模型会在
    光滑皮肤上又画出一道道亮条（实测残留 5% → 8%），越补越差。

    为什么不在原图上拿敏感判据（亮 4）重取一遍：那一遍选出来的是散点，被
    密度门（0.9）挡下；而补后残留的笔画对比度反而更高（周围已经是补出来的
    平滑底色），原判据就够。实测人像：左侧 6%→2%，右侧 17%→5%。
    """
    height, width = filled.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    crop = filled[y0:y1, x0:x1].astype(np.float32)
    got, _ = _white_candidates(crop, np.zeros(crop.shape[:2], dtype=bool),
                               cycles=1)
    if got is None:
        return None
    # 平坦处不重试：那里的笔画在主掩膜里已经多让出 11 像素，再补一遍反而
    # 让模型在光滑皮肤上又画出一道道亮条（实测 5% → 8%）。重试只救有纹理
    # 的地方（头发、草地、肩带），那里主掩膜只能扩 5，确实会漏。
    luma = np.tensordot(filled.astype(np.float32), _LUMA_WEIGHTS,
                        axes=([2], [0]))
    flat = np.zeros((height, width), dtype=bool)
    flat[y0:y1, x0:x1] = (_local_std(luma, 6)[y0:y1, x0:x1]
                           < _WHITE_FLAT_STD)
    got = got & ~flat[y0:y1, x0:x1]
    if not got.any():
        return None
    add = np.zeros((height, width), dtype=bool)
    add[y0:y1, x0:x1] = _grow_mask(got, 7)
    fresh = add & ~mask
    if int(fresh.sum()) < max(30, int(mask.sum()) * 0.005):
        return None
    return mask | add


def _white_stroke_px(arr, box, ref=None):
    """框里“像白字笔画”的像素数；补前补后各量一次就是残留比。

    用和造掩膜同一套判据（亮 8、α 0.04~0.55、比底色淡、细笔画），只跑一轮：
    这里要的是量，不是收敛后的掩膜。没有“已知笔画”可排，整个框都当底色估。
    ref 给了就只数“和 ref 几乎逐像素相同”的那些（差 ≤2 级）：补完还认得出
    的笔画有两种——被掩膜漏掉、根本没动过的真残留，和模型在掩膜里补出来的
    高光/褶皱。前者才算“掩膜盖不全”；后者不该把已经补干净的结果退回去
    （实测人像右框补后认出的 1,675 个像素里 1,674 个在掩膜内，是裙子褶皱
    和手臂亮边，漏在掩膜外、和原图一样的只有 1 个）。
    """
    y0, y1, x0, x1 = box_pixels(box, arr.shape[1], arr.shape[0])
    crop = arr[y0:y1, x0:x1].astype(np.float32)
    got, _ = _white_candidates(crop, np.zeros(crop.shape[:2], dtype=bool),
                               cycles=1)
    if got is None:
        return 0
    if ref is not None:
        diff = np.abs(arr[y0:y1, x0:x1].astype(np.int16)
                      - ref[y0:y1, x0:x1].astype(np.int16)).max(axis=2)
        got = got & (diff <= 2)
    return int(got.sum())


def _inpaint_white_marks(arr, mask, method="auto"):
    """白字笔画交给 LaMa 按像素补；补不了时返回 (None, 原因)。

    LaMa 的 inpaint_mask 吃像素掩膜（不是框），所以补出来的只有笔画本身，
    没有整块补图那种矩形接缝。几何档位（反射/条纹/纹理/平滑）只能按框补，
    用不了笔画掩膜；原因要如实写进状态（“需要整块补图”），不能悄悄退回
    小补——那等于什么都没做还报成功。
    """
    if method in GEOMETRIC_METHODS:
        return None, "method"
    try:
        import dedup_watermark_lama as lama
        if lama.model_path() is None:
            return None, "model"
        return lama.inpaint_mask(arr, mask), ""
    except Exception:
        return None, "error"


def _white_touchup(filled, box):
    """把补完还认得出的浅淡笔画按周围底色抹平，返回 (图, 改了几个像素)。

    只留 4% 淡影时再跑一遍 LaMa 要十几秒还会出接缝；改用同一套白字笔画
    判据找出剩下的笔画，拿笔画外一圈的模糊底色盖回去。只动笔画像素，
    四周纹理不碰；一笔都认不出就返回原图和 0。
    """
    y0, y1, x0, x1 = box_pixels(box, filled.shape[1], filled.shape[0])
    crop = filled[y0:y1, x0:x1].astype(np.float32)
    got, _ = _white_candidates(crop, np.zeros(crop.shape[:2], dtype=bool),
                               cycles=1)
    if got is None or int(got.sum()) < 30:
        return filled, 0
    bg, _ = _box_blur_known(crop, ~_grow_mask(got, 2), 5)
    out = np.array(filled, dtype=np.uint8, copy=True)
    sub = out[y0:y1, x0:x1]
    sub[got] = np.rint(np.clip(np.asarray(bg, dtype=np.float32)[got],
                               0, 255)).astype(np.uint8)
    return out, int(got.sum())


def _white_fill(arr, box, det, method, mask_src=None):
    """白字按笔画补：掩膜 → 补 → 量残留；还认得出笔画就并进掩膜再补一遍。

    返回 (结果图 | None, action, detail)。框里不是白字时三个都是 None，调用方
    接着走原来的分支；返回 None + white-partial / white-needs-inpaint 表示没动，
    调用方要把原图交回去，不能记成已清。

    重试只因为主掩膜偶尔漏笔画（压在浅皮肤上的那几笔对比度太低）。第二遍
    从原图重新补（不是在补后图上叠），只有比第一遍更干净时才用它：实测再补
    一遍有少数情形反而在光滑皮肤上多出亮条，那就保留第一遍的结果。
    mask_src 给了就按它认白字笔画（网格逐格处理时传原图），补图仍然在
    arr 上做。
    """
    white = _white_mark_mask(
        arr if mask_src is None else mask_src, box, det)
    if white is None:
        return None, None, None
    before = _white_stroke_px(arr, box)
    filled, why = _inpaint_white_marks(arr, white, method)
    if filled is None:
        need = {"method": "当前选了几何补图档位",
                "model": _WHITE_MODEL_HINT}.get(why, "补图失败")
        return (None, "white-needs-inpaint",
                f"白字水印要按笔画补图，{need}，未改动；"
                "请用「更多选项 → 整块补图」")
    after, used = _white_stroke_px(filled, box), white
    if before and after > before * _WHITE_RETRY_MIN:
        wide = _white_widen(filled, box, white)
        again = (_inpaint_white_marks(arr, wide, method)[0]
                 if wide is not None else None)
        after2 = _white_stroke_px(again, box) if again is not None else None
        if after2 is not None and after2 < after:
            filled, after, used = again, after2, wide
    left = after
    if before and after > before * _WHITE_LEFTOVER_MAX:
        # 认得出的笔画里可能大半是模型在掩膜里补出来的褶皱/高光：只有“和
        # 补前逐像素相同”的才是掩膜没盖到的真残留（见 _white_stroke_px）
        left = _white_stroke_px(filled, box, ref=arr)
        if left > before * _WHITE_LEFTOVER_MAX:
            return (None, "white-partial",
                    f"补完还剩 {left / before:.0%} 的白字笔画"
                    "（掩膜盖不全），只解掉一部分，已回退未改动；"
                    "如需整块重画，请用「更多选项 → 整块补图」")
    pct = after / before if before else 0.0
    if before and _WHITE_RETRY_MIN < pct <= _WHITE_LEFTOVER_MAX:
        touched, _n = _white_touchup(filled, box)
        after3 = _white_stroke_px(touched, box)
        if after3 < after:
            filled, after = touched, after3
            pct = after / before
            left = min(left, after)
    note = "，把漏掉的笔画并进掩膜又补了一遍" if used is not white else ""
    tail_pct = left / before if before else 0.0
    tail = f"，框里还剩 {tail_pct:.0%} 淡影" if tail_pct > _WHITE_RETRY_MIN else ""
    return (filled, "inpaint-white",
            f"白字水印已按笔画补掉（{int(used.sum()):,} 像素{note}{tail}）")


# ===== 照片白字/白徽标自动检测（一键抠照片路径）=====
# 真实人像上的半透明白字/白徽标：3×3 网格会把树叶、发丝、皮肤亮斑都当成
# 疑似水印，并集占比超过 _PHOTO_MASK_MAX 后被整体当纹理拒掉，一键抠一个
# 像素都不动（用户反馈「这种情况去水印几乎没变化」的根因）。白字另走一条
# 路：形态学开运算估“无水印底色” → 按白叠加反解 α → 残差/亮度增量/宽度
# 过滤（去掉发丝、亮边这类细亮线）→ 粗块聚类 → “一行字/徽标”结构门 →
# 行带内放宽门限重算笔画掩膜 → LaMa 按像素补。干净照片上没有同高对齐的
# 字形结构，一簇都不会命中。
_PHOTO_WHITE_OPEN = 6          # 开运算半径：抹掉细笔画估底色（笔画约 10px）
_PHOTO_WHITE_AMIN = 0.18       # 检测门：半透明覆盖的下限
_PHOTO_WHITE_AMAX = 0.60       # 检测门：上限，不透明的白（衣服、云）不动
_PHOTO_WHITE_RESID = 8.0       # 白叠加模型的三通道绝对残差门
_PHOTO_WHITE_LUMA = 10.0       # 比当地底色至少亮这么多
_PHOTO_WHITE_BLOCK = 8         # 聚类粗块边长
_PHOTO_WHITE_GROW = 6          # 聚类前膨胀半径：把相邻笔画连成一簇
_PHOTO_WHITE_MIN_PX = 300      # 簇内笔画像素下限（更小是噪点）
_PHOTO_WHITE_MAX = 12          # 单图最多处理几处（限制 LaMa 耗时）
# 行带内重算掩膜：定位已确定，放宽上限/残差，把压在蓝裙亮边、头发、草地
# 上的笔画也完整选进来（检测阶段用严格门限是为了干净照片零误检）
_PHOTO_WHITE_BAND_AMIN = 0.12
_PHOTO_WHITE_BAND_AMAX = 0.90
_PHOTO_WHITE_BAND_RESID = 12.0
_PHOTO_WHITE_BAND_LUMA = 8.0
_PHOTO_WHITE_BAND_MARGIN = 12  # 行带外留的上下文（开运算边界用）
_PHOTO_WHITE_MASK_GROW = 5     # 笔画掩膜外扩：盖住抗锯齿边


def _morph_shift(arr, step, axis, op):
    """沿 axis 对称位移 step 后与原数组做 op（边界不卷回）。"""
    if step <= 0 or step >= arr.shape[axis]:
        return arr
    out = arr.copy()
    if axis == 0:
        out[step:] = op(out[step:], arr[:-step])
        out[:-step] = op(out[:-step], arr[step:])
    else:
        out[:, step:] = op(out[:, step:], arr[:, :-step])
        out[:, :-step] = op(out[:, :-step], arr[:, step:])
    return out


def _morph_run(arr, radius, axis, op):
    """对称窗口半径 radius 的形态学（min/max），区间倍增成 O(log r) 次位移。"""
    if radius <= 0:
        return arr
    out = arr
    reach = 0
    while reach < radius:
        step = min(reach + 1, radius - reach)
        out = _morph_shift(out, step, axis, op)
        reach += step
    return out


def _morph_open(arr, radius):
    """灰度开运算（先腐蚀后膨胀）：抹掉比结构元窄的亮笔画，估无水印底色。"""
    if radius <= 0:
        return arr
    low = _morph_run(_morph_run(arr, radius, 0, np.minimum), radius, 1,
                     np.minimum)
    return _morph_run(_morph_run(low, radius, 0, np.maximum), radius, 1,
                      np.maximum)


def _photo_white_cand(crop, r_open, amin, amax, rmax, dlmin, er=1):
    """裁块上按“白色半透明叠加”反解 α 并挑笔画像素，返回 (掩膜, α)。

    bg 是开运算估的底色，d = 255 - bg；α 是 crop-bg 在 d 方向上的投影，
    残差量“crop 是否真等于 bg + α·d”（三通道同一个 α 才算白覆盖，彩色
    反光/高光不是）。er>0 时腐蚀再膨胀做宽度过滤，去掉发丝、裙边亮线
    这类 1~2 像素宽的细亮线，只留文字笔画。
    """
    bg = _morph_open(crop, r_open)
    d = 255.0 - bg
    den = np.maximum(np.sum(d * d, axis=2), 1.0)
    alpha = np.clip(np.sum((crop - bg) * d, axis=2) / den, 0.0, 0.98)
    pred = bg + alpha[..., None] * d
    resid = np.abs(crop - pred).max(axis=2)
    luma = np.tensordot(crop, _LUMA_WEIGHTS, axes=([2], [0]))
    luma_bg = np.tensordot(bg, _LUMA_WEIGHTS, axes=([2], [0]))
    cand = ((alpha > amin) & (alpha < amax) & (resid < rmax)
            & (luma - luma_bg > dlmin))
    if er > 0:
        core = _morph_run(_morph_run(cand, er, 0, np.minimum), er, 1,
                          np.minimum)
        wide = _morph_run(_morph_run(core, er, 0, np.maximum), er, 1,
                          np.maximum)
        cand = wide & cand
    return cand, alpha


def _label_grid(grid):
    """粗网格上的 8 连通标记（BFS），返回 (labels, 连通块数)。"""
    height, width = grid.shape
    labels = np.zeros((height, width), np.int32)
    cur = 0
    ys, xs = np.nonzero(grid)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labels[sy, sx]:
            continue
        cur += 1
        stack = [(sy, sx)]
        labels[sy, sx] = cur
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= height:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if (nx < 0 or nx >= width or not grid[ny, nx]
                            or labels[ny, nx]):
                        continue
                    labels[ny, nx] = cur
                    stack.append((ny, nx))
    return labels, cur


def _mask_components(mask):
    """8 连通域列表 [(面积, x0, y0, x1, y1)]（右下不含），全分辨率 BFS。"""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        area = 0
        x0 = x1 = sx
        y0 = y1 = sy
        while stack:
            y, x = stack.pop()
            area += 1
            if x < x0:
                x0 = x
            if x > x1:
                x1 = x
            if y < y0:
                y0 = y
            if y > y1:
                y1 = y
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= height:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if (nx < 0 or nx >= width or seen[ny, nx]
                            or not mask[ny, nx]):
                        continue
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append((area, x0, y0, x1 + 1, y1 + 1))
    return out


def _photo_white_line(own, box):
    """簇内找“一行字/徽标”结构；没有就返回 None。

    半透明白字/徽标有一行字的结构：多个字形连通域同高（≥0.55×最大字高）、
    中心水平对齐（中心 y 标准差 ≤0.25×字高）、横向跨度 ≥2×字高。头发丝、
    衣服褶皱、树叶高光只是散乱亮线，过不了这条门。返回的坐标都是整图坐标。
    """
    x0, y0, x1, y1 = box
    sub = own[y0:y1, x0:x1]
    comps = [k for k in _mask_components(sub)
             if k[0] >= 30 and (k[3] - k[1]) >= 4 and (k[4] - k[2]) >= 8]
    if not comps:
        return None
    hmax = max(k[4] - k[2] for k in comps)
    if hmax < 14:
        return None
    tall = [k for k in comps if (k[4] - k[2]) >= 0.55 * hmax]
    if len(tall) < 2:
        return None
    cys = np.array([(k[2] + k[4]) / 2.0 for k in tall])
    align = float(np.std(cys) / hmax)
    gx0 = min(k[1] for k in tall)
    gx1 = max(k[3] for k in tall)
    span = (gx1 - gx0) / float(hmax)
    if align > 0.25 or span < 2.0:
        return None
    gy0 = min(k[2] for k in tall)
    gy1 = max(k[4] for k in tall)
    pad = int(round(0.55 * hmax))
    line = (max(x0, x0 + gx0 - pad), max(y0, y0 + gy0 - pad),
            min(x1, x0 + gx1 + pad), min(y1, y0 + gy1 + pad))
    return {"hmax": hmax, "gy0": y0 + gy0, "gy1": y0 + gy1, "line": line,
            "n": len(tall), "align": round(align, 2), "span": round(span, 1)}


def _photo_white_marks(rgb):
    """一键抠照片路径：自动找半透明白字/白徽标，返回候选列表（按 y 排序）。

    每项 {box, band, hmax, px, info}；band 是行带（纵向取字形上下界外扩
    0.35×字高，横向用簇框，能包含徽标圆角框线和被漏检的字形右半边）。
    没有像水印的白字时返回 []，干净照片不受影响。
    """
    height, width = rgb.shape[:2]
    if height < 64 or width < 64:
        return []
    crop = rgb.astype(np.float32)
    thick, _alpha = _photo_white_cand(
        crop, _PHOTO_WHITE_OPEN, _PHOTO_WHITE_AMIN, _PHOTO_WHITE_AMAX,
        _PHOTO_WHITE_RESID, _PHOTO_WHITE_LUMA)
    if not thick.any():
        return []
    grown = _grow_mask(thick, _PHOTO_WHITE_GROW)
    block = _PHOTO_WHITE_BLOCK
    gh, gw = (height + block - 1) // block, (width + block - 1) // block
    pad = np.zeros((gh * block, gw * block), dtype=bool)
    pad[:height, :width] = grown
    grid = pad.reshape(gh, block, gw, block).any(axis=(1, 3))
    labels, n = _label_grid(grid)
    if not n:
        return []
    lab_full = np.repeat(np.repeat(labels, block, axis=0), block, axis=1)
    lab_full = lab_full[:height, :width]
    marks = []
    for k in range(1, n + 1):
        gm = labels == k
        ys, xs = np.nonzero(gm)
        by0, by1 = int(ys.min()) * block, min(height, (int(ys.max()) + 1) * block)
        bx0, bx1 = int(xs.min()) * block, min(width, (int(xs.max()) + 1) * block)
        px = int(thick[by0:by1, bx0:bx1].sum())
        if px < _PHOTO_WHITE_MIN_PX:
            continue
        own = thick & (lab_full == k)
        info = _photo_white_line(own, (bx0, by0, bx1, by1))
        if info is None:
            continue
        py = int(round(0.35 * info["hmax"]))
        band = (bx0, max(by0, info["gy0"] - py),
                bx1, min(by1, info["gy1"] + py))
        marks.append({"box": (bx0, by0, bx1, by1), "band": band,
                      "hmax": info["hmax"], "px": px, "info": info})
    marks.sort(key=lambda m: m["band"][1])
    return marks[:_PHOTO_WHITE_MAX]


def _photo_white_mask(rgb, mark):
    """在行带内放宽门限重算白字笔画掩膜，外扩后返回整图 bool 掩膜。"""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = mark["band"]
    margin = _PHOTO_WHITE_BAND_MARGIN
    rx0, ry0 = max(0, x0 - margin), max(0, y0 - margin)
    rx1, ry1 = min(width, x1 + margin), min(height, y1 + margin)
    crop = rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    core, _alpha = _photo_white_cand(
        crop, _PHOTO_WHITE_OPEN, _PHOTO_WHITE_BAND_AMIN,
        _PHOTO_WHITE_BAND_AMAX, _PHOTO_WHITE_BAND_RESID,
        _PHOTO_WHITE_BAND_LUMA)
    core = core[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
    if not core.any():
        return None
    full = np.zeros((height, width), dtype=bool)
    full[y0:y1, x0:x1] = core
    mask = _grow_mask(full, _PHOTO_WHITE_MASK_GROW)
    # 平坦处（皮肤、天空）笔画边缘对比度最低，多让出几像素，模型才没有
    # 亮边可接（和框选白字路径同一口径：平坦 11、有纹理 5）
    luma = np.tensordot(crop, _LUMA_WEIGHTS, axes=([2], [0]))
    flat = (_local_std(luma, 6)[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
            < _WHITE_FLAT_STD)
    flat_core = core & flat
    if flat_core.any():
        extra = np.zeros((height, width), dtype=bool)
        extra[y0:y1, x0:x1] = flat_core
        lim = np.zeros((height, width), dtype=bool)
        lim[max(0, y0 - margin):min(height, y1 + margin),
            max(0, x0 - margin):min(width, x1 + margin)] = True
        mask |= _grow_mask(extra, _WHITE_FLAT_GROW) & lim
    return mask


def reconstruct_light(arr, box, det=None, method="auto", allow_inpaint=True,
                      source="box", sens=0.0, orig=None):
    """重建决策：检测和重建之间唯一的分叉点。

    输入检测记录（没给就现检），按同一套规则决定反解、补残影还是整块补，
    框选路径和一键抠网格都走这里，不再各自写一套“反解还是补”的判断：
    - 没检出 → ("none", "未找到水印")，原样返回；
    - 检测被拒（平铺水印）→ ("rejected", 拒认原因)，不碰；
    - mask 太小（<200 像素且 < 框面积 2%）→ 不透明徽标，整块补
      （allow_inpaint=False 时原样返回，action "none"）；
    - 反解后无残留 → ("unblend", "反解干净")；
    - 残留 ≤30% → 小补残影 ("fill", "反解后残留 X%，已小补")；
    - 残留 >30% 且是白字 → 按笔画补 ("inpaint-white")；盖不全/没模型时
      "white-partial" / "white-needs-inpaint"，原样返回；
    - 残留 >30% → 整块补 ("inpaint-residual", ...)，纹理被重建；
    - 反解/小补后白字笔画判据还认得出 >10%（用户框）或 3%~10%（网格格子）
      → 按笔画补；网格格子补后与反解结果各混一半压住偏色；补不了就把
      反解结果留下、报 "white-partial"（改了一半，不算清）；
    - 框占图超 70%（undo 内部拒掉）→ ("rejected", "框过大，不处理")。
    返回 (fixed, action, detail)：action 是 unblend / fill /
    inpaint-opaque / inpaint-residual / inpaint-white / white-partial /
    white-needs-inpaint / none / rejected，detail 是一句人话。白字那一组
    里只有 inpaint-white 算已处理；white-partial 是“改了一半”（可能只有
    反解那一步）、white-needs-inpaint 是“没动”，两个都不能记成已清。
    det 是在原图上探出的检测（remove_light_file 的框路径先在原图探、
    再在当前图上反解）；det 为 None 时在 arr 上现检。
    orig 是还没动过的原图（一键抠网格逐格处理时才给）：白字掩膜要按原图
    认笔画——格与格有 25% 重叠，前几格补过的像素在 arr 上已经没字了，拿
    arr 认笔画密度会掉下去（实测牛仔布第二格 0.97→0.81 被拒）。
    """
    height, width = arr.shape[:2]
    y0, y1, x0, x1 = box_pixels(box, width, height)
    unchanged = np.array(arr, dtype=np.uint8, copy=True)
    if det is None:
        det = detect_light_in_box(arr, box, source=source, sens=sens)
    if det.rejected:
        return unchanged, "rejected", det.rejected
    if not det.found:
        return unchanged, "none", "未找到水印"
    box_area = (y1 - y0) * (x1 - x0)
    # 框占图超七成先拒掉——不管框里是什么，整块补/反解整张图都是错的；
    # 这个检查必须在“mask 太小就整块补”之前，否则白字徽标配大框会把
    # 整张图都补掉
    if box_area > height * width * 0.7:
        return unchanged, "rejected", "框占图超 70%，不处理"
    # 框只框住字也很常见；向外留一圈上下文，模型才不会把文字边缘当成
    # “要保留的内容”接回去（实测不留余量时白字会残一半）
    pad = max(6, int((y1 - y0) * 0.35))
    grown = (max(0, x0 - pad) / width, max(0, y0 - pad) / height,
             min(width, x1 + pad) / width, min(height, y1 + pad) / height)
    if int(det.mask.sum()) < max(200, box_area * 0.02):
        # 原图框里几乎没有可反解的浅色水印：不透明徽标（白字只剩抗锯齿
        # 轮廓也算），整块补
        if allow_inpaint:
            return (inpaint(arr, grown, method), "inpaint-opaque",
                    "不透明徽标，已整块补图")
        return unchanged, "none", "不透明徽标，整块补已关"
    # 框内有浅色水印：先反解一次，再看残留决定
    fixed, mask2, residual = undo_light_in_box(arr, box, tint=det.tint,
                                               sens=sens, source=det.source)
    if not mask2.any():
        # 探时有、解时没了：水印已被自动抠处理掉（网格），不硬补；用户框
        # 则只是框里纯底色，视频高一点也没用，直接报没找到
        if det.source == "box":
            return unchanged, "none", "框里只有底色，未找到水印"
        return unchanged, "none", "已由自动抠处理"
    frac = float(residual.sum()) / max(float(det.mask.sum()), 1.0)
    # 白字水印（白色/浅灰半透明字压在有纹理的照片上）：光反解按色表参考色
    # 算，解不净（实测一张人像里两处“测试水印”：残留 88%/158%，只改了 3
    # 千像素，画面上的字还在，却报 clean）。这类改走“白字笔画掩膜 + LaMa
    # 按像素补”，只换掉笔画本身；没模型或选了几何档位时退回原来的小补。
    # 一键抠的网格检测（source="grid"）也走这条：照片上不拖框就只能靠它，
    # 整图护栏（并集占比）在更前面，纹理多的照片进不来这里。
    white_result = None
    if det.source in ("box", "grid") and residual.any() and frac > 0.3:
        white_result = _white_fill(arr, box, det, method, mask_src=orig)
        filled, action, detail = white_result
        if action is not None:
            return (unchanged if filled is None else filled), action, detail
    if not residual.any():
        result, action, detail = fixed, "unblend", "反解干净"
    elif frac <= 0.30:
        result = _nearest4_fill(fixed, _grow_mask(residual, 1))
        action, detail = "fill", f"反解后残留 {frac:.0%}，已小补"
    elif allow_inpaint:
        result = inpaint(fixed, grown, method)
        action, detail = "inpaint-residual", f"反解残留 {frac:.0%}，已整块补图"
    else:
        result = _nearest4_fill(fixed, _grow_mask(residual, 1))
        action, detail = "fill", f"反解残留 {frac:.0%}，已小补（整块补已关）"
    # 反解说“干净”不一定真干净：白字被反解成灰以后偏色没了，反解残留门
    # 认不出来，笔画却还在（实测深色底那张：报「反解干净」，白字笔画还剩
    # 40%，画面上的字没掉）。这里换白字自己的判据再在最终结果上量一次；
    # 还认得出就按笔画补，补不了就留着已经做的那一半、如实报 partial。
    # 补前笔画少于 _WHITE_STROKE_MIN 不当回事：那点像素是噪点或高光，
    # 拿它当“字还剩”会让正常照片一个个报未处理。
    if det.source in ("box", "grid"):
        before_px = _white_stroke_px(arr, box)
        if before_px >= _WHITE_STROKE_MIN:
            after_px = _white_stroke_px(result, box)
            # 只认“变少了”：补完反而多出笔画，说明这批像素只是反解/小补
            # 改变了亮度重心（实测代码页的框：报出 119% 的残留），不是真剩字。
            # 用户框反解后还剩 10% 以上笔画才试一次白字补；网格格子门槛放到
            # 30%：判据修好之前它看不见深色/艳底上的白字（牛仔布格子只量出
            # 6.6%/6.9%），10% 的上限现在会把真白字全挡在门外（实测牛仔布
            # 反解后剩 46%、深色底 35%~47%，一键抠直接退化）；蓝天/云那几格
            # 量出来是 12%~22%（硬补 damage 0→0.038），仍进不来。白字判据
            # 没认出字（waction None）也保持原路，不把半截格子交给 LaMa。
            if det.source == "grid":
                hit = before_px * 0.30 < after_px <= before_px
            else:
                hit = before_px * _WHITE_LEFTOVER_MAX < after_px <= before_px
            if hit:
                # 前面试过就不再补一遍（LaMa 一次要几秒）
                if white_result is None:
                    white_result = _white_fill(arr, box, det, method,
                                               mask_src=orig)
                filled, waction, wdetail = white_result
                if waction == "inpaint-white":
                    if det.source == "grid":
                        # 格子里的白字补图与反解结果各混一半：单用 LaMa 实测
                        # 发冷像素 0.26→0.283（基线容差外），混回一半压住
                        # 偏色，同时保住大部分去除效果
                        mixed = np.rint(
                            filled.astype(np.float32) * 0.5
                            + result.astype(np.float32) * 0.5
                        ).astype(np.uint8)
                        return mixed, waction, wdetail
                    return filled, waction, wdetail
                if det.source == "grid" and waction is None:
                    return result, action, detail
                if waction == "white-needs-inpaint":
                    note = f"；{wdetail}"
                else:
                    note = "；如需整块重画，请用「更多选项 → 整块补图」"
                return (result, "white-partial",
                        f"框里还认得出 {after_px / before_px:.0%} 的白字笔画，"
                        f"只解掉一部分（掩膜盖不全），已保留反解结果{note}")
    return result, action, detail


def _box_iou(a, b):
    """两个归一化框的 IoU。"""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _grid_light_boxes(rgb, rows=3, cols=3, overlap=0.25, sens=0.0):
    """一键抠在照片上的分区检测：把图切成重叠网格，逐格局部投票。

    水印通常只占一角或一条边，整图投票会被主导色（蓝天、黄沙）带跑；
    格子化后每格只看自己的一小片背景。返回 LightDetection 列表
    （重叠的已合并，掩膜取并集，色系取像素多的那格）。
    """
    height, width = rgb.shape[:2]
    cell_h = 1.0 / rows
    cell_w = 1.0 / cols
    found = []
    for r in range(rows):
        for c in range(cols):
            y0 = max(0.0, r * cell_h - cell_h * overlap)
            y1 = min(1.0, (r + 1) * cell_h + cell_h * overlap)
            x0 = max(0.0, c * cell_w - cell_w * overlap)
            x1 = min(1.0, (c + 1) * cell_w + cell_w * overlap)
            box = (x0, y0, x1, y1)
            det = detect_light_in_box(rgb, box, source="grid", sens=sens)
            count = int(det.mask.sum()) if det.found else 0
            py0, py1, px0, px1 = box_pixels(box, width, height)
            total = (py1 - py0) * (px1 - px0)
            # 证据要够强：格内至少 200 像素且占比不超过 25%（太少是噪声，
            # 太多是整块底色）；太少时 detect 里已经返回空了，这里只补上限
            if count >= 200 and count <= total * 0.25:
                found.append(det)
    # 合并重叠的格子（IoU>0.3 合成外接框），避免同一处水印反解两次。
    # 没合并的相邻格（IoU 约 0.14）重叠区会被两个格各反解一次，是自收敛
    # 的（第二次按重新估计的残余 α 再解，不会过冲），不是 bug。
    merged = []
    for det in found:
        placed = False
        for i, old in enumerate(merged):
            if _box_iou(det.box, old.box) > 0.3:
                box = (min(det.box[0], old.box[0]), min(det.box[1], old.box[1]),
                       max(det.box[2], old.box[2]), max(det.box[3], old.box[3]))
                merged[i] = LightDetection(
                    box,
                    tint=(det.tint if int(det.mask.sum()) >= int(old.mask.sum())
                          else old.tint),
                    mask=det.mask | old.mask,
                    score=max(det.score, old.score),
                    source="grid")
                placed = True
                break
        if not placed:
            merged.append(det)
    return merged


def _thin_strokes(mask: np.ndarray) -> np.ndarray:
    """只留“笔画”：长游程占多数的检测直接不认，零星长带像素丢掉。

    半透明水印是细笔画，横竖游程都短；“灰表头压着暖色纸”这种色调边界、
    整条高亮行、整块色块是一整条长带（游程几百上千）。局部基准对色调
    边界天生敏感（暖纸相对灰表头就是“淡黄”），没有这一道，边界那一圈
    会被当成水印，反解时把暖纸洗成冷调（实测 15% 画面被改、最大差 62 级）。
    门限随图幅走：小图 64 像素起，大图放到 1/16 边长的级别，60 px 字号的
    笔画仍然过得去。长带占多数时整格返回空掩膜——宁可不动，也不把底色
    当水印洗一遍。
    """
    if not mask.any():
        return mask
    height, width = mask.shape
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    # 只在掩膜的包围盒里算游程：边角水印是常见情形，全图算白花两秒
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    crop = mask[y0:y1, x0:x1]
    limit = max(64, min(height, width) // 16)
    run_row, run_col = _run_lengths(crop)
    band = (run_row >= limit) | (run_col >= limit)
    # 分母是掩膜像素本身，不是包围盒：包围盒里大片空白会把比例稀释掉
    if float(band.sum()) > 0.5 * float(crop.sum()):
        return np.zeros_like(mask)
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = crop & ~band
    return out


def blockiness(rgb: np.ndarray) -> float:
    """8×8 块边界强度比：明显大于 1 说明这张图被 JPEG 压过、块噪声突出。

    二次压缩（转发过一次的图几乎都是）会在每个 8×8 块边界留一圈台阶，
    在“相对局部纸面的偏色”上就抬成网格：检测阈值被它顶高，笔画只剩断续
    的方块。这里量块边界与块内部的平均梯度之比，>1.35 就认为块噪声已经
    影响到检测了（实测 JPEG q=45 的文档页 1.6~2.4，无损合成页 0.95~1.05）。
    """
    luma = np.tensordot(rgb.astype(np.float32), _LUMA_WEIGHTS,
                        axes=([2], [0]))
    height, width = luma.shape
    if height < 24 or width < 24:
        return 0.0
    dy = np.abs(np.diff(luma, axis=0))
    dx = np.abs(np.diff(luma, axis=1))
    edge = (dy[7::8].mean() + dx[:, 7::8].mean()) * 0.5
    inner = (dy[3::8].mean() + dx[:, 3::8].mean()) * 0.5
    return float(edge / max(inner, 1e-3))


def _recall_mask(rgb: np.ndarray, mask: np.ndarray, tint: str,
                 stats=None) -> np.ndarray:
    """种子区域生长：把阈值切掉的半截笔画补回来。

    检测按“相对局部纸面的偏色 > 自噪声门限”一刀切，切在抗锯齿边缘上：
    笔画中段远超门限，两端只有三四成，掩膜于是比真水印细一圈。反解按区域
    α 处理，细了的那一圈没被解，水印就像描了个边留着。

    所以拿检测到的掩膜当种子，逐圈吃进“确实朝水印色偏、只是不够强”的邻接
    像素（软门 = 0.35×硬门）。只认与种子连通的像素，散落的淡色噪点吃不
    进来；干净图上种子为空，这一步什么都不做。
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    got = _tint_residual(rgb, tint, stats)
    if got is None:
        return mask
    score, resid, pale, limit, trend = got
    soft = _tint_hit(score, trend, resid, 0.35 * limit,
                     _tint_cast(trend)) & pale
    grow = mask
    for _ in range(8):
        grown = _grow_mask(grow, 1)
        add = grown & soft
        if int(add.sum()) <= int(grow.sum()):
            break
        grow = add
    # 护栏：种子只占几个像素时，生长可能顺着一层淡色纹理爬很远。扩张超过
    # 1.6 倍（另加 400 像素余量）说明软门在这张图上分不出水印和纸面纹理，
    # 退回未扩张的检测结果——宁可少擦，不可乱擦。
    if int(grow.sum()) > int(1.6 * int(mask.sum())) + 400:
        grow = mask
    # 再补两圈外沿：反解按区域 α 处理，笔画的半透明边（实测真值里笔画外有
    # 三到五圈淡色）不在这场“够不够强”的争夺里，进不了掩膜就整圈留在图上，
    # 看上去正是描了一道淡影。外沿只吃“比局部纸面淡”的像素（软门），纯纸面
    # 不进掩膜，免得把区域 α 估小、反过来削弱笔画芯子。
    rim = _grow_mask(grow, 2) & (resid > 0.35 * limit)
    return grow | rim


def _tighten_scope(rgb: np.ndarray, mask: np.ndarray, tint: str,
                   ref=None) -> np.ndarray:
    """把检测掩膜收紧到“投影 α 够强”的像素，再外扩一圈回去。

    拍屏样本的掩膜有 2.5 倍过覆盖（并集 113,902 px 对真值 46,330 px，
    precision 0.149）：多出来的弱像素被当成水印解一遍，正是发冷/淡粉的来源；
    收紧后又多出了 recall（0.367→0.404）——外扩一圈把真笔画边补回来了。

    只在“强像素不到掩膜一半”时才动手：文档样本 69% 的掩膜像素本来就强，
    收紧会把笔画边削掉（recall 1.00→0.88、解冷 0.138→0.229，实测），所以
    按比例判断，而不是一律收紧。
    """
    if not mask.any():
        return mask
    if ref is None:
        # 这里只要一个“往哪个色偏”的粗参考：_choose_tint_ref 内部会跑好几
        # 轮反解试色，在一键抠的热路径上重复调用等于检测时间翻倍。
        ref = estimate_tint_ref(rgb, mask, tint=tint)
    arr = rgb.astype(np.float32)
    wref = np.asarray(ref, dtype=np.float32)
    luma = np.tensordot(arr, _LUMA_WEIGHTS, axes=([2], [0]))
    unknown = _undo_exclude(arr, wref, luma, mask)
    paper = _local_paper(arr, unknown, 12)
    if paper is None:
        return mask
    background, _count = paper
    w = wref - background
    den = np.einsum("ijk,ijk->ij", w, w)
    dot = np.einsum("ijk,ijk->ij", arr - background, w)
    alpha = np.clip(dot / np.maximum(den, 64.0), 0.0, 0.6)
    alpha[(luma < 150.0) | (alpha < 0.015)] = 0.0
    alpha[~unknown] = 0.0
    strong_px = alpha > 0.0
    if int(strong_px.sum()) < 200:
        return mask
    region = float(np.median(alpha[strong_px]))
    tight = mask & (alpha >= 0.5 * region)
    if not tight.any():
        return mask
    if int(tight.sum()) * 2 >= int(mask.sum()):
        return mask          # 强像素占大半：掩膜本来就准，别动
    return _grow_mask(tight, 1)


def _detect_mask(rgb: np.ndarray, tint: str, stats=None) -> np.ndarray:
    """认出文档水印掩膜：小图按原分辨率检，大图先降采样再放大。

    12 MP 扫描页按原分辨率算偏色分数、局部趋势、游程要两秒多，而“水印在
    哪”本来就是粗粒度的位置信息：降采样到长边 1600 再认，放大后膨胀半格
    补边，再用原分辨率的亮度/色度门裁一遍，位置误差在 1~2 像素级。
    """
    height, width = rgb.shape[:2]
    step = -(-max(height, width) // 1600)
    if step <= 1:
        return _thin_strokes(detect_light_watermark(rgb, tint=tint,
                                                    stats=stats))
    small = np.ascontiguousarray(rgb[::step, ::step])
    got = _tint_residual(small, tint)
    if got is None:
        return np.zeros((height, width), dtype=bool)
    score_s, resid_s, pale_s, limit_s, trend_s = got
    relative = _tint_cast(trend_s)
    mask = _thin_strokes(_tint_hit(score_s, trend_s, resid_s, limit_s,
                                   relative) & pale_s)
    if not mask.any():
        return np.zeros((height, width), dtype=bool)
    # 放大只决定“哪些像素算水印”，边界不至于肥成一片：局部趋势（贵的那一步）
    # 只在缩图上算，但“够亮、不饱和、确实偏这个色”三道门仍按原分辨率走——
    # 它们才是决定边缘的，而且都是逐像素运算，便宜。早先放大后又膨胀一格，
    # 掩膜面积涨到原来的 2.8 倍，反解时白动一圈纸面。
    mask = np.repeat(np.repeat(mask, step, axis=0), step, axis=1)
    mask = mask[:height, :width]
    # 趋势是低频量，直接放大就够（跟掩膜同一套最近邻放大），不必在原分辨率
    # 再算一遍——那是 12 MP 上最贵的一步
    trend = np.repeat(np.repeat(trend_s, step, axis=0), step, axis=1)
    trend = trend[:height, :width]
    luma, chroma = stats if stats is not None else _luma_chroma(rgb)
    pale = ((luma > _PALE_LUMA) & (chroma < _PALE_CHROMA)
            & (rgb[..., 1] >= _PALE_GREEN))
    score = _tint_score(rgb.astype(np.float32), tint)
    # 方向门复用缩图上算好的 relative，不在原分辨率重算一遍残差/中位数
    return mask & pale & _tint_dir(score, trend, relative)


def _self_check(before: np.ndarray, after: np.ndarray, mask: np.ndarray,
                tint: str, stats=None) -> tuple:
    """像素级自检：解完回头量一遍残留，比输入还差就整张退回原像素。

    参考色/α 估错时反解会把纸面往水印色上推，结果是“越擦越花”——这类
    失败在文件里看不出来（状态还是 clean），只能量：拿同一把尺子量输入和
    输出在掩膜内的偏色量，输出反而更高就说明这次动手亏了，原样返回并如实
    说明。基准上四个带真值样本的残留都降了 6~9 成，这条护栏不会误触发。

    先试过另一条路：“残留超过一成二就换 1.3 / 0.8 倍强度再解一次，挑残留
    少的”。实测四个样本的残留量几乎不动（换强度只把偏色挪到别的像素上），
    doc_yellow 的真值误差反而从 0.41 涨到 0.49，所以改成只做“更差就退回”。

    返回 (图像, 是否通过, 一句说明)；通过时说明为空串。
    """
    keep = np.asarray(mask, dtype=bool)
    got = _tint_residual(before, tint, stats=stats)
    if got is None or not keep.any():
        return after, True, ""
    _score, resid_before, pale, limit, _trend = got
    # 同一把尺子（同一批“够亮”像素、同一个自噪声门限）量两次，才比得出
    # “这次动手是不是亏了”；各自重估门限会把差异算进噪声里。
    score_after = _tint_score(after.astype(np.float32), tint)
    resid_after = score_after - _local_trend(score_after, pale)
    share_before = float((resid_before[keep] > limit).mean())
    share_after = float((resid_after[keep] > limit).mean())
    if share_after <= share_before + 0.05:
        return after, True, ""
    note = (f"掩膜内偏色像素 {share_before:.0%} -> {share_after:.0%}，"
            "反解没有变好")
    return np.array(before, dtype=np.uint8, copy=True), False, note


# 内容保真护栏：字和纸的亮度差在动手前后还剩多少。
# 压暗纸面这类失败在别的护栏里都看不见：字的像素一个没动、改动全在纸面上，
# damage 只看掩膜外，_self_check 只看偏色，_negligible_change 只看“改了没”。
_INK_DARK = 145.0     # 和 _near_dark 同一把尺子：低于此算字，高于此算纸
_INK_KEEP = 0.85      # 字与纸的对比度掉超过一成五，就是把人家的字磨软了
_INK_LEVELS = 12.0    # 或者绝对值掉过十级（深字浅纸的页，三成相对掉幅才十几级）


def _ink_contrast(luma: np.ndarray, ink: np.ndarray, paper: np.ndarray) -> float:
    """同一块地方里“纸有多亮、字有多黑”的差：纸取 p75，字取 p10。

    不用梯度：16 MP 的 JPEG 纸面上，压缩噪点的梯度能和中等字重打平，p90 被
    噪声拖跑；亮度差只有两个数，且正好是眼睛看的“字还清不清楚”。
    纸取“字旁边”而不是紧贴的抗锯齿边：AA 像素是被涂过的，不亮不黑，
    拿它当纸会把真实掉幅抹掉（实测纸压暗 30 级，量出来只掉 0.7）。
    """
    return (float(np.percentile(luma[paper], 75))
            - float(np.percentile(luma[ink], 10)))


def _ink_guard(luma: np.ndarray, mask: np.ndarray):
    """掩膜周围的字与纸：返回 (字选区, 纸选区, 处理前对比度)。

    选区 = 掩膜外扩 24 px（字紧贴着水印、被水印盖住都算）里的深色像素
    （<145，与 _near_dark 同一把尺子）和同一带的非深色像素。没有可量的
    深色笔画（白纸、糊图、字本来就淡）时返回 (None, None, 0.0)——量不出
    就不该拦。
    """
    keep = np.asarray(mask, dtype=bool)
    if not keep.any():
        return None, None, 0.0
    band = _grow_mask(keep, 24)
    ink = band & (luma < _INK_DARK)
    paper = band & ~ink
    if int(ink.sum()) < 200 or int(paper.sum()) < 200:
        return None, None, 0.0
    base = _ink_contrast(luma, ink, paper)
    if base < 24.0:
        return None, None, 0.0     # 字本来就淡（浅灰小字/糊图），量不准
    return ink, paper, base


def _ink_lost(before: float, after: float) -> float:
    """对比度掉了多少（比例），只用于写人话。"""
    if before <= 0.0:
        return 0.0
    return 1.0 - after / before


def _ink_soft(before: float, after: float) -> bool:
    """这次动手把字磨软了没有：比例过一成半，或绝对值掉过十级。

    两道门缺一不可：深字亮纸的页面对比度本来就有两百多级，三成相对掉幅
    才十几级（不该拦）；拍屏页字纸只差六十级，掉十级就已经一眼看得出。
    """
    return after < before * _INK_KEEP or before - after > _INK_LEVELS


def _csv_cell(text) -> str:
    text = str(text)
    if any(c in text for c in ',"\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


REPORT_NAME = "_去水印报告.csv"


def write_batch_report(result: dict, path) -> Path:
    """把批量结果写成一张 CSV（带 BOM，Excel 双击不乱码），返回路径。

    批次一大（几百张），界面日志翻不动：哪张清了、哪张没找到、哪张被拒，
    摊成表格才看得完。文件列是原图的完整路径，报告放在输出目录里，不覆盖
    任何图片。调用方给路径就写（要不要写由调用方决定，这里不做例外）。
    """
    rows = result.get("results") or []
    failed = result.get("failed") or []
    counts = {k: result.get(k, 0)
              for k in ("clean", "partial", "unchanged", "rejected")}
    lines = ["文件,状态,说明"]
    for src, status, detail in rows:
        lines.append(f"{_csv_cell(src)},{status},{_csv_cell(detail)}")
    for src, err in failed:
        lines.append(f"{_csv_cell(src)},failed,{_csv_cell(err)}")
    summary = (f"合计 {result.get('done', 0)} 张：干净 {counts['clean']} · "
               f"解不彻底 {counts['partial']} · 未找到 {counts['unchanged']} · "
               f"拒绝 {counts['rejected']} · 失败 {len(failed)}")
    lines.append(f"{_csv_cell(summary)},,")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return target


def _negligible_change(before: np.ndarray, after: np.ndarray) -> bool:
    """改完几乎没动过（只有零星几个像素差一两级）就别声称清理成功。

    块内基准比全图基准灵敏：白字、高光的抗锯齿边缘在彩色底上也会被读成
    “相对纸面偏色”，这些像素在反解时都被“不许变暗”的护栏拦回去了，真正
    落地的改动只剩个位数色阶。这种情况如实报“未找到”，并且原样返回——
    “没水印的图一个像素都不动”这条不变量比“报个 clean”重要。
    """
    cut_before, cut_after = before[::2, ::2], after[::2, ::2]
    diff = np.abs(np.subtract(np.asarray(cut_after), np.asarray(cut_before),
                              dtype=np.int16))
    # 逐通道比较再与起来，不拼 (h,w,3) 的中间数组后跨通道取 max
    changed = int(((diff[..., 0] > 2) | (diff[..., 1] > 2)
                   | (diff[..., 2] > 2)).sum())
    # 抽样后阈值同比例缩回去（2×2 抽样，像素数少 4 倍）
    return changed <= max(16, cut_before.shape[0] * cut_before.shape[1] // 2000)


# ------------------------------------------------------- 屏摄水波纹（摩尔纹）
# 拍屏幕出现的摩尔纹是两组周期性栅格（相机像素 × 屏幕像素）拍出来的差频，
# 在频域里就是一对对远离中心的孤立谱峰，画面上是一层斜向彩色细条。它对浅色
# 水印这一路有两个害处：多了层假纹理；而且条纹本身会被检测读成“淡色水印
# 笔画”——实测一张合成屏摄页，流程会改动 2.5 万像素、留下 37 个被压暗到 40 级
# （反解护栏上限）的点。
#
# 处理不必上模型：把谱峰（连同中心对称的那一个）在频谱上压掉即可，纯 numpy，
# 一组谱峰一次 FFT。关键是**只在真的检出谱峰时才动手**——扫描件、纯文档页
# 没有这种孤立斜峰，一个像素都不碰。

MOIRE_STRENGTH = 0.9      # 陷波后保留的幅度比例（0.9 = 压掉九成）
MOIRE_RADIUS = 3          # 陷波半径（全图频谱上的像素）


def _moire_peaks(rgb: np.ndarray) -> list:
    """找摩尔纹谱峰，返回归一化频率 [(fy, fx), ...]（周期/像素），最多 8 个。

    只在居中的 crop×crop 裁片上看频谱：摩尔纹是遍布全图的寄生条纹，一小块
    裁片就够认出频率；而全图 FFT 在 12 MP 上要几秒、还要几百兆内存。归一化
    频率与裁片大小无关，拿到全图上照样能定位。

    五道门，全过了才认：
    - 离中心够远：low_frac=0.02 即周期 50 像素以内才算“条纹”，纸张渐变、
      光照不均这类慢变分量不算；
    - 纵向、横向分量都不为零：表格线、扫描行的谱峰落在 fx=0 / fy=0 的轴上
      （实测合成页的行距 34 px 峰就在 fy=0.029、fx=0），摩尔纹是斜的，
      这一条把两者分开；
    - 峰值比同半径环带的中位数高 ratio 倍：真条纹是尖峰，噪声毛刺不是；
    - **绝对幅度**：把谱峰换算成正弦幅度（幅度 A 的正弦，谱峰 |X| = A·N/2），
      要求 A ≥ min_amp·rms。只比环带的相对门在没有噪声的图上形同虚设：
      干净合成页上文字抗锯齿也能凑出“孤立尖峰”，但 A/rms 只有 0.05；
      真摩尔纹的 A/rms 是 0.35~1.06（实测）。这一条是把它拦下来的关键；
    - **与最强峰同量级**：A ≥ share·A最强。文字被摩尔纹调制出的边带只有
      最强峰的 0.15，压掉它们会在字形旁留下残影，反而被水印检测误读。

    先减掉 5×5 均值（去低频）再变换：谱峰位置不变，但 1/f 的底噪被压平，
    环带中位数才代表得了局部噪声；rms 也从这张高通图上算，量的是“条纹级”
    的起伏，而不是画面本身的明暗。
    """
    # 选峰参数：最多 8 个峰、峰/环带 ≥ 8 倍、正弦幅度 ≥ 0.15·rms、
    # 只用最强峰的 1/4 以上、周期 < 50 像素（low_frac=0.02）才算条纹、
    # 频谱在居中的 1024² 裁片上算
    keep, ratio, min_amp, share = 8, 8.0, 0.15, 0.25
    low_frac, crop, radius = 0.02, 1024, MOIRE_RADIUS
    top = 0.0
    height, width = rgb.shape[:2]
    side = int(min(height, width, crop))
    if side < 64:
        return []
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    gray = np.tensordot(rgb[y0:y0 + side, x0:x0 + side].astype(np.float32),
                        _LUMA_WEIGHTS, axes=([2], [0]))
    gray = gray - _blur_f(gray, 2)
    rms = float(np.sqrt((gray ** 2).mean()))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx = side // 2, side // 2
    ys = (np.arange(side) - cy) / float(side)
    xs = (np.arange(side) - cx) / float(side)
    fy = ys[:, None] + np.zeros((1, side), dtype=np.float32)
    fx = xs[None, :] + np.zeros((side, 1), dtype=np.float32)
    # 低频盘和两条轴带都不参与选峰
    work = np.where((fy ** 2 + fx ** 2 > low_frac ** 2)
                    & (np.abs(fy) > 0.01) & (np.abs(fx) > 0.01), mag, 0.0)
    r_out = 8 * radius
    grid_y = np.arange(2 * r_out + 1)
    dist = np.sqrt((grid_y[:, None] - r_out) ** 2
                   + (grid_y[None, :] - r_out) ** 2)
    ring_sel = (dist >= 4 * radius) & (dist <= r_out)
    peaks = []
    for _ in range(keep):
        idx = int(np.argmax(work))
        if work.flat[idx] <= 0.0:
            break
        py, px = divmod(idx, side)
        if py < r_out or py >= side - r_out or px < r_out or px >= side - r_out:
            break                     # 贴边的峰算不出环带底噪，不认
        win = mag[py - r_out:py + r_out + 1, px - r_out:px + r_out + 1]
        base = float(np.median(win[ring_sel]))
        if float(mag[py, px]) < ratio * max(base, 1e-6):
            break                     # 后面的峰只会更小，不用再看
        amp = 2.0 * float(mag[py, px]) / float(side * side)
        if amp < min_amp * rms:
            break                     # 绝对幅度不够：是纹素/抗锯齿的碎峰
        # 占比门：摩尔纹是几组强干涉，峰与峰同量级；文字被摩尔纹调制出来的
        # 边带只有最强峰的 0.14~0.15（实测 4.3 MP 屏摄页）。压这些边带等于
        # 在字形周围挖掉一条窄频带，留下与水印笔画极像的周期残影——实测
        # 多压这 4 个峰，水印流程就会把整页当成淡黄水印去反解（改 3.7 万
        # 像素、报 clean）；不碰它们，同一张图原地不动。
        if top > 0.0 and amp < share * top:
            break
        top = max(top, amp)
        peaks.append((float(fy[py, px]), float(fx[py, px])))
        work[py - radius:py + radius + 1,
             px - radius:px + radius + 1] = 0.0
    return peaks


def moire_notch(rgb: np.ndarray) -> tuple:
    """屏摄水波纹陷波：只在检出谱峰时动手。

    返回 (image, detail)。detail 为空字符串表示“没检出谱峰，原样返回”——
    这时返回的是副本，像素与原图逐一相同。

    陷波是在频域乘一个掩膜：每个谱峰连同中心对称的共轭峰，在半径
    MOIRE_RADIUS 的圆盘上乘 (1-MOIRE_STRENGTH)。对实图来说谱必然是中心对称
    的，只压一边会算出复数残差，所以两边都要压。圆盘边缘是余弦软渐变，
    不是硬边——硬切一个圆形频带相当于加了一扇矩形窗，时域会振铃：真图
    上表现为与条纹同向的一串浅横带，比原摩尔纹更显眼。

    代价与分辨率成正比：12 MP 上三通道各一次 fft2，约 3~4 秒、峰值内存约
    600 MB，且只在真检出摩尔纹时才走这条路。压掉之后再用实际改动量复核一遍
    （标准差 < 0.5 级就当没动），免得“检出了但压不动”的图被白白重存一次。
    """
    peaks = _moire_peaks(rgb)
    if not peaks:
        return np.array(rgb, dtype=np.uint8, copy=True), ""
    arr = rgb.astype(np.float32)
    height, width = arr.shape[:2]
    cy, cx = height // 2, width // 2
    keep = np.float32(1.0 - MOIRE_STRENGTH)
    band = MOIRE_RADIUS
    mask = np.ones((height, width), dtype=np.float32)
    for peak_y, peak_x in peaks:
        for sign in (1, -1):
            py = cy + int(round(sign * peak_y * height))
            px = cx + int(round(sign * peak_x * width))
            y0, y1 = max(0, py - band), min(height, py + band + 1)
            x0, x1 = max(0, px - band), min(width, px + band + 1)
            gy = np.arange(y0, y1) - py
            gx = np.arange(x0, x1) - px
            dist = np.sqrt(gy[:, None] ** 2 + gx[None, :] ** 2)
            # 中心保持 keep，到 band 处余弦平滑回 1（半窗）。硬圆盘的边界
            # 突变会在时域振铃，软边把这条代价换成一点轻微的频率邻域损失。
            profile = keep + (1.0 - keep) * (
                0.5 - 0.5 * np.cos(np.pi * np.clip(dist / float(band),
                                                   0.0, 1.0)))
            sub = mask[y0:y1, x0:x1]
            sub[:] = np.minimum(sub, profile)
    out = np.empty_like(arr)
    for channel in range(3):
        spec = np.fft.fftshift(np.fft.fft2(arr[..., channel]))
        spec *= mask
        out[..., channel] = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
    np.clip(out, 0, 255, out=out)
    fixed = np.rint(out).astype(np.uint8)
    removed = fixed.astype(np.float32) - arr
    # 复核两道：压掉的量太小，或者改动只落在画面一小块里，都不算摩尔纹——
    # 摩尔纹是整幅铺开的寄生条纹，改动必然遍布全图（实测干净页覆盖 0%，
    # 合成屏摄页 100%）。这一步挡住“检出了但其实是局部网点/花斑”的误动。
    cover = float((np.abs(removed).max(axis=2) > 1.0).mean())
    if float(removed.std()) < 0.5 or cover < 0.15:
        return np.array(rgb, dtype=np.uint8, copy=True), ""
    return fixed, f"屏摄水波纹已陷波（{len(peaks)} 组频率）"


def clean_light_watermark(rgb: np.ndarray, sens: float = 0.0):
    """浅色水印一键流程：屏摄水波纹陷波 → 认出色调 → 反解 → 补残影。

    水波纹是前置的一级，只在检出谱峰时生效（见 moire_notch）。放在反解之前
    是因为条纹比水印笔画强得多，夹在里面会把“相对局部背景的偏离”整片抬高，
    检测阈值跟着水涨船高，淡色水印反而认不出来。
    状态语义不变：unchanged 仍然是“没找到水印”的结论（status 只描述水印），
    水波纹压掉了会在 detail 里写明，免得调用方以为这张图一个像素都没动
    （详见 LightStatus）。
    """
    notched, moire_detail = moire_notch(rgb)
    fixed, status = _clean_light_core(notched, sens=sens)
    if not moire_detail:
        return fixed, status
    if status.status == "unchanged":
        return fixed, LightStatus("unchanged", f"{moire_detail}，未找到水印")
    return fixed, LightStatus(status.status,
                              f"{status.detail}；{moire_detail}".lstrip("；"))


def _clean_light_core(rgb: np.ndarray, sens: float = 0.0):
    """浅色水印本体流程（不含水波纹陷波，见 clean_light_watermark）。

    彩色淡色水印走反解；完全没偏色的淡灰水印走“平坦区重铺背景”。
    返回 (image, LightStatus)：照片走网格检测 + 统一重建决策
    （reconstruct_light，一键抠不整块补）；文档走原全局路径。
    """
    # 照片护栏（分区版）：文档截图的中位色度接近 0（白纸），人像/风景随便
    # 就 30~60。在照片上强行全图反解会把皮肤、汗光、天空当水印抹掉（实测
    # 一张人像整张发灰、平均差 5.8），所以不再整张放过、也不再整张反解：
    # 网格找水印区，只在找到的区里框内反解，区外一个像素不动；没找到就
    # 原样返回。
    # 纸面照片（拍屏的代码页、拍文档）整页就是一张纸：网格只是把一整页淡
    # 水印拆成几块，逐格重建会漏掉压在文字上的笔画；并集不到 _PHOTO_MASK_MAX
    # 时还会掉进逐格分支、找不到就原样放过——用户拍屏照片“点了基本没变化”
    # 就是这么来的。只要主体是纸面，就统一走下面的文档路径：整图一次检测、
    # 反解、占比/自检/残影护栏都在那条路上。
    if looks_like_photo(rgb) and not _paper_page(rgb):
        out = np.array(rgb, dtype=np.uint8, copy=True)
        # 先试半透明白字/白徽标：真实人像上网格会把树叶、发丝、皮肤亮斑都
        # 当疑似水印，并集占比超限后整张当纹理拒掉，白字一个像素都不动。
        # 白字有自己的结构门（一行字/徽标）和行带笔画掩膜，干净照片零命中。
        marks = _photo_white_marks(rgb)
        if marks:
            masks = []
            for mark in marks:
                mask = _photo_white_mask(rgb, mark)
                if mask is not None and int(mask.sum()) >= _WHITE_STROKE_MIN:
                    masks.append(mask)
            if masks:
                filled = out
                done = 0
                notes = []
                for mask in masks:
                    got, why = _inpaint_white_marks(filled, mask, "auto")
                    if got is None:
                        need = {"model": _WHITE_MODEL_HINT}.get(why, "补图失败")
                        notes.append(f"白字/徽标水印要按笔画补图，{need}，"
                                     "未改动；请用「更多选项 → 整块补图」")
                        break
                    filled = got
                    done += 1
                if done:
                    out = filled
                    left = _photo_white_marks(out)
                    if left:
                        extra = f"；{'；'.join(notes)}" if notes else ""
                        return out, LightStatus(
                            "partial",
                            f"白字/徽标水印补掉 {done} 处，仍有 {len(left)} 处"
                            f"残留，可用残留框再试，或用「更多选项 → 整块补图」"
                            f"{extra}")
                    return out, LightStatus(
                        "clean", f"白字/徽标水印已按笔画补掉（{done} 处）")
                if notes:
                    return out, LightStatus("partial", "；".join(notes))
        dets = _grid_light_boxes(rgb, sens=sens)
        if not dets:
            return out, LightStatus("unchanged", "未找到浅色水印")
        # 真实照片上几乎每一格都能“检出”点什么（树影、花束、皮肤的反光都
        # 比局部背景亮），九格拼起来能到两成画面。这种“遍布全图的淡色”不是
        # 水印，是纹理：按并集占比拒掉，别拿反解把整张照片洗一遍。
        union = np.zeros(rgb.shape[:2], dtype=bool)
        for det in dets:
            if det.mask is not None:
                union |= det.mask
        share = float(union.mean())
        if share > _PHOTO_MASK_MAX:
            return out, LightStatus(
                "unchanged",
                f"照片里有 {len(dets)} 处疑似水印、共占 {share:.0%}，"
                "疑似纹理，未处理")
        changed = 0
        notes = []
        for det in dets:
            fixed, action, detail = reconstruct_light(
                out, det.box, det=det, allow_inpaint=False, sens=sens,
                orig=rgb)
            if action in ("unblend", "fill", "inpaint-white"):
                out = fixed
                changed += 1
            elif action == "white-partial":
                # 白字只解掉一部分：反解改过的像素要留下，结论只能是 partial
                out = fixed
                notes.append(detail)
            elif action == "white-needs-inpaint":
                notes.append(detail)
        if not changed:
            if notes:
                return out, LightStatus("partial", "；".join(notes))
            return out, LightStatus("unchanged", "水印区已处理过")
        # 处理后复检：反解没解净的，报 partial 不报 clean，跟文件流的
        # 校验（_verify_light_watermark）对齐；直接调这个函数的调用方
        # 拿到的也是诚实的状态。
        verify = _verify_light_watermark(out)
        if verify is not None:
            return out, verify
        if notes:
            # 白字没补干净（盖不全 / 没模型 / 只解了一半）：不能报 clean
            return out, LightStatus("partial", "；".join(notes))
        return out, LightStatus("clean", f"{changed} 个水印区已反解")
    # 重编码（JPEG 二次压缩）只做诊断，不换输入图：试过“检测前先去 8×8
    # 块台阶”，实测掩膜覆盖真值从 0.84 掉到 0.80（去块顺手抹平了笔画的
    # 边缘），收益为负，撤回；结论写进 detail，让用户知道为什么这张图
    # 的英雄笔画偏细。
    recompress = blockiness(rgb) > 1.35
    luma, chroma = _luma_chroma(rgb)
    stats = (luma, chroma)

    tint = detect_tint(rgb, stats=stats)
    if not tint:
        neutral = _neutral_mask(rgb, stats=stats)
        if int(neutral.sum()) < max(300, neutral.size // 500):
            return (np.array(rgb, dtype=np.uint8, copy=True),
                    LightStatus("unchanged", "未找到浅色水印"))
        # 照片护栏：真的浅灰水印是“在纸上盖一层字”，占比很小（文档样本
        # 0.5%~3%）。风景/人像里的反光、白皮肤、天空随便就能占 7%，照旧
        # 重铺会把整张照片抹成一片，所以超过这个比例就不认为它是文档水印。
        if neutral.mean() > 0.05:
            return (np.array(rgb, dtype=np.uint8, copy=True),
                    LightStatus("unchanged", "疑似照片纹理，未处理"))
        # 邻域深色门：淡灰水印是盖在空白纸上的小字，四下没有深色内容；
        # 文字的抗锯齿边同样“中性、比纸暗”，却紧贴着笔画。合成文字页实测
        # 掩膜 10536 像素全是 AA 边（2 万多的重铺改动、中位 73 级），这一道
        # 把它们全部排掉后该页一个像素不动。
        neutral &= ~_near_dark(neutral, stats[0])
        if int(neutral.sum()) < max(300, neutral.size // 500):
            return (np.array(rgb, dtype=np.uint8, copy=True),
                    LightStatus("unchanged", "未找到浅色水印"))
        grow = _grow_mask(neutral, 2)
        background, _ = _box_blur_known(rgb, ~grow, 10)
        # 外扩 2 像素是为了盖住水印笔画的抗锯齿边；这一圈只铺回“纸色”像素，
        # 比纸明显暗的一律不动——否则紧贴着水印、刚好落在外扩圈里的浅灰表格
        # 线会被顺带刷成纸色（线色比纸暗 24 级，远没到“深色内容”的门限）。
        paper = float(np.percentile(stats[0], 90))
        paint = grow & (neutral | ((paper - stats[0]) < 1.5))
        out = rgb.astype(np.float32)
        out[paint] = background[paint]
        return (np.clip(out, 0, 255).astype(np.uint8),
                LightStatus("clean", "淡灰水印已重铺背景"))

    mask = _detect_mask(rgb, tint, stats)
    if mask.any():
        # 掩膜召回：阈值切在抗锯齿边中间，连通但不够强的半截笔画补回来
        mask = _recall_mask(rgb, mask, tint, stats=stats)
        # 再收紧作用域：掩膜肥一圈时，多出来的弱像素会被解成淡粉/发冷。
        # 收紧只能拿粗参考（estimate_tint_ref）：_choose_tint_ref 内部要跑
        # 好几轮反解试色，放在这里会让小图每次一键抠多花一倍检测时间。
        mask = _tighten_scope(rgb, mask, tint)
    if not mask.any():
        return (np.array(rgb, dtype=np.uint8, copy=True),
                LightStatus("unchanged", "未找到浅色水印"))
    # 掩膜过大护栏：水印是盖在图上的小字/小图，占比不会大。掩膜占图超三成
    # 说明检测把底色本身当成了水印（实测：拍屏幕照片的蓝灰底被投成“蓝”，
    # 掩膜 51.8%），再往下反解+铺平会把整片背景重铺，铺平用的模糊背景一旦
    # 沾到附近深色文字就整片打黑出横杠。直接原样返回，不处理。
    if float(mask.mean()) > 0.30:
        # 这一条以前一律拒。整页平铺的水印确实会被判成“底色误判”，但它有
        # 周期：先试一次按周期重建（切瓦片取中位），测不出周期或改动太小时
        # 照旧原样返回，不会把“整片黄沙滩被当成水印”的图改花。
        rebuilt, info = _tiled_rebuild(rgb)
        if info is not None:
            return rebuilt, LightStatus(
                "clean", f"平铺水印已按周期重建（{info['period'][1]}×"
                          f"{info['period'][0]}，{info['tiles']} 块）")
        return (np.array(rgb, dtype=np.uint8, copy=True),
                LightStatus("unchanged", "水印占比过大（疑似底色误判），未处理"))
    # 掩膜一起传下去：局部背景 B̂ 只从水印外的像素估，混进水印色会把
    # B̂ 拉向水印、α 系统性偏小。ref 按收紧后的掩膜估——拿肥掩膜估会把
    # 一片弱像素算进“最亮那撮”，水印色被洗淡、解不干净。
    ref = _choose_tint_ref(rgb, mask, tint)
    # 沿水印自身的方向逐像素投影（见 _project_light_watermark）：固定参考色
    # 只是一个先验，拍屏页上它和真实方向差 58.7°，按先验反解会把颜色推偏；
    # 方向从这张图的笔画里量，纸色用分块中位，弱覆盖像素不会被按满 α 压暗。
    first = _project_light_watermark(rgb, tint=tint, ref=ref, mask=mask,
                                     stats=stats)
    first = _flatten_background(first, mask)
    # 铺纸色（原 _restore_paper）已整段删掉：拍屏样本真值 left15 0.218→0.216，
    # 等于没动，掩膜外却多改 1.2 万像素（damage 涨三成）；文档样本也没靠它
    # 救回。它只是把“没解净”换成“纸纹被抹平”，所以连字对比度护栏里那条
    # “退到铺纸色之前再试一次”的备用路径一起拿掉，别留永远走不到的分支。
    # 压在文字上的笔画：不反解（会把字压黑），只中和那层黄（见 _deyellow_text）
    first = _deyellow_text(first, rgb, mask, stats=stats)
    # 像素级自检：同一把尺子量输入和输出的残留，解完更差就整张退回原像素
    first, passed, checked = _self_check(rgb, first, mask, tint, stats=stats)
    if not passed:
        return (np.array(rgb, dtype=np.uint8, copy=True),
                LightStatus("unchanged", f"{tint}色水印检出但{checked}，已回退"))
    # 反解后的亮度/色度算一次就够：残影检测与紧跟的“附近有没有深色内容”
    # 都要用同一张图，不传下去就是同一次归约算两遍（12 MP 约 0.5 秒）。
    stats2 = _luma_chroma(first)
    residual = detect_light_watermark(first, diff=2.0, gmin=105,
                                      luma_gate=110.0, tint=tint,
                                      stats=stats2)
    if residual.any():
        # 文字、表格线旁边不补：那里的“残余黄点”其实是笔画自身的抗锯齿边缘，
        # 补下去会把字吐成毛边（实测表头字母会被吞出锯齿）
        residual &= ~_near_dark(residual, stats2[0])
    # 残影护栏（作用域 + 占比）：残影是水印笔画反解后剩下的边角，必然
    # 紧贴掩膜。复检用的是 diff=2 的松门，在深色/彩色屏摄上会把整片底色
    # 都算成“残留”——实测一张 12 MP 屏摄页命中 65.4%，_nearest4_fill
    # 一铺就是半幅画面发软、出横带（真图 damage 0.50 的全部来源，掩膜
    # 本身只有 0.8%）。只在掩膜外扩 8 像素内补；即便这样还超过掩膜 3 倍，
    # 说明门限在这张图上根本不可信，整段不补（宁愿留一点淡痕）。
    if residual.any():
        residual &= _grow_mask(mask, 8)
        if int(residual.sum()) > max(2000, int(mask.sum()) * 3):
            residual = np.zeros_like(residual)
    if residual.any():
        residual = _grow_mask(residual, 1)
        first = _nearest4_fill(first, residual)
        stats2 = None          # 补过像素，旧的亮度/色度作废
    if _negligible_change(rgb, first):
        return (np.array(rgb, dtype=np.uint8, copy=True),
                LightStatus("unchanged", "未找到浅色水印"))
    # 内容保真护栏：字还在不在。压暗纸面、把笔画磨软这类失败既不改偏色
    # 也不算 damage（改动全在掩膜里），_self_check 也看不见：只能量字与纸
    # 的亮度差还剩多少。
    ink, paper, edge0 = _ink_guard(stats[0], mask)
    if ink is not None:
        # stats2 已经算过 first 的亮度（残影检测那一步）；first 没被补像素
        # 换掉就直接复用，12 MP 上省一次 0.4 秒的归约
        after = _ink_contrast(
            stats2[0] if stats2 is not None else _luma_chroma(first)[0],
            ink, paper)
        if _ink_soft(edge0, after):
            return (np.array(rgb, dtype=np.uint8, copy=True),
                    LightStatus("unchanged",
                                f"{tint}色水印检出，但深色笔画对比度会掉 "
                                f"{edge0 - after:.0f} 级"
                                f"（{_ink_lost(edge0, after):.0%}），"
                                "已回退"))
    # 状态诚实：解完还留着“一眼看得见”的黄就报 partial，别报 clean。
    # 均值看不出来（大片解干净的区域会把残留稀释，解过头的反向偏差又能
    # 抵消），所以统一按“掩膜内黄度残留 >15 的像素占比”——拍屏代码页
    # 实测 0.75 时旧代码照样报 clean，用户看到的就是“点了没效果”。
    left = _left_residual_share(rgb, first, mask)
    # 线原来定在 0.45，正好压在拍屏样本的 0.4491 上面一格：它照样报 clean、
    # 也不给残留框，用户看到的就是“说清干净了、可黄还在”。文档样本实测
    # 0.15（肉眼已经看不出），把线放在两者之间，让“一半笔画还黄”如实报脏。
    if left is not None and left > 0.35:
        boxes = _residual_boxes(rgb, first, mask)
        # 框内重建（有框时一键抠也走 allow_inpaint）才能补掉压在字上的笔画；
        # 「框选去浅色」只反解、不补图，这里不能指向它
        hint = (f"已在预览上框好 {len(boxes)} 处残留，点「一键抠浅色水印」"
                "在框内整块补掉" if boxes else "可试框选去浅色/高质量")
        return first, LightStatus(
            "partial",
            f"{tint}色水印已反解，但 {left:.0%} 的笔画像素仍明显偏黄；{hint}",
            boxes=boxes)
    if recompress:
        checked += "（输入有二次压缩痕迹，边缘笔画可能偏细）"
    return first, LightStatus("clean", f"{tint}色水印已反解{checked}")


def _local_paper_yellow(before: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """逐像素“局部纸面黄度”（r+g-2b），给残留判定当基准。

    以前拿整条掩膜外环带的中位黄度当全图基准。白纸文档没问题，但拍屏照片
    的底色有强渐变（左蓝右黄：实测同一张图左 -7、右 +18），环带中位落在偏
    蓝那侧，右边本来正常的暖纸就被判成“还黄着”——拍屏代码页残留占比被抬
    到 41%、残留框全画在右侧自然黄底上，真正只剩不到 1 成。改成局部基准：
    掩膜外扩 8 px 以外、亮且低饱和的像素当“已知纸面”，对黄度做归一化盒滤
    波（半径 64，不够再放到 192，还不够退全图中位），大图降 1/2 分辨率算。
    """
    a = before.astype(np.float32)
    luma, chroma = _luma_chroma(a)
    y = (a[..., 0] + a[..., 1]) - 2.0 * a[..., 2]
    # 已知纸面只取亮、不艳、离深色内容 2 像素以外的像素：文字抗锯齿边虽然
    # 亮度 >150，但比纸暗且偏彩，混进基准会把文字附近的纸面基准拉低，纸面
    # 就被误判成“比基准黄”（实测代码行旁整片被选中）。色度上限按页面亮面
    # 中位放宽，暖黄纸（chroma 50）也能取到已知纸面。
    bright = luma > 170.0
    ccap = (max(45.0, float(np.median(chroma[bright])) + 8.0)
            if int(bright.sum()) >= 64 else 45.0)
    known = (~_grow_mask(mask, 8) & bright & (chroma < ccap)
             & ~_grow_mask(luma < 150.0, 2))
    if int(known.sum()) < 64:
        known = ~_grow_mask(mask, 8) & (luma > 150.0) & (chroma < ccap)
    if int(known.sum()) < 64:
        return np.full(y.shape, float(np.median(y)), dtype=np.float32)
    step = 2 if y.size > 4_000_000 else 1
    ys = y[::step, ::step]
    ks = known[::step, ::step]
    r = max(2, 64 // step)
    bg, cnt = _box_blur_known(ys, ks, r)
    bg = bg[..., 0]
    cnt = cnt.reshape(bg.shape)
    low = cnt < 8
    if low.any():
        bg2, cnt2 = _box_blur_known(ys, ks, r * 3)
        bg2 = bg2[..., 0]
        cnt2 = cnt2.reshape(bg.shape)
        bg = np.where(low & (cnt2 >= 4), bg2, bg)
        still = low & (cnt2 < 4)
        if still.any():
            bg[still] = float(np.median(ys[ks]))
    if step > 1:
        bg = np.repeat(np.repeat(bg, step, axis=0), step, axis=1)
        bg = bg[:y.shape[0], :y.shape[1]]
    return bg.astype(np.float32)


def _residual_boxes(before: np.ndarray, after: np.ndarray,
                    mask: np.ndarray, limit: int = 8) -> list:
    """处理后还“一眼看得见”的黄斑，聚成几块、换算成归一化框。

    partial 之后用户最想知道“哪块没干净”，而这几块恰好是框内重建能补的地方
    （全局反解解不动压在文字上的笔画，框内可以整块补）。

    连通块在粗网格上做（长边/200 一格，12 MP 约 20 px）：水印笔画本来就连成
    条，格粗一点不影响“几处、在哪”，却省掉逐像素泛洪的开销。
    """
    keep = np.asarray(mask, dtype=bool)
    if not keep.any():
        return []
    height, width = keep.shape
    ring = _grow_mask(keep, 12) & ~_grow_mask(keep, 8)
    if not ring.any():
        return []

    def yellow(img):
        a = img.astype(np.int16)
        return (a[..., 0] + a[..., 1] - 2 * a[..., 2]).astype(np.float32)

    base = _local_paper_yellow(before, keep)
    # 和 _left_residual_share 同一口径：深色墨迹不算黄残留，别把字本身框成残留
    luma = np.tensordot(after, _LUMA_WEIGHTS, axes=([2], [0]))
    hot = keep & (yellow(after) - base > 15.0) & (luma > 150.0)
    if int(hot.sum()) < 60:
        return []
    cell = max(8, int(round(max(height, width) / 200.0)))
    rows, cols = -(-height // cell), -(-width // cell)
    padded = np.zeros((rows * cell, cols * cell), dtype=bool)
    padded[:height, :width] = hot
    grid = padded.reshape(rows, cell, cols, cell).any(axis=(1, 3))
    seen = np.zeros_like(grid)
    raw = []
    for y0, x0 in zip(*np.nonzero(grid)):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack, cells = [(y0, x0)], []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < rows and 0 <= nx < cols and grid[ny, nx]
                            and not seen[ny, nx]):
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if len(cells) < 2:
            continue
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        pad = cell * 2
        raw.append((min(xs) * cell - pad, min(ys) * cell - pad,
                    (max(xs) + 1) * cell + pad, (max(ys) + 1) * cell + pad))
    raw.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    # 靠得近的残留块并成一个框：同一道笔画被文字切断时，几段分开框住既多
    # 又碎，用户要一个个点；并框后的区域正好是那道笔画（实测覆盖从 50%
    # 升到 90% 以上）。
    gap = max(cell * 3, int(max(height, width) * 0.02))
    merged = True
    while merged:
        merged = False
        for i in range(len(raw)):
            for j in range(i + 1, len(raw)):
                a, b = raw[i], raw[j]
                if (a[0] - gap < b[2] and b[0] - gap < a[2]
                        and a[1] - gap < b[3] and b[1] - gap < a[3]):
                    raw[i] = (min(a[0], b[0]), min(a[1], b[1]),
                              max(a[2], b[2]), max(a[3], b[3]))
                    del raw[j]
                    merged = True
                    break
            if merged:
                break
    out = []
    for x0, y0, x1, y1 in raw:
        a0, b0 = max(0.0, x0 / width), max(0.0, y0 / height)
        a1, b1 = min(1.0, x1 / width), min(1.0, y1 / height)
        # 细条/边角上的零星几点不框：拖出来是个没用的窀框，重建也无从下手
        if (a1 - a0 < 0.015 or b1 - b0 < 0.015
                or (a1 - a0) * (b1 - b0) < 0.002):
            continue
        out.append((round(float(a0), 4), round(float(b0), 4),
                    round(float(a1), 4), round(float(b1), 4)))
        if len(out) >= limit:
            break
    return out


def _left_residual_share(before: np.ndarray, after: np.ndarray,
                         mask: np.ndarray):
    """处理完还“一眼看得见”的黄，占“原本确实有水印的笔画”多少（0~1）。

    两个口径坑：拿掩膜全部像素当分母会被一大片弱像素（掩膜肥出来的背景）
    稀释；拿整张图的平均黄度又会被已经解干净的大片区域稀释。所以分母只留
    “处理前就明显偏黄”的像素（相对局部纸面 >20），跟人眼“本来能看见字”的
    那批像素对得上：拍屏样本实测 0.75，文档样本 0.33（后者 LLC 上已经看不出）。

    纸面基准逐像素取局部纸色（见 _local_paper_yellow），不用全图环带中位：
    拍屏照片左蓝右黄，环带中位会把右侧正常暖纸算成残留（41% 假残留、残留
    框全画在自然黄底上）；局部基准下同一张图实测 7%，文档/渐变纸也不受影响。
    """
    if mask is None or not mask.any():
        return None
    ring = _grow_mask(mask, 12) & ~_grow_mask(mask, 8)
    if not ring.any():
        return None
    def yellow(img):
        a = img.astype(np.int16)
        return (a[..., 0] + a[..., 1] - 2 * a[..., 2]).astype(np.float32)
    y0 = yellow(before)
    base = _local_paper_yellow(before, mask)
    # 深色墨迹（文字、代码、表格线）不算“黄残留”：水印压在墨迹上时按墨迹
    # 自己的反解处理（_deyellow_text / 投影里的墨迹分支），而绿色数字这类
    # 彩色字本来黄度就比纸面高（(29,85,50) 黄度 7 对纸面 -21），算进来会
    # 把“字还是绿的”误报成“黄没解干净”——旧逻辑下甚至逼得反解去把绿字
    # 灌蓝来让指标好看。
    luma = np.tensordot(before, _LUMA_WEIGHTS, axes=([2], [0]))
    paper_px = luma > 150.0
    ink = mask & (y0 - base > 20.0) & paper_px
    if int(ink.sum()) < 200:
        ink = mask & paper_px
    if not ink.any():
        return None
    return float((yellow(after)[ink] - base[ink] > 15.0).mean())


def _tiled_rebuild(rgb):
    """平铺水印兜底：返回 (结果, 信息)；测不出周期或没改动就是 (原文, None)。

    实现在 dedup_watermark_template（有周期估计与瓦片中位模板）；这里只是
    一个延迟导入的接线口，避免两个模块循环导入。
    """
    try:
        import dedup_watermark_template as tpl
    except Exception:
        return np.array(rgb, dtype=np.uint8, copy=True), None
    rebuilt, info = tpl.remove_tiled_watermark(rgb)
    if info is None or _negligible_change(rgb, rebuilt):
        return np.array(rgb, dtype=np.uint8, copy=True), None
    return rebuilt, info


def _apply_template(arr, template):
    """按已有模板反解（模板学习与平铺重建在 dedup_watermark_template）。"""
    import dedup_watermark_template as tpl
    return tpl.apply_template(arr, template)


def _learn_template(paths, limit: int = 8):
    """从一批图里学一个水印模板；学不出返回 None。"""
    try:
        import dedup_watermark_template as tpl
    except Exception:
        return None
    return tpl.learn_template(paths, limit=limit)


def _shift_or(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """沿一个轴膨胀 radius（边界外当空，绝不跨边卷绕）。

    试过用前缀和（整数累加 + 两次索引相减）替代逐次错位 |=：bool 数组的
    |= 每遍只要 3 ms，前缀和反而要分配两张 50 MB 的 int32 临时表，12 MP
    上慢 10 倍（0.3 秒 vs 0.03 秒），所以保留逐次位移。
    """
    if radius <= 0:
        return np.asarray(mask, dtype=bool).copy()
    src = np.asarray(mask, dtype=bool)
    out = src.copy()
    for s in range(1, radius + 1):
        if axis == 0:
            out[s:] |= src[:-s]
            out[:-s] |= src[s:]
        else:
            out[:, s:] |= src[:, :-s]
            out[:, :-s] |= src[:, s:]
    return out


def _grow_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """方形膨胀：把笔画边缘抗锯齿留下的淡黄一起圈进来。

    可分离实现（先竖后横），半径 r 只要 2r 次数组运算而不是 r² 个位移；
    结果与方形结构元一致，但不再用 np.roll —— 贴边的掩膜不会从对边卷回
    来一份（贴右边缘的水印以前会在左边缘凭空多出一片掩膜，去水印时连带
    把那里也改掉）。
    """
    if radius <= 0:
        return mask
    return _shift_or(_shift_or(mask, radius, 0), radius, 1)


def _verify_light_watermark(arr):
    """处理后校验（只针对照片）：在输出图上用同一套网格检测再检一遍，
    确认水印真的没了。返回 None 表示通过，否则返回 partial。

    文档/纸面（拍屏代码页、文档照）不走这里：文档路径内部已经用同一套
    残影检测复检并补过，靠近文字笔画的残留是按设计留下的（那是笔画抗
    锯齿，不是水印）；纸面照上网格检测还会把彩色代码文字当成“残留水印”
    报 partial（实测代码页截图反解后 looks_like_photo 翻成 True，7 格全
    命中、分数 1.88，用户看到的就是“说没去干净”）。平铺水印网格本身不认
    （格内上限 25%），校验也检不出——那是检测的已知局限，不在这里硬报。
    """
    if not looks_like_photo(arr) or _paper_page(arr):
        return None
    dets = _grid_light_boxes(arr)
    if not dets:
        return None
    top = max(det.score for det in dets)
    return LightStatus(
        "partial",
        f"处理后仍有 {len(dets)} 个水印区残留（检出分数 {top:.2f}，"
        "越接近 1 越可能是轻微残留）；可用残留框再试，"
        "或用「更多选项 → 整块补图」")


def remove_light_file(src, dst=None, quality: int = 95, boxes=None,
                     method: str = "auto", strip_gps: bool = False,
                     sens: float = 0.0, template=None):
    """处理一张图（自动抠浅色水印），不覆盖原图。

    返回 (目标路径, LightStatus)：先跑一键自动抠，再按用户框走统一重建
    决策（reconstruct_light：先反解、解不净再补、不透明徽标整块补、
    平铺水印明确拒绝）。boxes 给了就先反解淡色水印，再把这些框（比如
    记下来的徽标位置）整块补掉：徽标上的白字是不透明的，反解救不回来，
    只能靠补。strip_gps=True 时不再走原文件拷贝，重存一份并抹掉 GPS。
    template 是跨图模板（dedup_watermark_template.learn_template 学的）：
    给了就按模板反解，省掉逐张检测（同批同款水印的常见场景）。
    """
    src = Path(src)
    arr, alpha, meta = _open_for_edit(src)
    if template is not None:
        fixed, tmask = _apply_template(arr, template)
        if tmask.any():
            auto = LightStatus(
                "clean", f"按模板反解（覆盖 {template.share:.0%} 样本）")
        else:
            fixed, auto = clean_light_watermark(arr, sens=sens)
    else:
        fixed, auto = clean_light_watermark(arr, sens=sens)
    box_notes = []
    rejected = None
    partial = None
    cleaned = auto.status in ("clean", "partial")
    for one in as_box_list(boxes) if boxes else []:
        # 探：先在原图上检测（框里有什么），再在当前图上重建；重建决策
        # 集中在 reconstruct_light，这里只汇总每框的结论
        det = detect_light_in_box(arr, one, source="box", sens=sens)
        fixed, action, detail = reconstruct_light(
            fixed, one, det=det, method=method, allow_inpaint=True,
            sens=sens)
        if action == "rejected":
            rejected = detail
            box_notes.append(f"框已拒绝：{detail}")
        elif action == "inpaint-residual":
            partial = detail
            box_notes.append(f"框：{detail}")
        elif action in ("white-partial", "white-needs-inpaint"):
            # 白字没补干净（盖不全 / 没模型 / 只解了一半）：不算已清，
            # 汇总成 partial
            partial = detail
            box_notes.append(f"框：{detail}")
        elif action in ("inpaint-opaque", "inpaint-white"):
            cleaned = True
            box_notes.append(f"框：{detail}")
        elif action in ("unblend", "fill"):
            cleaned = True
            box_notes.append(f"框：{detail}")
        # action "none"：框里没水印，不记
    target = Path(dst) if dst else output_path(src)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 没改动（照片护栏直接放过、或者这张图本来就没水印）就直接拷原文件：
    # 重存一遍既费时（12 MP 约 0.4 秒）又白白损一次 JPEG 质量。
    if not boxes and not strip_gps and np.array_equal(fixed, arr):
        shutil.copyfile(src, target)
        if auto.status == "unchanged" and auto.detail:
            # 原样拷回也要说清楚为什么没动（“疑似纹理”“占比过大”跟
            # “没找到水印”是两回事：前者该去拖框，后者本来就没水印）
            return target, LightStatus("unchanged", auto.detail)
        return target, LightStatus("unchanged", "未找到浅色水印")
    _save_result(Image.fromarray(fixed, "RGB"), target, quality, meta,
                 alpha=alpha, strip_gps=strip_gps)
    if rejected is not None and not cleaned and partial is None:
        # 唯一结果就是被拒：什么都没动，如实报 rejected
        notes = ([auto.detail]
                 if auto.status in ("clean", "partial") and auto.detail
                 else []) + box_notes
        detail = "；".join(notes) if notes else rejected
        base = LightStatus("rejected", detail)
    elif partial is not None:
        # 反解没解干净，不得不整块补图——纹理被重建，报 partial
        notes = ([auto.detail]
                 if auto.status in ("clean", "partial") and auto.detail
                 else []) + box_notes
        detail = "；".join(notes) if notes else partial
        base = LightStatus("partial", detail)
    elif auto.status == "partial":
        # 自动抠已报 partial（处理后仍有残留）：如实报 partial，不降级成
        # unchanged，也不升成 clean；文件流的校验随后会再补一句。
        # 残留框一并传出去：界面拿它在预览上预填框。
        notes = ([auto.detail] if auto.detail else []) + box_notes
        detail = "；".join(notes) if notes else "水印未除净"
        base = LightStatus("partial", detail, boxes=auto.boxes)
    elif cleaned:
        # 框被拒但水印已被自动抠清掉：结论仍是 clean，拒的框只记一句
        notes = ([auto.detail]
                 if auto.status in ("clean", "partial") and auto.detail
                 else []) + box_notes
        detail = "；".join(notes)
        base = LightStatus("clean", detail or "水印已清")
    else:
        base = LightStatus("unchanged", "未找到浅色水印")
    # 处理后校验：自称干净的，输出图上再检一遍；校验发现残留就改口
    # partial，不悄悄说成功。已经是 partial/rejected 的只补一句。
    verify = (_verify_light_watermark(fixed)
              if base.status in ("clean", "partial") else None)
    if verify is not None:
        if base.status == "clean":
            base = verify
        elif verify.detail not in base.detail:
            # auto 已报 partial 时里面已含同一份校验结论（同一张图、
            # 没过框），不再重复追加；框改过图、结论变了时才追加。
            base = LightStatus(base.status,
                               base.detail + "；" + verify.detail)
    return target, base


def batch_remove_light(paths, out_dir=None, quality: int = 95, cancel=None,
                       on_progress=None, subdir: bool = False, boxes=None,
                       method: str = "auto", strip_gps: bool = False,
                       sens: float = 0.0, template=None,
                       template_path=None,
                       learn: bool = False, learn_limit: int = 8,
                       report=None, overwrite: bool = False) -> dict:
    """批量自动抠浅色水印；返回格式与 batch_remove 一致，再加逐张状态。

    results 是 [(原路径, 状态, 一句人话)]，供界面逐张报“干净 / 残留 /
    未找到 / 拒绝”；clean/partial/unchanged/rejected 是各状态的张数。
    strip_gps 透传给 remove_light_file。overwrite=True 时连已有输出也重做：
    界面上单张连点两次，第二次必须真的再算一遍，否则用户看到的是上一版
    （旧参数、旧版本）的结果；批量续跑仍默认跳过。

    跨图模板：learn=True 时先拿前 learn_limit 张学一个模板（学不出就是
    None，整批退回逐张检测），之后每张按模板反解、省掉检测；也可以直接把
    自己学好的 template 传进来，或用 template_path 读回上次存盘的模板
    （dedup_watermark_template.save_template / load_template）。结果里
    template_share 是这个模板覆盖的样本占比，0 表示没用模板。
    """
    paths = list(paths)
    if template is None and template_path:
        try:
            import dedup_watermark_template as _tpl
            template = _tpl.load_template(template_path)
        except Exception:
            template = None
    if template is None and learn:
        template = _learn_template(paths[:max(1, int(learn_limit))],
                                   limit=learn_limit)
    done = skipped = 0
    failed = []
    results = []
    leftover = {}
    counts = {"clean": 0, "partial": 0, "unchanged": 0, "rejected": 0}
    total = len(paths)
    for index, path in enumerate(paths, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            target = output_path(path, target_dir(path, out_dir, subdir),
                                 unique=False)
            if target.exists() and not overwrite:
                skipped += 1
            else:
                _, status = remove_light_file(path, target, quality,
                                              boxes=boxes, method=method,
                                              strip_gps=strip_gps,
                                              sens=sens, template=template)
                results.append((str(path), status.status, status.detail))
                if status.boxes:
                    # 解不干净的残留块：给界面预填成框，用户不用自己猜框哪
                    leftover[str(path)] = [list(b) for b in status.boxes]
                counts[status.status] += 1
                done += 1
        except Exception as exc:
            failed.append((str(path), str(exc)))
        if on_progress is not None:
            on_progress(index, total, str(path))
    result = {"done": done, "failed": failed, "skipped": skipped,
              "total": total, "results": results, **counts,
              "leftover": leftover,
              "template_share": float(template.share) if template else 0.0,
              "template_box": tuple(template.box) if template else None}
    if report:
        result["report"] = str(write_batch_report(result, report))
    return result


def batch_remove_light_boxes(paths, boxes, out_dir=None, quality: int = 95,
                            cancel=None, on_progress=None,
                            subdir: bool = False,
                            strip_gps: bool = False,
                            sens: float = 0.0,
                            overwrite: bool = False) -> dict:
    """批量框选去浅色水印：只在用户框里做浅色反解，不跑自动检测，不整块补图。

    每个框走 reconstruct_light（allow_inpaint=False）：先反解，残留小补；
    框里没水印就不动；框占图超 70% 或平铺水印会被拒。返回格式与
    batch_remove_light 一致（results 是 [(原路径, 状态, 一句人话)]）。
    strip_gps 与另外两个批量入口一致：打开就不拷原文件（拷贝会把 GPS 一起
    带过去），重存一份只抹掉位置的。

    这里刻意不开 allow_inpaint：检测在“框里什么都认不出来”和“框里是个不
    透明 logo”两种情况下都会给出一小撮掩膜，分不开。真开了，换一张图时
    设置里记着的旧框就会被当成徽标整块重画（实测一张干净照片的角落被
    补成了“不透明徽标，已整块补图”）。不透明水印请走 batch_remove 那条
    纯几何补图。
    """
    paths = list(paths)
    boxes = as_box_list(boxes) if boxes else []
    done = skipped = 0
    failed = []
    results = []
    counts = {"clean": 0, "partial": 0, "unchanged": 0, "rejected": 0}
    total = len(paths)
    for index, path in enumerate(paths, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            target = output_path(path, target_dir(path, out_dir, subdir),
                                 unique=False)
            if target.exists() and not overwrite:
                skipped += 1
            else:
                arr, alpha, meta = _open_for_edit(path)
                fixed = np.array(arr, dtype=np.uint8, copy=True)
                notes = []
                cleaned = False
                rejected = None
                partial = None
                for one in boxes:
                    det = detect_light_in_box(arr, one, source="box", sens=sens)
                    fixed, action, detail = reconstruct_light(
                        fixed, one, det=det, allow_inpaint=False, sens=sens)
                    if action == "rejected":
                        rejected = detail
                        notes.append(f"框已拒绝：{detail}")
                    elif action in ("unblend", "fill", "inpaint-white"):
                        cleaned = True
                        notes.append(f"框：{detail}")
                    elif action in ("white-partial", "white-needs-inpaint"):
                        # 白字没补干净（盖不全 / 没模型 / 只解了一半）：
                        # 要报 partial 并说清原因，不能算成已清（以前这里
                        # 会落成 clean）
                        partial = detail
                        notes.append(f"框：{detail}")
                    # action "none"：框里没水印，不记
                target.parent.mkdir(parents=True, exist_ok=True)
                if not cleaned and not strip_gps and np.array_equal(fixed, arr):
                    shutil.copyfile(path, target)
                    if rejected is not None:
                        status = LightStatus("rejected", rejected)
                    elif partial is not None:
                        status = LightStatus("partial", partial)
                    else:
                        status = LightStatus("unchanged", "框里未找到浅色水印")
                else:
                    _save_result(Image.fromarray(fixed, "RGB"), target,
                                 quality, meta, alpha=alpha,
                                 strip_gps=strip_gps)
                    if rejected is not None and not cleaned and partial is None:
                        status = LightStatus("rejected", rejected)
                    elif partial is not None:
                        # 有框只解掉一部分：结论只能是 partial
                        status = LightStatus("partial", partial)
                    else:
                        status = LightStatus(
                            "clean", "；".join(notes) or "框内水印已反解")
                results.append((str(path), status.status, status.detail))
                counts[status.status] += 1
                done += 1
        except Exception as exc:
            failed.append((str(path), str(exc)))
        if on_progress is not None:
            on_progress(index, total, str(path))
    return {"done": done, "failed": failed, "skipped": skipped,
            "total": total, "results": results, **counts}


__all__ = [
    "LIGHT_REF",
    "METHOD_LABELS",
    "PRESETS",
    "LightDetection",
    "LightStatus",
    "as_box_list",
    "batch_remove",
    "batch_remove_light",
    "batch_remove_light_boxes",
    "box_pixels",
    "clean_light_watermark",
    "detect_light_in_box",
    "detect_light_watermark",
    "estimate_tint_ref",
    "inpaint",
    "iter_photos",
    "moire_notch",
    "normalize_box",
    "output_path",
    "pick_method",
    "reconstruct_light",
    "remove_light_file",
    "remove_watermark_file",
    "target_dir",
    "undo_light_in_box",
    "undo_light_watermark",
]
