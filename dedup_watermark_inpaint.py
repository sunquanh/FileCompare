# -*- coding: utf-8 -*-
"""去水印基础几何修复与纹理合成（纯 numpy，无 IO 依赖）。

由 dedup_watermark.py 拆分而出，主模块原样 re-export，保持 100% 兼容。
"""
from __future__ import annotations

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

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

