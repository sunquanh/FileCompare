# -*- coding: utf-8 -*-
"""白字水印（半透明白字压在照片上）的门限：拿合成样例把数值钉住。

真实照片只能“看一眼”，门限得靠合成图钉：同一张底图，一份压白字、一份
干净，真实字像素由覆盖层的 α 给出。合成图用 34 号粗体（笔画几个像素宽，
和真照片上的水印字一个量级；再小的字笔画只有一两个像素，掩膜选的是散点，
走不到白字路径——这本身也是实测结论，见 TestWhiteMaskGates）。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dedup_watermark as W  # noqa: E402

WIDTH, HEIGHT = 720, 480


def _font(size=34):
    for name in ("C:/Windows/Fonts/arialbd.ttf",
                 "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


def _grass(seed=7, grain=5.0):
    """草地色底 + 颗粒噪点（白字压在这种有纹理的底色上才是难的那一种）。

    色度是故意选低的（约 40）：色度代价本身就有 80 的底（饱和绿），白字
    在那里只能靠 α≥0.5 才能把色度压到 45 以下，掩膜窗很窄；真照片上白字
    压的是阴影里的草/皮肤（色度 30~50），α0.2~0.35 就够。合成样例照真
    照片的色度来，否则钉住的是“只有强白字才能认”这个错结论。
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, HEIGHT)[:, None]
    xx = np.linspace(0, 1, WIDTH)[None, :]
    base = np.zeros((HEIGHT, WIDTH, 3))
    base[..., 0] = 70 + 18 * yy
    base[..., 1] = 96 + 22 * xx
    base[..., 2] = 58 + 8 * yy
    base = base + rng.normal(0, grain, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def _stamp(clean, alpha=0.3, color=(255, 255, 255), text="WATERMARK",
           pos=(60, 300), size=48, edge=None):
    """压半透明字，返回 (压过的图, 归一化框, 真字掩膜)。

    edge 给了就在字左边偏移 1 像素再压一层同色（模拟真照片上的色边）：
    检测层正是靠这一圈偏色认出“这里有字”，没有色边时检测可能完全找不到。
    """
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(size)
    a = int(round(alpha * 255))
    if edge is not None:
        draw.text((pos[0] + 1, pos[1]), text, font=font,
                  fill=(edge[0], edge[1], edge[2], a))
    bbox = draw.textbbox(pos, text, font=font)
    draw.text(pos, text, font=font, fill=(color[0], color[1], color[2], a))
    layer = np.asarray(overlay).astype(np.float32)
    al = layer[..., 3:4] / 255.0
    out = (1 - al) * clean.astype(np.float32) + al * np.array(color, np.float32)
    box = (max(0.0, (bbox[0] - 20) / WIDTH),
           max(0.0, (bbox[1] - 20) / HEIGHT),
           min(1.0, (bbox[2] + 20) / WIDTH),
           min(1.0, (bbox[3] + 20) / HEIGHT))
    # 真字像素：盖过一半以上水印强度的算（阈值跟着 α 走，否则淡字全成“真字”
    # 空集，命中率就永远是 0，量不出东西）
    return (np.clip(out, 0, 255).astype(np.uint8), box,
            al[..., 0] > alpha * 0.5)


def _mask_of(arr, box):
    det = W.detect_light_in_box(arr, box, source="box")
    return det, W._white_mark_mask(arr, box, det)


class TestWhiteMaskGates(unittest.TestCase):
    """掩膜这道门：该认的认到、该拒的拒掉。"""

    def test_synthetic_white_text_found_and_covered(self):
        # 草地 + 半透明白字 α0.3（跟真照片实测的 α p50≈0.25 一档）：掩膜要
        # 盖住九成以上真字像素，而且只占框里一小块
        arr, box, truth = _stamp(_grass(), 0.3, edge=(200, 170, 90))
        det, mask = _mask_of(arr, box)
        self.assertTrue(det.found, "检测层没认出框里有东西，白字路径根本进不去")
        self.assertIsNotNone(mask, "合成白字应当认出来")
        hit = float((mask & truth).sum()) / max(float(truth.sum()), 1.0)
        self.assertGreaterEqual(hit, 0.90, f"真字只盖住 {hit:.0%}")
        frac = float(mask.mean())
        self.assertGreater(frac, 0.01)
        self.assertLess(frac, 0.20, "掩膜超过框的两成，那不是字")

    def test_opaque_white_rejected(self):
        # α=1 是不透明的白（衣服、徽标），补它等于挖洞：不动
        arr, box, _ = _stamp(_grass(), 1.0)
        _, mask = _mask_of(arr, box)
        self.assertIsNone(mask)

    def test_faint_white_rejected(self):
        # α=0.05 连肉眼都勉强，补它只会把纹理抹平
        arr, box, _ = _stamp(_grass(), 0.05)
        _, mask = _mask_of(arr, box)
        self.assertIsNone(mask)

    def test_colored_text_rejected(self):
        # 有色字（淡黄）不是白字，白参考反解分不出它，别抢反解那条路
        arr, box, _ = _stamp(_grass(), 0.3, color=(250, 240, 150))
        _, mask = _mask_of(arr, box)
        self.assertIsNone(mask)

    def test_speckles_rejected(self):
        # 高光散点（没有连成笔画）密度过不了门限
        clean = _grass()
        rng = np.random.default_rng(3)
        speck = np.array(clean)
        for _ in range(120):
            y = int(rng.integers(240, 400))
            x = int(rng.integers(20, 640))
            speck[y:y + 3, x:x + 3] = [250, 248, 245]
        _, mask = _mask_of(speck, (0.02, 0.5, 0.98, 0.85))
        self.assertIsNone(mask)

    def test_large_bright_patch_rejected(self):
        # 整块亮面（白衣服、天空）不是字：占框两成以上直接拒
        clean = _grass().astype(np.int16)
        bright = np.clip(clean + 90, 0, 255).astype(np.uint8)
        _, mask = _mask_of(bright, (0.05, 0.1, 0.95, 0.9))
        self.assertIsNone(mask)

    def test_small_text_not_mistaken(self):
        # 两三个像素宽的细字：选出来的是散点（密度不够），宁可走回原来的路
        arr, box, _ = _stamp(_grass(), 0.3, text="TEST", size=12)
        _, mask = _mask_of(arr, box)
        self.assertIsNone(mask)


class TestWhiteDecision(unittest.TestCase):
    """reconstruct_light 的白字分支：只在真能补干净时才动。

    白字分支的入口条件是“反解残留 >30%”。合成图上反解往往能解掉一大半（实测
    残留 23%），进不去那条分支；这里把反解换成“一点也没解掉”，好让分叉本身
    被测到——真照片上那条阈值是 88%/158%，日常走的就是这条。
    """

    def setUp(self):
        self.clean = _grass()
        self.arr, self.box, _truth = _stamp(self.clean, 0.3,
                                            edge=(200, 170, 90))
        self.det = W.detect_light_in_box(self.arr, self.box, source="box")

    def _white_branch(self):
        """反解一点也没解掉（残留 = 检测掩膜，frac=100%）"""
        return mock.patch.object(
            W, "undo_light_in_box",
            return_value=(self.arr, self.det.mask, self.det.mask))

    def test_clean_fill_reports_inpaint_white(self):
        with self._white_branch(), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  return_value=(self.clean, "")):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "inpaint-white", detail)
        self.assertIn("白字水印已按笔画补掉", detail)

    def test_missing_model_says_needs_full_block(self):
        # 没装 LaMa：不许悄悄退回小补（那等于什么也没做还报成功）
        with self._white_branch(), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  return_value=(None, "model")):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "white-needs-inpaint", detail)
        self.assertIn("没装 LaMa 模型", detail)
        self.assertIn("整块补图", detail)
        self.assertTrue(np.array_equal(fixed, self.arr), "报没动就不能改像素")

    def test_geometric_method_says_needs_full_block(self):
        # 选了反射/条纹这类几何档位：按框补，用不了笔画掩膜
        with self._white_branch():
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det, method="strip")
        self.assertEqual(action, "white-needs-inpaint", detail)
        self.assertIn("几何补图档位", detail)
        self.assertIn("整块补图", detail)
        self.assertTrue(np.array_equal(fixed, self.arr))

    def test_retry_with_wider_mask_recovers(self):
        # 常规掩膜补完还剩一半：把敏感判据找到的笔画补进掩膜再补一次
        mask = W._white_mark_mask(self.arr, self.box, self.det)
        wide = W._grow_mask(mask, 3)
        with self._white_branch(), \
                mock.patch.object(W, "_white_widen", return_value=wide), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  side_effect=[(self.arr, ""),
                                               (self.clean, "")]), \
                mock.patch.object(W, "_white_stroke_px",
                                  side_effect=[1000, 500, 40, 40]):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "inpaint-white", detail)
        self.assertIn("并进掩膜", detail)
        self.assertTrue(np.array_equal(fixed, self.clean))

    def test_retry_still_leftover_reports_partial(self):
        # 放宽后还是盖不全：回退成原样，报补完剩下的真实比例
        mask = W._white_mark_mask(self.arr, self.box, self.det)
        with self._white_branch(), \
                mock.patch.object(W, "_white_widen",
                                  return_value=W._grow_mask(mask, 3)), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  side_effect=[(self.arr, ""),
                                               (self.arr, "")]), \
                mock.patch.object(W, "_white_stroke_px",
                                  side_effect=[1000, 700, 600, 600]):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "white-partial", detail)
        self.assertIn("60%", detail)
        self.assertIn("已回退", detail)
        self.assertTrue(np.array_equal(fixed, self.arr))

    def test_widen_adds_missed_strokes(self):
        # 只扩不缩：新掩膜必须包含旧掩膜，补后还认得出的笔画都要进来。
        # 拿检测层那张粗掩膜（偏色那一张，只盖到白字的不到一半）当起点，
        # 正好是“盖不全”的状态
        mask = np.zeros(self.arr.shape[:2], bool)
        mask |= self.det.mask
        wide = W._white_widen(self.arr, self.box, mask)
        self.assertIsNotNone(wide, "没盖住的笔画应该能加进掩膜")
        self.assertTrue(bool((mask & ~wide).sum() == 0), "旧掩膜不能被缩掉")
        self.assertGreater(int(wide.sum()), int(mask.sum()))

    def test_widen_none_when_add_is_tiny(self):
        # 补干净了再加就没东西：返回 None，免得白跑一遍补图
        mask = W._white_mark_mask(self.arr, self.box, self.det)
        flat = np.full_like(self.clean, np.array([96, 118, 74], np.uint8))
        self.assertIsNone(W._white_widen(flat, self.box, mask))

    def test_grid_detection_uses_white_path(self):
        # 一键抠的网格检测也要走白字路径：不拖框时只有它
        det = W.detect_light_in_box(self.arr, self.box, source="grid")
        with self._white_branch(), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  return_value=(self.clean, "")):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=det, allow_inpaint=False)
        self.assertEqual(action, "inpaint-white", detail)
        self.assertTrue(np.array_equal(fixed, self.clean))

    def test_half_filled_result_rolled_back(self):
        # 补完还剩一半笔画（真照片右侧那处的样子）：回退成原样，如实报
        # partial，不留半截字 + 条纹
        y0, y1, x0, x1 = W.box_pixels(self.box, WIDTH, HEIGHT)
        half = np.array(self.arr)
        half[y0:y1, (x0 + x1) // 2:x1] = self.clean[y0:y1,
                                                     (x0 + x1) // 2:x1]
        with self._white_branch(), \
                mock.patch.object(W, "_inpaint_white_marks",
                                  return_value=(half, "")):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "white-partial", detail)
        self.assertIn("已回退", detail)
        self.assertIn("整块补图", detail)
        self.assertTrue(np.array_equal(fixed, self.arr))

    def test_unblend_clean_but_strokes_left_reports_partial(self):
        # 深色底上的真照片：反解说“干净”，白字笔画其实还剩四成。不能再报
        # clean；反解改过的像素要留下，结论只能是 partial。
        empty = np.zeros(self.arr.shape[:2], bool)
        y0, y1, x0, x1 = W.box_pixels(self.box, WIDTH, HEIGHT)
        unblended = np.array(self.arr)
        unblended[y0:y1, x0:x1] = self.clean[y0:y1, x0:x1]
        with mock.patch.object(
                W, "undo_light_in_box",
                return_value=(unblended, self.det.mask, empty)), \
                mock.patch.object(W, "_white_fill",
                                  return_value=(None, None, None)) as fill, \
                mock.patch.object(W, "_white_stroke_px",
                                  side_effect=[1000, 400]):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det)
        self.assertEqual(action, "white-partial", detail)
        self.assertIn("40%", detail)
        self.assertIn("白字笔画", detail)
        self.assertIn("整块补图", detail)
        self.assertNotIn("已回退", detail, "反解改过的像素应该留下")
        self.assertTrue(np.array_equal(fixed, unblended))
        fill.assert_called_once()

    def test_white_fill_not_called_twice(self):
        # 白字分支先试过一次（框里不是白字，返回全 None）；后面的白字
        # 笔画判据不能再补一遍 LaMa
        with self._white_branch(), \
                mock.patch.object(W, "_white_fill",
                                  return_value=(None, None, None)) as fill, \
                mock.patch.object(W, "_white_stroke_px",
                                  side_effect=[1000, 400]):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=self.det, allow_inpaint=False)
        self.assertEqual(action, "white-partial", detail)
        self.assertIn("40%", detail)
        fill.assert_called_once()

    def test_grid_keeps_unblend_result(self):
        # 格子反解干净、笔画也没剩：不调白字补
        empty = np.zeros(self.arr.shape[:2], bool)
        det = W.detect_light_in_box(self.arr, self.box, source="grid")
        with mock.patch.object(
                W, "undo_light_in_box",
                return_value=(self.clean, det.mask, empty)), \
                mock.patch.object(W, "_white_fill") as fill:
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=det)
        self.assertEqual(action, "unblend", detail)
        self.assertTrue(np.array_equal(fixed, self.clean))
        fill.assert_not_called()

    def test_grid_white_leftover_fills(self):
        # 一键抠格子反解后还剩一半白字笔画（判据认出白字）：也试白字补，
        # 压掉大格子只能小幅小补的差距（实测牛仔布 auto err 0.25→0.16）
        y0, y1, x0, x1 = W.box_pixels(self.box, WIDTH, HEIGHT)
        residual = np.zeros(self.arr.shape[:2], bool)
        residual[y0:y0 + 5, x0:x0 + 5] = True
        det = W.detect_light_in_box(self.arr, self.box, source="grid")
        with mock.patch.object(
                W, "undo_light_in_box",
                return_value=(self.arr, self.det.mask, residual)), \
                mock.patch.object(W, "_white_fill",
                                  return_value=(self.clean, "inpaint-white",
                                                "白字水印已按笔画补掉")) as fill, \
                mock.patch.object(W, "_white_stroke_px",
                                  side_effect=[1000, 500]):
            fixed, action, detail = W.reconstruct_light(
                self.arr, self.box, det=det, allow_inpaint=False)
        self.assertEqual(action, "inpaint-white", detail)
        self.assertEqual(fixed.shape, self.arr.shape)
        self.assertFalse(np.array_equal(fixed, self.arr))
        fill.assert_called_once()

    def test_white_touchup_only_inside_box(self):
        # 补完还剩淡影：只把笔画像素按周围底色抹平，框外一个像素不动
        out, n = W._white_touchup(self.arr, self.box)
        self.assertGreater(n, 0)
        self.assertFalse(np.array_equal(out, self.arr))
        y0, y1, x0, x1 = W.box_pixels(self.box, WIDTH, HEIGHT)
        outside = np.ones(self.arr.shape[:2], bool)
        outside[y0:y1, x0:x1] = False
        self.assertTrue(np.array_equal(out[outside], self.arr[outside]))


class TestWhiteStatusHonesty(unittest.TestCase):
    """批量入口：没补掉的白字不许报 clean。"""

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix=".tmp_white_"))
        clean = _grass()
        arr, _box, _ = _stamp(clean, 0.3, edge=(200, 170, 90))
        self.src = self.tmp / "photo.png"
        Image.fromarray(arr).save(self.src)
        self.box = _box

    def tearDown(self):
        for item in sorted(self.tmp.rglob("*"), reverse=True):
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                item.rmdir()
        self.tmp.rmdir()

    def test_box_batch_reports_partial_not_clean(self):
        with mock.patch.object(W, "_inpaint_white_marks",
                               return_value=(None, "model")), \
                mock.patch.object(W, "undo_light_in_box") as undo:
            arr = np.asarray(Image.open(self.src).convert("RGB"))
            det = W.detect_light_in_box(arr, self.box, source="box")
            undo.return_value = (arr, det.mask, det.mask)
            result = W.batch_remove_light_boxes(
                [self.src], [self.box], out_dir=self.tmp / "out")
        self.assertEqual(result["clean"], 0, result["results"])
        self.assertEqual(result["partial"], 1, result["results"])
        self.assertIn("整块补图", result["results"][0][2])


class TestPhotoWhiteAuto(unittest.TestCase):
    """一键抠照片路径：半透明白字压在有纹理的照片上也要自动认出来。

    旧路径在真实人像上把树叶/发丝/皮肤亮斑都当疑似水印，并集占比超限后
    整张当纹理拒掉，白字一个像素都不动。这里钉住新路径的三件事：干净
    照片零命中、压了白字的照片能定位并整行带盖住笔画、没模型时如实报
    partial 且不改像素。
    """

    def setUp(self):
        self.clean = _grass()
        self.stamped, _box, self.truth = _stamp(
            self.clean, 0.3, text="WATERMARK", pos=(60, 300), size=48)

    def test_clean_photo_has_no_white_marks(self):
        self.assertEqual(W._photo_white_marks(self.clean), [])
        with mock.patch.object(W, "_inpaint_white_marks") as fill, \
                mock.patch.object(W, "_grid_light_boxes", return_value=[]):
            out, status = W._clean_light_core(self.clean)
        self.assertEqual(status.status, "unchanged", status.detail)
        self.assertTrue(np.array_equal(out, self.clean))
        fill.assert_not_called()

    def test_white_text_photo_auto_clean(self):
        marks = W._photo_white_marks(self.stamped)
        self.assertEqual(len(marks), 1)
        mask = W._photo_white_mask(self.stamped, marks[0])
        self.assertGreaterEqual(
            float((self.truth & mask).sum()) / float(self.truth.sum()), 0.9,
            "行带掩膜要盖住绝大部分真字笔画")

        def fake_inpaint(arr, m, method="auto"):
            out = arr.copy()
            out[m] = self.clean[m]
            return out, ""

        with mock.patch.object(W, "_inpaint_white_marks",
                               side_effect=fake_inpaint) as fill:
            out, status = W._clean_light_core(self.stamped)
        self.assertEqual(status.status, "clean", status.detail)
        self.assertIn("白字/徽标", status.detail)
        self.assertEqual(fill.call_count, 1)
        self.assertFalse(np.array_equal(out, self.stamped))

    def test_no_model_reports_partial_and_keeps_pixels(self):
        with mock.patch.object(W, "_inpaint_white_marks",
                               return_value=(None, "model")):
            out, status = W._clean_light_core(self.stamped)
        self.assertEqual(status.status, "partial", status.detail)
        self.assertIn("没装 LaMa", status.detail)
        self.assertTrue(np.array_equal(out, self.stamped))


if __name__ == "__main__":
    unittest.main()
