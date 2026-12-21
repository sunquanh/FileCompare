# 真实样本真值口径

`bench/real/` 里是真图和人工/人工修订过的真值掩膜，体积大且属于用户素材，
所以不入库（见根目录 `.gitignore`）。入库的只有两样文本：

- `manifest.json`：每个用例的掩膜像素数与两份文件的 sha256，由
  `python tools/wm_truth.py --update` 生成。只记告警要用的最小事实：尺寸、
  包围盒这类能从文件派生的信息不重复存。
- 本文件：真值从哪来、画到哪算。

真值只在本机时，基准里的 `hit` / `damage` 一旦变化，无法区分是算法改了还是
真值改了。第 10 批之前就踩过：`real_screen_ide` 换成人工真值后 `hit` 从
0.88 掉到 0.33，报表上只是数字变了。现在跑评测会先核对清单，素材被动过就
先打一行警告，提示 `hit` 与旧基线不可比。

## 规矩

1. **真值不来自检测器。** 掩膜由人工描笔画、或对检测初稿逐块补漏/删多余
   得到，检测器的输出只能当草稿，草稿要留档（`mask_detect_draft.png`）而不
   覆盖真值。
2. **改真值要写清口径。** 换真值必须改 `meta.json` 的 `truth` 字段，并在
   下面表格里加一行说明，然后 `--update` 重写清单、重跑基线。
3. **水印笔画外的抗锯齿边不由真值裁定。** 笔画外圈的柔边算"掩膜多检"，
   进 `damage` 的观察范围；真值只标笔画能看见的部分，避免真值自己变严格。

## 用例

| 用例 | 类别 | 真值来源 | 说明 |
| --- | --- | --- | --- |
| `real_screen_ide` | screen（平铺斜带） | `manual-band` | 手量斜带 ∪ 偏黄量，不含 `detect_tint` 或掩膜的任何输出；旧检测初稿另存 `mask_detect_draft.png` |
| `real_doc_xlsx` | doc | `manual-mask`（缺省） | 检测初稿 + 人工补漏/删多余 |
| `clean_photo_01..03` | photo（无水印） | `empty` | 空掩膜，只用于探测假阳性（`fp` 必须为 0） |
| `real_photo_white` | photo（半透明白字） | `empty` | 真实人像白字：本地用户素材，无干净对照/人工真值，mask 留空。第 37 批起一键抠会自动认出 3 处白字/徽标并整行带补掉（此前被网格当纹理拒掉、零改动），`damage` 那列记的是改动占比不是误伤；框选冒烟行仍看框选状态与 LaMa tile 数 |

`real_screen_ide` 会多跑一行 `real_screen_ide:box`：走“用户拖框”那条路
（`detect_light_in_box` → `reconstruct_light`），框取真值外接框外廓 24px 来
模拟手拖整条斜带。框只定位置、不参与处理，所以这行的 `left15` / `damage`
和“一键抠整页”那行是同一把尺子，用来盯“整条色带整片剖解”这条线有没有
退化（它此前只活在一次探针里，基准里看不到）。

## 用法

```bash
python tools/wm_truth.py --verify   # 核对本地素材与清单（不一致退出码 1）
python tools/wm_truth.py --update   # 真值确有意改动后重写清单

PYTHONIOENCODING=utf-8 python tools/wm_bench.py bench/real \
    --baseline bench/real_baseline.json
```

`bench/real_baseline.json` 同样是本地文件：真值变了它也要跟着重存，否则比较
的就是两套尺子。
