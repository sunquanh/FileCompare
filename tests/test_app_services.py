"""新版 app 服务层单测：不依赖 Qt / Tk，只测表单翻译、清理闸门、整理与重命名服务。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dedup_core as core  # noqa: E402
import dedup_tools as tools  # noqa: E402
from dedup_models import DupGroup, FileItem, ScanResult  # noqa: E402

from app.core.settings import Settings  # noqa: E402
from app.services import organize as org_svc  # noqa: E402
from app.services import rename as ren_svc  # noqa: E402
from app.services import scan as scan_svc  # noqa: E402
from app.services import watermark as wm_svc  # noqa: E402


# ---------------------------------------------------------------- settings
def test_settings_roundtrip_and_defaults(tmp_path):
    path = tmp_path / "s.json"
    s = Settings(path)
    assert s.get("theme") == "dark"          # 默认值
    s["theme"] = "light"
    s.set("last_dir", str(tmp_path))
    s.save()
    assert path.exists()
    again = Settings(path)
    assert again.get("theme") == "light"
    assert again.get("last_dir") == str(tmp_path)
    assert again.get("no_such_key", "x") == "x"


def test_settings_ignores_broken_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    s = Settings(path)
    assert s.get("theme") == "dark"


# ---------------------------------------------------------------- scan form
def test_scan_form_to_options(tmp_path):
    form = {
        "exact": True, "photos": True, "videos": False, "audio": False,
        "names": True, "names_fuzzy": True, "cache": False,
        "strictness": "strict", "img_ncc": "0.97", "img_layout": "20",
        "min_size": 1024 * 1024,
        "exclude": "缓存, backup；临时 目录",
        "protect": 'D:\\照片, "E:\\重要"',
        "reference": "D:\\参考",
        "ignore_paths": "D:\\照片\\a.jpg\nD:\\照片\\b.jpg",
        "quick_scan": True, "recursive": False,
    }
    opts = scan_svc.build_options(tmp_path, form, keep_rule="oldest")
    assert opts.root == tmp_path
    assert (opts.exact, opts.photos, opts.videos, opts.audio) == (True, True, False, False)
    assert opts.names and opts.names_fuzzy and not opts.cache
    assert opts.img_ncc == pytest.approx(0.97)
    assert opts.img_layout == pytest.approx(20.0)
    assert opts.min_size == 1024 * 1024
    assert opts.exclude == ("缓存", "backup", "临时", "目录")
    assert opts.protect == ("D:\\照片", "E:\\重要")
    assert opts.reference_dirs == ("D:\\参考",)
    assert len(opts.ignore_paths) == 2
    assert opts.quick_scan and not opts.recursive
    assert opts.keep_rule == "oldest"
    assert scan_svc.has_any_kind(opts)


def test_scan_invalid_thresholds_fall_back_to_preset(tmp_path):
    vals = scan_svc.strict_values("standard", "abc", "-3")
    preset = core.PRESETS["standard"]
    assert vals["img_ncc"] == preset["img_ncc"]
    assert vals["img_layout"] == preset["img_layout"]
    # 非法值不会写坏预设，也不会抛异常
    vals = scan_svc.strict_values("strict", "0", "0")
    assert vals["img_ncc"] == core.PRESETS["strict"]["img_ncc"]


def test_has_any_kind_false_when_all_off(tmp_path):
    opts = scan_svc.build_options(tmp_path, {
        "exact": False, "photos": False, "videos": False, "audio": False,
        "names": False,
    })
    assert not scan_svc.has_any_kind(opts)


# ---------------------------------------------------------------- result guards
def _group(kind, names, keep=0, select=True):
    items = [FileItem(path=Path(n), size=100 + i * 10, mtime=1.0)
             for i, n in enumerate(names)]
    return DupGroup(kind=kind, items=items, keep=keep,
                    select_by_default=select)


def test_prepare_result_selects_and_maps():
    g = _group(core.KIND_EXACT, ["a", "b", "c"])
    g.items[1].protected = True
    result = ScanResult(root=Path("."), groups=[g])
    selection, size_map, protected = scan_svc.prepare_result(result, "largest")
    assert g.keep == 1                              # 受保护项优先保留
    assert str(Path("b")) not in selection          # 保留项不勾选
    assert selection == {str(Path("a")), str(Path("c"))}
    assert size_map[str(Path("b"))] == 110
    assert protected.get(str(Path("b"))) is True


def test_reapply_keep_rule_switches_keep():
    g = _group(core.KIND_EXACT, ["a", "b"], keep=0)
    result = ScanResult(root=Path("."), groups=[g])
    scan_svc.prepare_result(result, "largest")
    assert g.keep == 1
    sel = scan_svc.reapply_keep_rule(result, "oldest")
    assert g.keep == 0                              # 同样旧时取靠前的
    assert sel == {str(Path("b"))}


def test_blocked_for_cleanup_keeps_keep_protected_and_dirs():
    g1 = _group(core.KIND_EXACT, ["keep", "dup", "safe"], keep=0)
    g2 = _group(core.KIND_DIR, ["dir1", "dir2"], keep=0, select=False)
    result = ScanResult(root=Path("."), groups=[g1, g2])
    protected = {"safe": True}
    allowed, blocked = scan_svc.blocked_for_cleanup(
        result, ["keep", "dup", "safe", "dir2", "other"], protected)
    assert allowed == ["dup", "other"]
    assert blocked == ["keep", "safe", "dir2"]


def test_hardlink_plan_excludes_dir_groups():
    g1 = _group(core.KIND_EXACT, ["keep", "dup"], keep=0)
    g2 = _group(core.KIND_DIR, ["d1", "d2"], keep=0, select=False)
    result = ScanResult(root=Path("."), groups=[g1, g2])
    allowed, blocked, keep_of = scan_svc.hardlink_plan(
        result, ["keep", "dup", "d2"], {})
    assert allowed == ["dup"]
    assert blocked == ["keep"]
    assert keep_of["dup"] == "keep"


def test_prune_removed_drops_small_groups_and_repicks_keep():
    g1 = _group(core.KIND_EXACT, ["a", "b"], keep=0)
    g2 = _group(core.KIND_EXACT, ["c", "d", "e"], keep=0)
    result = ScanResult(root=Path("."), groups=[g1, g2])
    removed = {"a", "c"}
    remain = scan_svc.prune_removed(result, removed, "largest")
    assert len(remain) == 1                          # g1 只剩 1 项，整组消失
    assert [str(i.path) for i in remain[0].items] == ["d", "e"]
    assert remain[0].keep == 1                       # e 最大


# ---------------------------------------------------------------- organize
def _tree(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "b.jpg").write_bytes(b"fake-jpg")
    sub = root / "sub"
    sub.mkdir()
    (sub / "c.txt").write_text("c", encoding="utf-8")
    return root


def test_organize_plan_apply_and_undo(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "MANIFEST_DIR", tmp_path / "_操作记录")
    root = _tree(tmp_path)
    rows, summary, skipped = org_svc.build_plan(
        root, mode="type", granularity="month", use_exif=False,
        recursive=True, two_level=False)
    assert len(rows) == 3 and skipped == 0
    assert summary
    targets = [Path(r[2]) / r[3] for r in rows]
    assert all(t.parent != root for t in targets)
    done, failed, manifest, removed = org_svc.apply_plan(
        rows, action="move", cleanup_empty=False, root=root)
    assert (done, failed) == (3, 0)
    assert manifest and Path(manifest).is_file()
    assert all(t.exists() for t in targets)
    assert not (root / "a.txt").exists()
    assert not (root / "sub" / "c.txt").exists()

    undone, bad = org_svc.undo(manifest)
    assert (undone, bad) == (3, 0)
    assert (root / "a.txt").exists() and (root / "sub" / "c.txt").exists()
    assert not any(t.exists() for t in targets)
    assert not Path(manifest).exists()


def test_organize_copy_keeps_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "MANIFEST_DIR", tmp_path / "_操作记录")
    root = _tree(tmp_path)
    rows, _summary, _skipped = org_svc.build_plan(
        root, mode="type", use_exif=False, two_level=False)
    targets = [Path(r[2]) / r[3] for r in rows]
    done, failed, _manifest, _removed = org_svc.apply_plan(
        rows, action="copy", root=root)
    assert (done, failed) == (3, 0)
    assert (root / "a.txt").exists()
    assert all(t.exists() for t in targets)


# ---------------------------------------------------------------- rename
def test_rename_plan_apply_and_undo(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "MANIFEST_DIR", tmp_path / "_操作记录")
    root = _tree(tmp_path)
    opts = ren_svc.make_options(prefix="new_", recursive=False)
    rows, summary = ren_svc.build_plan(root, opts)
    assert len(rows) == 2                     # 不递归，sub 里的不算
    changes = [r for r in rows if r[3] != "same"]
    assert {r[2] for r in changes} == {"new_a.txt", "new_b.jpg"}

    done, failed, manifest = ren_svc.apply_plan(changes, root=root)
    assert (done, failed) == (2, 0)
    assert manifest and Path(manifest).is_file()
    assert (root / "new_a.txt").exists() and (root / "new_b.jpg").exists()

    undone, bad = ren_svc.undo(manifest)
    assert (undone, bad) == (2, 0)
    assert (root / "a.txt").exists() and (root / "b.jpg").exists()


def test_rename_find_replace_and_case(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "MANIFEST_DIR", tmp_path / "_操作记录")
    root = tmp_path / "src"
    root.mkdir()
    (root / "Photo_One.JPG").write_bytes(b"1")
    opts = ren_svc.make_options(find="photo", replace="pic", use_replace=True,
                                case_insensitive=True, letter_case="lower",
                                recursive=False)
    rows, _summary = ren_svc.build_plan(root, opts)
    # 大小写只改主名，扩展名保持原样
    assert rows[0][2] == "pic_one.JPG"


# ---------------------------------------------------------------- watermark svc
def test_watermark_method_engine():
    assert wm_svc.method_engine("hq", True) == "lama"
    assert wm_svc.method_engine("hq", False) == "auto"
    assert wm_svc.method_engine("pm", True) == "patchmatch"
    assert wm_svc.method_engine("auto", True) == "auto"
    assert wm_svc.method_engine("tiled", True) == "auto"


def test_watermark_output_path_of_missing(tmp_path):
    src = tmp_path / "x.jpg"
    src.write_bytes(b"not-an-image")
    assert wm_svc.output_path_of(str(src), subdir=True) is None
