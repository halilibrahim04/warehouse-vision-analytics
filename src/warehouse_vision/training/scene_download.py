"""Selective AI City scene downloader & local SSD staging helpers for Colab training."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import tarfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from warehouse_vision.training.dataset_builder import GT_TYPE_TO_CLASS_ID

DEFAULT_HF_DATASET_REPO = "nvidia/PhysicalAI-SmartSpaces"


@dataclass(frozen=True)
class CameraSelection:
    """Selected cameras for a single AI City scene (dense + distant-forklift mix)."""

    scene_name: str
    total_available_cameras: int
    dense_cameras: tuple[str, ...]
    distant_forklift_cameras: tuple[str, ...]
    selected_cameras: tuple[str, ...]


@dataclass(frozen=True)
class SceneDownloadSummary:
    """Summary returned by `download_selected_aicity_scenes`."""

    raw_data_root: Path
    total_scenes: int
    total_cameras_selected: int
    downloaded_videos: int
    skipped_existing_videos: int
    val_symlink_path: Path | None
    per_scene: tuple[CameraSelection, ...]


def select_diverse_cameras_from_gt(
    gt_json_path: str | Path,
    *,
    available_cameras: Sequence[str] | None = None,
    dense_count: int = 6,
    distant_forklift_count: int = 4,
    min_box_area_px: float = 256.0,
) -> CameraSelection:
    """Select diverse cameras for a warehouse scene using its `ground_truth.json`.

    - Small warehouses (`<= dense_count + distant_forklift_count` cameras, e.g. 3 cameras):
      select ALL available cameras.
    - Large warehouses (`> dense_count + distant_forklift_count` cameras):
      pick the `dense_count` (6) highest-instance cameras plus `distant_forklift_count` (4)
      remaining cameras having the smallest median forklift bounding-box area (distant views).
    """
    gt_path = Path(gt_json_path)
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected dict at root of '{gt_path}'")

    scene_name = gt_path.parent.name
    total_instances: dict[str, int] = {}
    forklift_areas: dict[str, list[float]] = {}
    forklift_all_areas: dict[str, list[float]] = {}
    discovered_cameras: set[str] = set()

    for objects in raw.values():
        if not isinstance(objects, list):
            continue
        for obj in objects:
            if not isinstance(obj, Mapping):
                continue
            raw_type = str(obj.get("object type", "")).strip().lower()
            cls_id = GT_TYPE_TO_CLASS_ID.get(raw_type)
            if cls_id is None:
                continue
            visible = obj.get("2d bounding box visible")
            if not isinstance(visible, Mapping):
                continue
            for cam_key, bbox in visible.items():
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                cam_id = str(cam_key).strip()
                area = (x2 - x1) * (y2 - y1)
                discovered_cameras.add(cam_id)
                if cls_id == 1:
                    forklift_all_areas.setdefault(cam_id, []).append(area)
                if area < min_box_area_px:
                    continue
                total_instances[cam_id] = total_instances.get(cam_id, 0) + 1
                if cls_id == 1:
                    forklift_areas.setdefault(cam_id, []).append(area)

    if available_cameras is not None:
        candidates = sorted({str(c).strip() for c in available_cameras if str(c).strip()})
    else:
        candidates = sorted(discovered_cameras)

    target_total = max(0, int(dense_count) + int(distant_forklift_count))
    if len(candidates) <= target_total:
        selected = tuple(candidates)
        return CameraSelection(
            scene_name=scene_name,
            total_available_cameras=len(candidates),
            dense_cameras=selected,
            distant_forklift_cameras=(),
            selected_cameras=selected,
        )

    def _forklift_count(cam: str) -> int:
        return len(forklift_areas.get(cam, ())) or len(forklift_all_areas.get(cam, ()))

    def _forklift_median_area(cam: str) -> float:
        areas = forklift_areas.get(cam) or forklift_all_areas.get(cam)
        if not areas:
            return float("inf")
        return float(statistics.median(areas))

    # 1. Pick top `dense_count` densest cameras across all 3 target classes.
    dense_ranked = sorted(
        candidates,
        key=lambda c: (-total_instances.get(c, 0), -_forklift_count(c), c),
    )
    dense_picked = dense_ranked[: max(0, int(dense_count))]
    picked_set = set(dense_picked)
    remaining = [c for c in candidates if c not in picked_set]

    # 2. Pick up to `distant_forklift_count` remaining cameras with smallest median forklift area.
    rem_with_forklift = [c for c in remaining if _forklift_count(c) > 0]
    rem_with_forklift.sort(
        key=lambda c: (
            _forklift_median_area(c),
            -_forklift_count(c),
            -total_instances.get(c, 0),
            c,
        )
    )
    distant_picked = rem_with_forklift[: max(0, int(distant_forklift_count))]
    picked_set.update(distant_picked)

    # Backfill if fewer than `distant_forklift_count` remaining cameras contain forklifts.
    slots_left = target_total - len(picked_set)
    if slots_left > 0:
        backfill = [c for c in remaining if c not in picked_set]
        backfill.sort(key=lambda c: (-total_instances.get(c, 0), c))
        extra = backfill[:slots_left]
        distant_picked.extend(extra)
        picked_set.update(extra)

    return CameraSelection(
        scene_name=scene_name,
        total_available_cameras=len(candidates),
        dense_cameras=tuple(dense_picked),
        distant_forklift_cameras=tuple(distant_picked),
        selected_cameras=tuple(sorted(picked_set)),
    )


def ensure_val_scene_symlink(
    drive_data_root: str | Path,
    raw_data_root: str | Path,
    *,
    val_scene_rel: str = "MTMC_Tracking_2026/val/Warehouse_020",
) -> Path:
    """Symlink the Drive validation scene into `raw_data_root` without copying MP4s."""
    drive_root = Path(drive_data_root)
    raw_root = Path(raw_data_root)
    rel_path = Path(val_scene_rel)

    candidates = [
        drive_root / rel_path,
        drive_root / "MTMC_Tracking_2026" / "val" / rel_path.name,
        drive_root / "val" / rel_path.name,
        drive_root / rel_path.name,
    ]
    source_dir = next((p for p in candidates if p.is_dir()), None)
    if source_dir is None:
        raise FileNotFoundError(
            f"Validation scene '{val_scene_rel}' not found under Drive root '{drive_root}'"
        )

    link_path = raw_root / rel_path
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == source_dir.resolve():
            return link_path
        link_path.unlink()
    elif link_path.exists():
        return link_path

    os.symlink(str(source_dir), str(link_path), target_is_directory=True)
    return link_path


def cleanup_raw_download_dir(raw_data_root: str | Path) -> int:
    """Safely remove downloaded raw MP4s and unlinks val symlinks without touching Drive."""
    raw_root = Path(raw_data_root)
    if not raw_root.exists():
        return 0

    removed_files = 0
    # Unlink symlinks first so Drive targets are never modified.
    for root, dirnames, filenames in os.walk(raw_root, topdown=True, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = root_path / dname
            if dpath.is_symlink():
                dpath.unlink()
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = root_path / fname
            if fpath.is_symlink():
                fpath.unlink()
            else:
                fpath.unlink()
                removed_files += 1

    shutil.rmtree(raw_root, ignore_errors=True)
    return removed_files


def _import_hf_hub() -> tuple[Any, Any]:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Downloading AI City scenes requires `huggingface_hub` "
            "(preinstalled on Colab or install via `pip install huggingface_hub`)."
        ) from exc
    return HfApi, hf_hub_download


def download_selected_aicity_scenes(
    train_scenes: Sequence[str],
    *,
    raw_data_root: str | Path,
    drive_data_root: str | Path | None = None,
    val_scene_rel: str = "MTMC_Tracking_2026/val/Warehouse_020",
    hf_repo_id: str = DEFAULT_HF_DATASET_REPO,
    hf_token: str | None = None,
    dense_count: int = 6,
    distant_forklift_count: int = 4,
    min_box_area_px: float = 256.0,
    list_scene_videos_fn: Callable[[str], list[str]] | None = None,
    download_file_fn: Callable[[str, Path], Path] | None = None,
) -> SceneDownloadSummary:
    """Download selected multi-camera AI City scenes onto local SSD and link validation."""
    raw_root = Path(raw_data_root)
    raw_root.mkdir(parents=True, exist_ok=True)

    api: Any | None = None
    hf_download_fn: Any | None = None
    if list_scene_videos_fn is None or download_file_fn is None:
        hf_api_cls, hf_download_fn = _import_hf_hub()
        api = hf_api_cls(token=hf_token)

    def _list_videos(scene_rel_posix: str) -> list[str]:
        if list_scene_videos_fn is not None:
            return list_scene_videos_fn(scene_rel_posix)
        assert api is not None
        entries = api.list_repo_tree(
            repo_id=hf_repo_id,
            repo_type="dataset",
            path_in_repo=f"{scene_rel_posix}/videos",
            recursive=False,
        )
        cam_stems: list[str] = []
        for entry in entries:
            entry_path = getattr(entry, "path", str(entry))
            if entry_path.lower().endswith(".mp4"):
                cam_stems.append(Path(entry_path).stem)
        return sorted(set(cam_stems))

    def _fetch(repo_rel_path: str) -> Path:
        target_path = raw_root / repo_rel_path
        if download_file_fn is not None:
            return download_file_fn(repo_rel_path, target_path)
        assert hf_download_fn is not None
        downloaded = hf_download_fn(
            repo_id=hf_repo_id,
            repo_type="dataset",
            filename=repo_rel_path,
            local_dir=str(raw_root),
            token=hf_token,
        )
        return Path(downloaded)

    selections: list[CameraSelection] = []
    downloaded_videos = 0
    skipped_existing = 0

    for scene_spec in train_scenes:
        scene_rel = Path(scene_spec).as_posix().strip("/")
        if not scene_rel.startswith("MTMC_Tracking_2026/"):
            scene_rel = f"MTMC_Tracking_2026/train/{Path(scene_spec).name}"

        gt_repo_rel = f"{scene_rel}/ground_truth.json"
        gt_local = raw_root / gt_repo_rel
        if not gt_local.is_file():
            gt_local = _fetch(gt_repo_rel)

        avail_cams = _list_videos(scene_rel)
        selection = select_diverse_cameras_from_gt(
            gt_local,
            available_cameras=avail_cams or None,
            dense_count=dense_count,
            distant_forklift_count=distant_forklift_count,
            min_box_area_px=min_box_area_px,
        )
        selections.append(selection)

        for cam_id in selection.selected_cameras:
            vid_repo_rel = f"{scene_rel}/videos/{cam_id}.mp4"
            vid_local = raw_root / vid_repo_rel
            if vid_local.is_file():
                skipped_existing += 1
            else:
                _fetch(vid_repo_rel)
                downloaded_videos += 1

    val_link: Path | None = None
    if drive_data_root is not None:
        val_link = ensure_val_scene_symlink(
            drive_data_root,
            raw_root,
            val_scene_rel=val_scene_rel,
        )

    return SceneDownloadSummary(
        raw_data_root=raw_root,
        total_scenes=len(selections),
        total_cameras_selected=sum(len(s.selected_cameras) for s in selections),
        downloaded_videos=downloaded_videos,
        skipped_existing_videos=skipped_existing,
        val_symlink_path=val_link,
        per_scene=tuple(selections),
    )


def pack_dataset_tar(dataset_dir: str | Path, tar_path: str | Path) -> Path:
    """Pack `dataset_dir` into an uncompressed `.tar` archive using atomic temp-file rename."""
    src_dir = Path(dataset_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found for archiving: {src_dir}")

    dst_tar = Path(tar_path)
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dst_tar.parent / f".{dst_tar.name}.tmp.{os.getpid()}"
    try:
        with tarfile.open(tmp_tar, mode="w") as archive:
            archive.add(src_dir, arcname=src_dir.name)
        os.replace(tmp_tar, dst_tar)
    except Exception:
        if tmp_tar.exists():
            tmp_tar.unlink(missing_ok=True)
        raise
    return dst_tar


def extract_dataset_tar(
    tar_path: str | Path,
    extract_parent_dir: str | Path,
    *,
    expected_dir_name: str = "warehouse_3class",
) -> Path:
    """Extract an uncompressed dataset `.tar` archive and validate `dataset.yaml` + stats."""
    archive_path = Path(tar_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Cached dataset archive not found: {archive_path}")

    parent_dir = Path(extract_parent_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r") as archive:
        archive.extractall(path=parent_dir, filter="data")

    extracted_dir = parent_dir / expected_dir_name
    dataset_yaml = extracted_dir / "dataset.yaml"
    dataset_stats = extracted_dir / "dataset_stats.json"
    if not dataset_yaml.is_file() or not dataset_stats.is_file():
        raise FileNotFoundError(
            f"Extracted dataset archive at '{extracted_dir}' is missing "
            "dataset.yaml or dataset_stats.json"
        )
    return extracted_dir


def prepare_resume_workspace(
    drive_export_dir: str | Path,
    local_train_out: str | Path,
    *,
    run_name: str = "yolo11s_warehouse_3class",
) -> Path:
    """Restore Drive `last.pt` (and optional `best.pt`/`results.csv`) into local Ultralytics run."""
    drive_dir = Path(drive_export_dir)
    src_last = drive_dir / "last.pt"
    if not src_last.is_file():
        raise FileNotFoundError(f"Cannot resume: 'last.pt' not found in '{drive_dir}'")

    local_run_dir = Path(local_train_out) / "ultralytics_runs" / run_name
    weights_dir = local_run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    dst_last = weights_dir / "last.pt"
    shutil.copy2(src_last, dst_last)

    src_best = drive_dir / "best.pt"
    if src_best.is_file():
        shutil.copy2(src_best, weights_dir / "best.pt")

    src_results = drive_dir / "results.csv"
    if src_results.is_file():
        shutil.copy2(src_results, local_run_dir / "results.csv")

    return dst_last
