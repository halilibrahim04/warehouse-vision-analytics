"""NumPy/SciPy MOT evaluation engine computing HOTA, DetA, AssA, IDF1, MOTA, and IDSW."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from warehouse_vision.evaluation.ground_truth import MOTBox
from warehouse_vision.trackers.iou import compute_iou_matrix

_DEFAULT_HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
_EPS = 1e-9


@dataclass(frozen=True)
class MOTMetricsResult:
    """Complete multi-object tracking evaluation result.

    Ratio metrics are `None` (JSON `null`, Markdown `"-"`) when both `num_gt == 0`
    and `num_pred == 0` so absent classes are never reported as `1.0000`.
    """

    hota: float | None
    deta: float | None
    assa: float | None
    loca: float | None
    idf1: float | None
    idp: float | None
    idr: float | None
    mota: float | None
    idsw: int
    precision: float | None
    recall: float | None
    num_frames: int
    num_gt: int
    num_pred: int
    num_tp: int
    num_fp: int
    num_fn: int
    iou_threshold: float

    def to_dict(self) -> dict[str, Any]:
        def _round_opt(val: float | None) -> float | None:
            return round(val, 6) if val is not None else None

        return {
            "hota": _round_opt(self.hota),
            "deta": _round_opt(self.deta),
            "assa": _round_opt(self.assa),
            "loca": _round_opt(self.loca),
            "idf1": _round_opt(self.idf1),
            "idp": _round_opt(self.idp),
            "idr": _round_opt(self.idr),
            "mota": _round_opt(self.mota),
            "idsw": self.idsw,
            "precision": _round_opt(self.precision),
            "recall": _round_opt(self.recall),
            "num_frames": self.num_frames,
            "num_gt": self.num_gt,
            "num_pred": self.num_pred,
            "num_tp": self.num_tp,
            "num_fp": self.num_fp,
            "num_fn": self.num_fn,
            "iou_threshold": self.iou_threshold,
        }


def _boxes_to_array(boxes: Sequence[MOTBox]) -> np.ndarray:
    if not boxes:
        return np.empty((0, 4), dtype=np.float64)
    return np.asarray([b.bbox_xyxy for b in boxes], dtype=np.float64)


def _compute_clear_mot(
    frame_indices: list[int],
    gt_frames: Mapping[int, Sequence[MOTBox]],
    pred_frames: Mapping[int, Sequence[MOTBox]],
    iou_matrices: dict[int, np.ndarray],
    *,
    iou_threshold: float,
) -> tuple[float, int, int, int, int, int, int]:
    """Compute CLEAR MOT (MOTA, IDSW, TP, FP, FN, total_gt, total_pred)."""
    prev_match_for_gt: dict[int, int] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_gt = 0
    total_pred = 0

    for frame_idx in frame_indices:
        gts = gt_frames.get(frame_idx, ())
        preds = pred_frames.get(frame_idx, ())
        n_gt = len(gts)
        n_pred = len(preds)
        total_gt += n_gt
        total_pred += n_pred

        if n_gt == 0:
            total_fp += n_pred
            continue
        if n_pred == 0:
            total_fn += n_gt
            continue

        iou_mat = iou_matrices[frame_idx]
        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()
        frame_matches: list[tuple[int, int]] = []

        # Step 1 (CLEAR MOT 2008): keep previous ID associations if overlap remains >= threshold.
        pred_id_to_col = {pred.track_id: col for col, pred in enumerate(preds)}
        for row, gt in enumerate(gts):
            prev_pred_id = prev_match_for_gt.get(gt.track_id)
            if prev_pred_id is None:
                continue
            col = pred_id_to_col.get(prev_pred_id)
            if col is None or col in matched_pred_indices:
                continue
            if iou_mat[row, col] + _EPS >= iou_threshold:
                matched_gt_indices.add(row)
                matched_pred_indices.add(col)
                frame_matches.append((row, col))

        # Step 2: Hungarian matching on remaining unmatched GT and Pred boxes.
        rem_rows = [r for r in range(n_gt) if r not in matched_gt_indices]
        rem_cols = [c for c in range(n_pred) if c not in matched_pred_indices]
        if rem_rows and rem_cols:
            sub_iou = iou_mat[np.ix_(rem_rows, rem_cols)]
            cost = np.where(sub_iou + _EPS >= iou_threshold, 1.0 - sub_iou, 1e6)
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, ci in zip(r_ind, c_ind, strict=True):
                if cost[ri, ci] < 1e5:
                    frame_matches.append((rem_rows[int(ri)], rem_cols[int(ci)]))

        for row, col in frame_matches:
            gt_id = gts[row].track_id
            pred_id = preds[col].track_id
            if gt_id in prev_match_for_gt and prev_match_for_gt[gt_id] != pred_id:
                total_idsw += 1
            prev_match_for_gt[gt_id] = pred_id

        tp_f = len(frame_matches)
        total_tp += tp_f
        total_fn += n_gt - tp_f
        total_fp += n_pred - tp_f

    if total_gt == 0:
        mota = 1.0 if total_fp == 0 else 0.0
    else:
        mota = 1.0 - (total_fn + total_fp + total_idsw) / total_gt

    return (mota, total_idsw, total_tp, total_fp, total_fn, total_gt, total_pred)


def _compute_idf1(
    frame_indices: list[int],
    gt_frames: Mapping[int, Sequence[MOTBox]],
    pred_frames: Mapping[int, Sequence[MOTBox]],
    iou_matrices: dict[int, np.ndarray],
    gt_id_to_idx: dict[int, int],
    pred_id_to_idx: dict[int, int],
    *,
    total_gt: int,
    total_pred: int,
    iou_threshold: float,
) -> tuple[float, float, float]:
    """Compute trajectory-level Identity metrics (IDF1, IDP, IDR) via global bipartite matching."""
    if total_gt == 0 and total_pred == 0:
        return (1.0, 1.0, 1.0)
    if total_gt == 0 or total_pred == 0:
        return (0.0, 0.0, 0.0)

    n_gt_ids = len(gt_id_to_idx)
    n_pred_ids = len(pred_id_to_idx)
    potential_matches = np.zeros((n_gt_ids, n_pred_ids), dtype=np.float64)

    for frame_idx in frame_indices:
        gts = gt_frames.get(frame_idx, ())
        preds = pred_frames.get(frame_idx, ())
        if not gts or not preds:
            continue
        iou_mat = iou_matrices[frame_idx]
        rows, cols = np.where(iou_mat + _EPS >= iou_threshold)
        for r, c in zip(rows, cols, strict=True):
            g_idx = gt_id_to_idx[gts[int(r)].track_id]
            p_idx = pred_id_to_idx[preds[int(c)].track_id]
            potential_matches[g_idx, p_idx] += 1.0

    r_ind, c_ind = linear_sum_assignment(-potential_matches)
    idtp = float(potential_matches[r_ind, c_ind].sum())
    idp = idtp / total_pred if total_pred > 0 else 0.0
    idr = idtp / total_gt if total_gt > 0 else 0.0
    idf1 = (2.0 * idtp) / (total_gt + total_pred) if (total_gt + total_pred) > 0 else 0.0
    return (idf1, idp, idr)


def _compute_hota(
    frame_indices: list[int],
    gt_frames: Mapping[int, Sequence[MOTBox]],
    pred_frames: Mapping[int, Sequence[MOTBox]],
    iou_matrices: dict[int, np.ndarray],
    gt_id_to_idx: dict[int, int],
    pred_id_to_idx: dict[int, int],
    gt_id_counts: np.ndarray,
    pred_id_counts: np.ndarray,
    *,
    total_gt: int,
    total_pred: int,
    alphas: Sequence[float],
) -> tuple[float, float, float, float]:
    """Compute HOTA, DetA, AssA, and LocA averaged across localization thresholds `alphas`."""
    if total_gt == 0 and total_pred == 0:
        return (1.0, 1.0, 1.0, 1.0)
    if total_gt == 0 or total_pred == 0:
        return (0.0, 0.0, 0.0, 0.0)

    n_gt_ids = len(gt_id_to_idx)
    n_pred_ids = len(pred_id_to_idx)

    # Precompute frame-level ID index arrays for fast vectorized lookups across all alphas.
    frame_gt_idx: dict[int, np.ndarray] = {}
    frame_pred_idx: dict[int, np.ndarray] = {}
    for frame_idx in frame_indices:
        gts = gt_frames.get(frame_idx, ())
        preds = pred_frames.get(frame_idx, ())
        if gts and preds:
            frame_gt_idx[frame_idx] = np.asarray(
                [gt_id_to_idx[g.track_id] for g in gts], dtype=np.int64
            )
            frame_pred_idx[frame_idx] = np.asarray(
                [pred_id_to_idx[p.track_id] for p in preds], dtype=np.int64
            )

    hota_vals: list[float] = []
    deta_vals: list[float] = []
    assa_vals: list[float] = []
    loca_vals: list[float] = []

    for alpha in alphas:
        # Pass 1: global soft alignment score for HOTA tie-breaking (Luiten et al. / TrackEval).
        potential_sim = np.zeros((n_gt_ids, n_pred_ids), dtype=np.float64)
        for frame_idx, g_indices in frame_gt_idx.items():
            p_indices = frame_pred_idx[frame_idx]
            sim = iou_matrices[frame_idx]
            valid = np.where(sim + _EPS >= alpha, sim, 0.0)
            np.add.at(potential_sim, (g_indices[:, None], p_indices[None, :]), valid)

        denom_global = gt_id_counts[:, None] + pred_id_counts[None, :] - potential_sim
        global_align = np.where(denom_global > 0.0, potential_sim / denom_global, 0.0)

        # Pass 2: per-frame optimal matching maximizing global alignment * IoU subject to IoU>=a.
        tpa_matrix = np.zeros((n_gt_ids, n_pred_ids), dtype=np.float64)
        tp_alpha = 0
        iou_sum_alpha = 0.0

        for frame_idx, g_indices in frame_gt_idx.items():
            p_indices = frame_pred_idx[frame_idx]
            sim = iou_matrices[frame_idx]
            if not np.any(sim + _EPS >= alpha):
                continue
            align_sub = global_align[np.ix_(g_indices, p_indices)]
            score = np.where(sim + _EPS >= alpha, (align_sub + 1e-6) * sim, 0.0)

            r_ind, c_ind = linear_sum_assignment(-score)
            for ri, ci in zip(r_ind, c_ind, strict=True):
                if sim[ri, ci] + _EPS >= alpha:
                    tp_alpha += 1
                    iou_sum_alpha += float(sim[ri, ci])
                    tpa_matrix[g_indices[ri], p_indices[ci]] += 1.0

        fn_alpha = total_gt - tp_alpha
        fp_alpha = total_pred - tp_alpha
        det_denom = tp_alpha + fn_alpha + fp_alpha
        deta = tp_alpha / det_denom if det_denom > 0 else 0.0

        if tp_alpha > 0:
            nz_g, nz_p = np.nonzero(tpa_matrix)
            tpa_vals = tpa_matrix[nz_g, nz_p]
            assoc_denom = gt_id_counts[nz_g] + pred_id_counts[nz_p] - tpa_vals
            assa = float(np.sum((tpa_vals * tpa_vals) / assoc_denom) / tp_alpha)
            loca = iou_sum_alpha / tp_alpha
        else:
            assa = 0.0
            loca = 0.0

        hota = float(np.sqrt(max(0.0, deta * assa)))
        deta_vals.append(deta)
        assa_vals.append(assa)
        hota_vals.append(hota)
        loca_vals.append(loca)

    return (
        float(np.mean(hota_vals)),
        float(np.mean(deta_vals)),
        float(np.mean(assa_vals)),
        float(np.mean(loca_vals)),
    )


def evaluate_mot(
    gt_frames: Mapping[int, Sequence[MOTBox]],
    pred_frames: Mapping[int, Sequence[MOTBox]],
    *,
    iou_threshold: float = 0.5,
    hota_alphas: Sequence[float] = _DEFAULT_HOTA_ALPHAS,
    frame_indices: Iterable[int] | None = None,
) -> MOTMetricsResult:
    """Evaluate predicted tracks against ground truth using HOTA, IDF1, MOTA, and IDSW.

    Args:
        gt_frames: Mapping `frame_index -> list[MOTBox]` for ground truth.
        pred_frames: Mapping `frame_index -> list[MOTBox]` for tracker predictions.
        iou_threshold: IoU threshold for CLEAR MOT (MOTA, IDSW) and IDF1 (default 0.5).
        hota_alphas: Sequence of localization IoU thresholds for HOTA (default 0.05..0.95).
        frame_indices: Optional explicit subset of frame indices to evaluate (e.g., `range(N)`
            when running on a truncated video slice so unprocessed tail GT frames are excluded).
    """
    if frame_indices is not None:
        ordered_frames = sorted(set(frame_indices))
    else:
        ordered_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    # Collect unique IDs, appearance counts, and pairwise IoU matrices once across all frames.
    gt_id_to_idx: dict[int, int] = {}
    pred_id_to_idx: dict[int, int] = {}
    gt_counts_list: list[int] = []
    pred_counts_list: list[int] = []
    iou_matrices: dict[int, np.ndarray] = {}

    for frame_idx in ordered_frames:
        gts = gt_frames.get(frame_idx, ())
        preds = pred_frames.get(frame_idx, ())
        for g in gts:
            idx = gt_id_to_idx.get(g.track_id)
            if idx is None:
                gt_id_to_idx[g.track_id] = len(gt_counts_list)
                gt_counts_list.append(1)
            else:
                gt_counts_list[idx] += 1
        for p in preds:
            idx = pred_id_to_idx.get(p.track_id)
            if idx is None:
                pred_id_to_idx[p.track_id] = len(pred_counts_list)
                pred_counts_list.append(1)
            else:
                pred_counts_list[idx] += 1

        if gts and preds:
            iou_matrices[frame_idx] = compute_iou_matrix(
                _boxes_to_array(gts),
                _boxes_to_array(preds),
            )

    mota, idsw, tp, fp, fn, total_gt, total_pred = _compute_clear_mot(
        ordered_frames,
        gt_frames,
        pred_frames,
        iou_matrices,
        iou_threshold=iou_threshold,
    )

    if total_gt == 0 and total_pred == 0:
        return MOTMetricsResult(
            hota=None,
            deta=None,
            assa=None,
            loca=None,
            idf1=None,
            idp=None,
            idr=None,
            mota=None,
            idsw=0,
            precision=None,
            recall=None,
            num_frames=len(ordered_frames),
            num_gt=0,
            num_pred=0,
            num_tp=0,
            num_fp=0,
            num_fn=0,
            iou_threshold=iou_threshold,
        )

    idf1, idp, idr = _compute_idf1(
        ordered_frames,
        gt_frames,
        pred_frames,
        iou_matrices,
        gt_id_to_idx,
        pred_id_to_idx,
        total_gt=total_gt,
        total_pred=total_pred,
        iou_threshold=iou_threshold,
    )

    gt_id_counts = np.asarray(gt_counts_list, dtype=np.float64)
    pred_id_counts = np.asarray(pred_counts_list, dtype=np.float64)
    hota, deta, assa, loca = _compute_hota(
        ordered_frames,
        gt_frames,
        pred_frames,
        iou_matrices,
        gt_id_to_idx,
        pred_id_to_idx,
        gt_id_counts,
        pred_id_counts,
        total_gt=total_gt,
        total_pred=total_pred,
        alphas=hota_alphas,
    )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return MOTMetricsResult(
        hota=hota,
        deta=deta,
        assa=assa,
        loca=loca,
        idf1=idf1,
        idp=idp,
        idr=idr,
        mota=mota,
        idsw=idsw,
        precision=precision,
        recall=recall,
        num_frames=len(ordered_frames),
        num_gt=total_gt,
        num_pred=total_pred,
        num_tp=tp,
        num_fp=fp,
        num_fn=fn,
        iou_threshold=iou_threshold,
    )


def evaluate_mot_by_class(
    gt_frames: Mapping[int, Sequence[MOTBox]],
    pred_frames: Mapping[int, Sequence[MOTBox]],
    *,
    iou_threshold: float = 0.5,
    hota_alphas: Sequence[float] = _DEFAULT_HOTA_ALPHAS,
    frame_indices: Iterable[int] | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, MOTMetricsResult]:
    """Compute per-class MOT metrics (HOTA, IDF1, MOTA, IDSW) over aligned frame indices."""
    if frame_indices is not None:
        ordered_frames = sorted(set(frame_indices))
    else:
        ordered_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    if classes is not None:
        ordered_classes: list[str] = []
        for cls_name in classes:
            norm = cls_name.strip().lower()
            if norm and norm not in ordered_classes:
                ordered_classes.append(norm)
    else:
        discovered: set[str] = set()
        for frame_idx in ordered_frames:
            for box in gt_frames.get(frame_idx, ()):
                norm = box.class_name.strip().lower()
                if norm:
                    discovered.add(norm)
            for box in pred_frames.get(frame_idx, ()):
                norm = box.class_name.strip().lower()
                if norm:
                    discovered.add(norm)
        ordered_classes = sorted(discovered)

    results: dict[str, MOTMetricsResult] = {}
    for cls_name in ordered_classes:
        cls_gt = {
            f_idx: [b for b in gt_frames.get(f_idx, ()) if b.class_name.strip().lower() == cls_name]
            for f_idx in ordered_frames
        }
        cls_pred = {
            f_idx: [
                b for b in pred_frames.get(f_idx, ()) if b.class_name.strip().lower() == cls_name
            ]
            for f_idx in ordered_frames
        }
        results[cls_name] = evaluate_mot(
            cls_gt,
            cls_pred,
            iou_threshold=iou_threshold,
            hota_alphas=hota_alphas,
            frame_indices=ordered_frames,
        )
    return results


def compute_macro_mot_metrics(
    per_class: Mapping[str, MOTMetricsResult | Mapping[str, Any]],
) -> dict[str, Any]:
    """Average per-class MOT metrics across classes with `num_gt > 0` (excluding empty GT)."""
    metric_keys = (
        "hota",
        "deta",
        "assa",
        "loca",
        "idf1",
        "idp",
        "idr",
        "mota",
        "precision",
        "recall",
    )
    evaluated_classes: list[str] = []
    excluded_empty_gt_classes: list[str] = []
    values_by_metric: dict[str, list[float]] = {k: [] for k in metric_keys}

    for cls_name, raw in per_class.items():
        row = raw.to_dict() if isinstance(raw, MOTMetricsResult) else raw
        num_gt = int(row.get("num_gt", 0) or 0)
        if num_gt <= 0:
            excluded_empty_gt_classes.append(str(cls_name))
            continue
        evaluated_classes.append(str(cls_name))
        for key in metric_keys:
            val = row.get(key)
            if val is not None:
                values_by_metric[key].append(float(val))

    summary: dict[str, Any] = {
        "evaluated_classes": evaluated_classes,
        "excluded_empty_gt_classes": excluded_empty_gt_classes,
    }
    for key in metric_keys:
        vals = values_by_metric[key]
        summary[key] = round(float(np.mean(vals)), 6) if vals else None
    return summary
