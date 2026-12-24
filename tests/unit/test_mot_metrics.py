"""Hand-verified unit tests for NumPy/SciPy HOTA, DetA, AssA, IDF1, MOTA, and IDSW metrics."""

from __future__ import annotations

import math

import pytest

from warehouse_vision.evaluation.ground_truth import MOTBox
from warehouse_vision.evaluation.mot_metrics import (
    compute_macro_mot_metrics,
    evaluate_mot,
    evaluate_mot_by_class,
)

_BOX_A = (100.0, 100.0, 200.0, 200.0)  # 100x100 box
_BOX_B = (400.0, 100.0, 500.0, 200.0)  # disjoint 100x100 box
_BOX_FP = (700.0, 300.0, 800.0, 400.0)  # disjoint false-positive box


def _box(
    frame_idx: int,
    track_id: int,
    bbox: tuple[float, float, float, float] = _BOX_A,
    class_name: str = "person",
) -> MOTBox:
    return MOTBox(frame_index=frame_idx, track_id=track_id, bbox_xyxy=bbox, class_name=class_name)


class TestHandVerifiedMOTMetrics:
    def test_perfect_tracking_zero_idsw(self) -> None:
        gt = {f: [_box(f, 1, _BOX_A)] for f in range(10)}
        pred = {f: [_box(f, 1, _BOX_A)] for f in range(10)}

        res = evaluate_mot(gt, pred)
        assert res.idsw == 0
        assert res.mota == pytest.approx(1.0)
        assert res.idf1 == pytest.approx(1.0)
        assert res.idp == pytest.approx(1.0)
        assert res.idr == pytest.approx(1.0)
        assert res.deta == pytest.approx(1.0)
        assert res.assa == pytest.approx(1.0)
        assert res.hota == pytest.approx(1.0)
        assert res.loca == pytest.approx(1.0)

    def test_single_id_switch_halfway(self) -> None:
        """GT=1 across 10 frames; Pred=1 on frames 0..4, switches to Pred=2 on frames 5..9.

        Hand derivation (IoU=1.0 across all 19 HOTA thresholds):
        - TP=10, FP=0, FN=0, IDSW=1 => MOTA = 1 - 1/10 = 0.9
        - Global 1-to-1 ID matching picks 5 matches => IDTP=5, IDF1 = 2*5/(10+10) = 0.5
        - DetA = 10/10 = 1.0
        - AssA = (1/10) * [5*(5/(10+5-5)) + 5*(5/(10+5-5))] = 0.5
        - HOTA = sqrt(1.0 * 0.5) = sqrt(0.5)
        """
        gt = {f: [_box(f, 1, _BOX_A)] for f in range(10)}
        pred = {f: [_box(f, 1 if f < 5 else 2, _BOX_A)] for f in range(10)}

        res = evaluate_mot(gt, pred)
        assert res.idsw == 1
        assert res.num_tp == 10
        assert res.num_fp == 0
        assert res.num_fn == 0
        assert res.mota == pytest.approx(0.9)
        assert res.idp == pytest.approx(0.5)
        assert res.idr == pytest.approx(0.5)
        assert res.idf1 == pytest.approx(0.5)
        assert res.deta == pytest.approx(1.0)
        assert res.assa == pytest.approx(0.5)
        assert res.hota == pytest.approx(math.sqrt(0.5))

    def test_two_track_identity_swap(self) -> None:
        """Two tracks GT={1,2} across 10 frames swap predicted IDs at frame 5.

        Hand derivation (IoU=1.0):
        - total_gt=20, total_pred=20, TP=20, FP=0, FN=0, IDSW=2 => MOTA = 1 - 2/20 = 0.9
        - Global 1-to-1 matching matches 5+5=10 => IDF1 = 2*10/40 = 0.5
        - Four (g, p) pairs each with TPA=5, gt_cnt=10, pred_cnt=10 => A = 5/(10+10-5) = 1/3
        - DetA = 1.0, AssA = 1/3, HOTA = sqrt(1/3)
        """
        gt = {f: [_box(f, 1, _BOX_A), _box(f, 2, _BOX_B)] for f in range(10)}
        pred = {
            f: (
                [_box(f, 1, _BOX_A), _box(f, 2, _BOX_B)]
                if f < 5
                else [_box(f, 2, _BOX_A), _box(f, 1, _BOX_B)]
            )
            for f in range(10)
        }

        res = evaluate_mot(gt, pred)
        assert res.idsw == 2
        assert res.mota == pytest.approx(0.9)
        assert res.idf1 == pytest.approx(0.5)
        assert res.deta == pytest.approx(1.0)
        assert res.assa == pytest.approx(1.0 / 3.0)
        assert res.hota == pytest.approx(math.sqrt(1.0 / 3.0))

    def test_false_positives_only(self) -> None:
        """GT=1 matched on all 10 frames plus a spurious Pred=99 on 5 frames.

        Hand derivation (IoU=1.0):
        - total_gt=10, total_pred=15, TP=10, FP=5, FN=0, IDSW=0 => MOTA = 1 - 5/10 = 0.5
        - IDTP=10 => IDP=10/15=2/3, IDR=1.0, IDF1 = 20/25 = 0.8
        - DetA = 10/(10+0+5) = 2/3, AssA = 1.0, HOTA = sqrt(2/3)
        """
        gt = {f: [_box(f, 1, _BOX_A)] for f in range(10)}
        pred = {
            f: ([_box(f, 1, _BOX_A), _box(f, 99, _BOX_FP)] if f < 5 else [_box(f, 1, _BOX_A)])
            for f in range(10)
        }

        res = evaluate_mot(gt, pred)
        assert res.idsw == 0
        assert res.num_fp == 5
        assert res.num_fn == 0
        assert res.mota == pytest.approx(0.5)
        assert res.idp == pytest.approx(2.0 / 3.0)
        assert res.idr == pytest.approx(1.0)
        assert res.idf1 == pytest.approx(0.8)
        assert res.deta == pytest.approx(2.0 / 3.0)
        assert res.assa == pytest.approx(1.0)
        assert res.hota == pytest.approx(math.sqrt(2.0 / 3.0))

    def test_missed_detections_false_negatives(self) -> None:
        """GT=1 across 10 frames; Pred=1 present on 7 frames, missed on frames 3, 6, 9.

        Hand derivation (IoU=1.0):
        - total_gt=10, total_pred=7, TP=7, FP=0, FN=3, IDSW=0 => MOTA = 1 - 3/10 = 0.7
        - IDTP=7 => IDP=1.0, IDR=0.7, IDF1 = 14/17
        - DetA = 7/10 = 0.7, AssA = 7/(10+7-7) = 0.7, HOTA = 0.7
        """
        gt = {f: [_box(f, 1, _BOX_A)] for f in range(10)}
        pred = {f: ([] if f in (3, 6, 9) else [_box(f, 1, _BOX_A)]) for f in range(10)}

        res = evaluate_mot(gt, pred)
        assert res.idsw == 0
        assert res.num_tp == 7
        assert res.num_fn == 3
        assert res.num_fp == 0
        assert res.mota == pytest.approx(0.7)
        assert res.idp == pytest.approx(1.0)
        assert res.idr == pytest.approx(0.7)
        assert res.idf1 == pytest.approx(14.0 / 17.0)
        assert res.deta == pytest.approx(0.7)
        assert res.assa == pytest.approx(0.7)
        assert res.hota == pytest.approx(0.7)

    def test_partial_iou_localization_averages_across_hota_thresholds(self) -> None:
        """Boxes shifted horizontally to yield exact IoU = 52/100? Let's compute exact IoU:

        Box A = [0, 0, 100, 100] (area 10000)
        Shifted = [30, 0, 130, 100] -> inter = 70*100=7000, union = 13000 -> IoU = 7/13 ≈ 0.53846
        Matches thresholds 0.05..0.50 (10 of 19 alphas) and misses 0.55..0.95 (9 of 19 alphas).
        """
        gt_box = (0.0, 0.0, 100.0, 100.0)
        pred_box = (30.0, 0.0, 130.0, 100.0)
        gt = {f: [_box(f, 1, gt_box)] for f in range(5)}
        pred = {f: [_box(f, 1, pred_box)] for f in range(5)}

        res = evaluate_mot(gt, pred, iou_threshold=0.5)
        assert res.idsw == 0
        assert res.mota == pytest.approx(1.0)
        assert res.idf1 == pytest.approx(1.0)
        assert res.deta == pytest.approx(10.0 / 19.0)
        assert res.assa == pytest.approx(10.0 / 19.0)
        assert res.hota == pytest.approx(10.0 / 19.0)
        assert res.loca == pytest.approx((10.0 / 19.0) * (7.0 / 13.0))

    def test_truncated_frame_indices_excludes_unprocessed_tail_gt(self) -> None:
        gt = {f: [_box(f, 1, _BOX_A)] for f in range(20)}
        pred = {f: [_box(f, 1, _BOX_A)] for f in range(5)}

        res = evaluate_mot(gt, pred, frame_indices=range(5))
        assert res.num_frames == 5
        assert res.num_gt == 5
        assert res.hota == pytest.approx(1.0)
        assert res.idf1 == pytest.approx(1.0)
        assert res.mota == pytest.approx(1.0)
        assert res.idsw == 0

    def test_evaluate_mot_by_class_separates_multi_class_metrics(self) -> None:
        """Multi-class frames yield independent hand-verified metrics for each class."""
        gt = {
            f: [
                _box(f, 1, _BOX_A, class_name="person"),
                _box(f, 2, _BOX_B, class_name="forklift"),
                _box(f, 3, _BOX_FP, class_name="pallet_truck"),
            ]
            for f in range(10)
        }
        pred = {
            f: [
                # person: perfect tracking
                _box(f, 1, _BOX_A, class_name="person"),
                # forklift: single IDSW halfway -> MOTA=0.9, IDF1=0.5, HOTA=sqrt(0.5)
                _box(f, 2 if f < 5 else 20, _BOX_B, class_name="forklift"),
                # pallet_truck: 3 missed frames -> Recall=0.7, MOTA=0.7, HOTA=0.7
                *([] if f in (3, 6, 9) else [_box(f, 3, _BOX_FP, class_name="pallet_truck")]),
            ]
            for f in range(10)
        }

        by_cls = evaluate_mot_by_class(
            gt,
            pred,
            classes=["person", "forklift", "pallet_truck"],
        )
        assert list(by_cls.keys()) == ["person", "forklift", "pallet_truck"]

        assert by_cls["person"].hota == pytest.approx(1.0)
        assert by_cls["person"].recall == pytest.approx(1.0)
        assert by_cls["person"].idsw == 0

        assert by_cls["forklift"].idsw == 1
        assert by_cls["forklift"].mota == pytest.approx(0.9)
        assert by_cls["forklift"].idf1 == pytest.approx(0.5)
        assert by_cls["forklift"].hota == pytest.approx(math.sqrt(0.5))

        assert by_cls["pallet_truck"].num_fn == 3
        assert by_cls["pallet_truck"].recall == pytest.approx(0.7)
        assert by_cls["pallet_truck"].mota == pytest.approx(0.7)
        assert by_cls["pallet_truck"].hota == pytest.approx(0.7)

        # Auto-discovered classes return sorted keys when `classes=None`.
        discovered = evaluate_mot_by_class(gt, pred)
        assert list(discovered.keys()) == ["forklift", "pallet_truck", "person"]

    def test_empty_gt_class_absent_returns_none_and_false_positive_penalized(self) -> None:
        """GT=0 & Pred=0 yields None (not 1.0); GT=0 & Pred>0 yields Precision=0.0 penalty."""
        gt = {f: [_box(f, 1, _BOX_A, class_name="person")] for f in range(5)}
        pred = {
            f: [
                _box(f, 1, _BOX_A, class_name="person"),
                *([_box(f, 99, _BOX_B, class_name="forklift")] if f < 3 else []),
            ]
            for f in range(5)
        }

        by_cls = evaluate_mot_by_class(
            gt,
            pred,
            classes=["person", "forklift", "pallet_truck"],
        )

        # Absent class (GT=0, Pred=0) -> None in result and JSON dict (never 1.0000).
        absent = by_cls["pallet_truck"]
        assert absent.num_gt == 0
        assert absent.num_pred == 0
        assert absent.hota is None
        assert absent.deta is None
        assert absent.assa is None
        assert absent.idf1 is None
        assert absent.mota is None
        assert absent.precision is None
        assert absent.recall is None
        absent_dict = absent.to_dict()
        assert absent_dict["hota"] is None
        assert absent_dict["precision"] is None

        # False-positive-only class (GT=0, Pred>0) -> penalized Precision=0.0, HOTA=0.0.
        fp_only = by_cls["forklift"]
        assert fp_only.num_gt == 0
        assert fp_only.num_pred == 3
        assert fp_only.num_fp == 3
        assert fp_only.precision == pytest.approx(0.0)
        assert fp_only.recall == pytest.approx(0.0)
        assert fp_only.hota == pytest.approx(0.0)
        assert fp_only.mota == pytest.approx(0.0)

        # Macro average excludes empty-GT classes (`forklift` and `pallet_truck`).
        macro = compute_macro_mot_metrics(by_cls)
        assert macro["evaluated_classes"] == ["person"]
        assert macro["excluded_empty_gt_classes"] == ["forklift", "pallet_truck"]
        assert macro["hota"] == pytest.approx(1.0)
        assert macro["precision"] == pytest.approx(1.0)
