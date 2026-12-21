"""Deterministic synthetic detection and track scenarios for GPU-free CPU validation."""

from __future__ import annotations

from dataclasses import dataclass

from warehouse_vision.contracts.models import Detection, Track


@dataclass(frozen=True)
class SyntheticFrameData:
    """Ground-truth detections and tracks for a single synthetic frame."""

    frame_index: int
    timestamp_sec: float
    detections: list[Detection]
    tracks: list[Track]


@dataclass(frozen=True)
class SyntheticScenario:
    """Complete deterministic synthetic video scenario."""

    name: str
    width: int
    height: int
    fps: float
    frames: list[SyntheticFrameData]

    def get_frame(self, frame_index: int) -> SyntheticFrameData | None:
        if 0 <= frame_index < len(self.frames):
            return self.frames[frame_index]
        return None


def _make_bbox(
    cx: float, bottom_y: float, width: float, height: float
) -> tuple[float, float, float, float]:
    half_w = width / 2.0
    return (cx - half_w, bottom_y - height, cx + half_w, bottom_y)


def _append_actor(
    dets: list[Detection],
    trks: list[Track],
    age_by_id: dict[int, int],
    hits_by_id: dict[int, int],
    *,
    frame_index: int,
    timestamp_sec: float,
    track_id: int,
    class_id: int,
    class_name: str,
    cx: float,
    bottom_y: float,
    box_w: float,
    box_h: float,
    conf: float = 0.92,
) -> None:
    bbox = _make_bbox(cx, bottom_y, box_w, box_h)
    age_by_id[track_id] = age_by_id.get(track_id, 0) + 1
    hits_by_id[track_id] = hits_by_id.get(track_id, 0) + 1
    dets.append(
        Detection(
            bbox_xyxy=bbox,
            confidence=conf,
            class_id=class_id,
            class_name=class_name,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )
    )
    trks.append(
        Track(
            track_id=track_id,
            bbox_xyxy=bbox,
            confidence=conf,
            class_id=class_id,
            class_name=class_name,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            age_frames=age_by_id[track_id],
            hits=hits_by_id[track_id],
        )
    )


def build_warehouse_mixed_demo(
    *,
    num_frames: int = 150,
    fps: float = 10.0,
    width: int = 1280,
    height: int = 720,
) -> SyntheticScenario:
    """Build a 15-second deterministic warehouse demo matching `configs/synthetic_demo.yaml`.

    Scenario highlights:
    - Track 1 (`person`): Enters `safety_forklift_lane`, suffers a 2-frame detection dropout
      (frames 20-21) within the grace period, crosses `min_dwell_sec=1.5s` to trigger
      `SAFETY_VIOLATION` without resetting dwell, exits past grace period, and later re-enters
      to open a second distinct dwell session (`s2`).
    - Track 2 (`person`): Crosses `main_aisle_gate` left->right (`LINE_CROSS_IN`), dwells in
      `loading_dock_dwell` past `min_dwell_sec=3.0s` (`DWELL_THRESHOLD_REACHED`), then exits
      and crosses `main_aisle_gate` right->left (`LINE_CROSS_OUT`), staying right of `x=576`.
    - Track 3 (`forklift`): Drives across all zones and the counting line; must produce zero
      events for `person`-only zones (validating YAML class filtering).
    """
    frames: list[SyntheticFrameData] = []
    age_by_id: dict[int, int] = {}
    hits_by_id: dict[int, int] = {}

    for frame_idx in range(num_frames):
        ts = round(frame_idx / fps, 6)
        dets: list[Detection] = []
        trks: list[Track] = []

        # Actor 1 (person): safety violation + 2-frame dropout (frames 20-21) + exit + re-entry.
        if frame_idx not in (20, 21):
            if 0 <= frame_idx <= 15:
                cx1 = 60.0 + 15.0 * frame_idx
            elif 16 <= frame_idx <= 30:
                cx1 = 285.0
            elif 31 <= frame_idx <= 45:
                cx1 = 285.0 - 15.0 * (frame_idx - 30)
            elif 46 <= frame_idx <= 75:
                cx1 = 60.0
            elif 76 <= frame_idx <= 86:
                cx1 = 60.0 + 15.0 * (frame_idx - 76)
            elif 87 <= frame_idx <= 105:
                cx1 = 210.0
            elif 106 <= frame_idx <= 116:
                cx1 = 210.0 - 15.0 * (frame_idx - 105)
            else:
                cx1 = 45.0
            _append_actor(
                dets,
                trks,
                age_by_id,
                hits_by_id,
                frame_index=frame_idx,
                timestamp_sec=ts,
                track_id=1,
                class_id=0,
                class_name="person",
                cx=cx1,
                bottom_y=400.0,
                box_w=60.0,
                box_h=140.0,
                conf=0.93,
            )

        # Actor 2 (person): line cross IN -> loading dock dwell > 3s -> line cross OUT.
        if 10 <= frame_idx <= 85:
            if frame_idx <= 29:
                cx2 = 590.0 + 10.0 * (frame_idx - 10)
            elif frame_idx <= 65:
                cx2 = 780.0
            else:
                cx2 = 780.0 - 10.0 * (frame_idx - 65)
            _append_actor(
                dets,
                trks,
                age_by_id,
                hits_by_id,
                frame_index=frame_idx,
                timestamp_sec=ts,
                track_id=2,
                class_id=0,
                class_name="person",
                cx=cx2,
                bottom_y=420.0,
                box_w=60.0,
                box_h=140.0,
                conf=0.91,
            )

        # Actor 3 (forklift): traverses every zone & line; filtered out by person-only zones.
        if 15 <= frame_idx <= 85:
            cx3 = 100.0 + 10.0 * (frame_idx - 15)
            _append_actor(
                dets,
                trks,
                age_by_id,
                hits_by_id,
                frame_index=frame_idx,
                timestamp_sec=ts,
                track_id=3,
                class_id=1,
                class_name="forklift",
                cx=cx3,
                bottom_y=460.0,
                box_w=120.0,
                box_h=100.0,
                conf=0.89,
            )

        frames.append(
            SyntheticFrameData(
                frame_index=frame_idx,
                timestamp_sec=ts,
                detections=dets,
                tracks=trks,
            )
        )

    return SyntheticScenario(
        name="warehouse_mixed_demo",
        width=width,
        height=height,
        fps=fps,
        frames=frames,
    )


def get_synthetic_scenario(
    name: str,
    *,
    num_frames: int | None = None,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> SyntheticScenario:
    """Resolve a built-in synthetic scenario by name."""
    if name == "warehouse_mixed_demo":
        return build_warehouse_mixed_demo(
            num_frames=num_frames or 150,
            fps=fps or 10.0,
            width=width or 1280,
            height=height or 720,
        )
    raise ValueError(f"Unknown synthetic scenario '{name}'. Available: warehouse_mixed_demo")
