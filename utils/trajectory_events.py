import json
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import math

from constant import DOUBLE_LINE_WIDTH, HALF_COURT_LINE_HEIGHT
from utils.velocity_plot import compute_interval_velocities, smooth_velocity_series
Point = Tuple[float, float]


@dataclass(frozen=True)
class HitEvent:
    frame: int
    x: float
    y: float


@dataclass(frozen=True)
class SpeedEvent:
    frame: int
    player: str
    speed_mps: float
    avg_speed_mps: float
    avg_p1_mps: float
    avg_p2_mps: float


@dataclass(frozen=True)
class BounceEvent:
    frame: int
    x: float
    y: float


def detect_hits_by_vertical_flip(
    centers: List[Optional[Point]],
    cooldown_frames: int = 4,
    min_run_frames: int = 3,
    min_run_distance: float = 12.0,
    min_post_frames: int = 3,
    min_post_distance: float = 12.0,
) -> List[HitEvent]:
    hits: List[HitEvent] = []
    last_hit_frame = -cooldown_frames - 1
    prev_point: Optional[Point] = None
    prev_dy: Optional[float] = None
    prev_sign: Optional[int] = None
    run_frames = 0
    run_distance = 0.0

    for idx, point in enumerate(centers):
        if point is None:
            prev_point = None
            prev_dy = None
            prev_sign = None
            run_frames = 0
            run_distance = 0.0
            continue

        x, y = point
        if not (math.isfinite(x) and math.isfinite(y)):
            prev_point = None
            prev_dy = None
            prev_sign = None
            run_frames = 0
            run_distance = 0.0
            continue

        if prev_point is None:
            prev_point = (x, y)
            prev_dy = None
            prev_sign = None
            run_frames = 0
            run_distance = 0.0
            continue

        dy = y - prev_point[1]
        sign = 1 if dy > 0 else -1
        if prev_sign is None or sign == prev_sign:
            run_frames += 1
            run_distance += abs(dy)
        else:
            post_frames = 1
            post_distance = abs(dy)
            last_y = y
            for j in range(idx + 1, len(centers)):
                next_point = centers[j]
                if next_point is None:
                    break
                nx, ny = next_point
                if not (math.isfinite(nx) and math.isfinite(ny)):
                    break
                ndy = ny - last_y
                next_sign = 1 if ndy > 0 else -1
                if next_sign != sign:
                    break
                post_frames += 1
                post_distance += abs(ndy)
                last_y = ny

            if (
                run_frames >= min_run_frames
                and run_distance >= min_run_distance
                and post_frames >= min_post_frames
                and post_distance >= min_post_distance
                and idx - last_hit_frame > cooldown_frames
            ):
                hit_idx = idx - 1
                hit_point = centers[hit_idx]
                if hit_point is not None:
                    hits.append(HitEvent(frame=hit_idx, x=float(hit_point[0]), y=float(hit_point[1])))
                    last_hit_frame = hit_idx
            run_frames = 1
            run_distance = abs(dy)

        prev_sign = sign

        prev_point = (x, y)
        prev_dy = dy

    return hits


def save_hit_events(path: str, hits: List[HitEvent]) -> None:
    payload = [asdict(hit) for hit in hits]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_hit_speeds(
    hits: List[HitEvent],
    trajectory_norm: List[Optional[Point]],
    fps: float,
) -> List[SpeedEvent]:
    speeds: List[SpeedEvent] = []
    if fps <= 0:
        return speeds

    court_width = DOUBLE_LINE_WIDTH
    court_length = HALF_COURT_LINE_HEIGHT * 2.0
    all_speeds: List[float] = []
    p1_speeds: List[float] = []
    p2_speeds: List[float] = []

    for i in range(1, len(hits)):
        prev_hit = hits[i - 1]
        curr_hit = hits[i]
        prev_pos = trajectory_norm[prev_hit.frame] if prev_hit.frame < len(trajectory_norm) else None
        curr_pos = trajectory_norm[curr_hit.frame] if curr_hit.frame < len(trajectory_norm) else None
        if prev_pos is None or curr_pos is None:
            continue

        dx = (curr_pos[0] - prev_pos[0]) * court_width
        dy = (curr_pos[1] - prev_pos[1]) * court_length
        distance = math.hypot(dx, dy)
        delta_frames = curr_hit.frame - prev_hit.frame
        if delta_frames <= 0:
            continue
        time_s = delta_frames / fps
        speed_mps = distance / time_s

        player = "player1" if (i - 1) % 2 == 0 else "player2"
        all_speeds.append(speed_mps)
        if player == "player1":
            p1_speeds.append(speed_mps)
        else:
            p2_speeds.append(speed_mps)
        avg_speed = sum(all_speeds) / len(all_speeds)
        avg_p1 = sum(p1_speeds) / len(p1_speeds) if p1_speeds else 0.0
        avg_p2 = sum(p2_speeds) / len(p2_speeds) if p2_speeds else 0.0
        speeds.append(
            SpeedEvent(
                frame=curr_hit.frame,
                player=player,
                speed_mps=speed_mps,
                avg_speed_mps=avg_speed,
                avg_p1_mps=avg_p1,
                avg_p2_mps=avg_p2,
            )
        )

    return speeds


def detect_bounces_by_velocity(
    hits: List[HitEvent],
    trajectory_norm: List[Optional[Point]],
    centers: List[Optional[Point]],
    fps: float,
    median_window: int = 7,
    mean_window: int = 5,
    spike_ratio: float = 3.0,
    spike_threshold: float = 5.0,
) -> List[BounceEvent]:
    bounces: List[BounceEvent] = []
    if fps <= 0:
        return bounces

    mid_frames, speeds, _, vy_list = compute_interval_velocities(trajectory_norm, fps)
    if len(speeds) < 6:
        return bounces
    speeds = smooth_velocity_series(
        speeds,
        median_window=median_window,
        mean_window=mean_window,
        spike_ratio=spike_ratio,
    )

    last_bounce_frame = -9999
    hit_frames = [hit.frame for hit in hits]
    segment_bounds: List[Tuple[int, int]] = []
    if hit_frames:
        segment_bounds.append((0, hit_frames[0]))
        for seg_idx in range(1, len(hit_frames)):
            segment_bounds.append((hit_frames[seg_idx - 1], hit_frames[seg_idx]))
        segment_bounds.append((hit_frames[-1], len(centers) - 1))
    else:
        segment_bounds.append((0, len(centers) - 1))

    for seg_start, seg_end in segment_bounds:
        if seg_end <= seg_start:
            continue

        seg_indices: List[int] = [
            i
            for i, mf in enumerate(mid_frames)
            if seg_start <= mf <= seg_end
        ]
        if not seg_indices:
            continue

        seg_vy = [vy_list[i] for i in seg_indices]
        avg_vy = sum(seg_vy) / len(seg_vy)
        if avg_vy == 0:
            continue

        for i in seg_indices:
            center_speed = speeds[i]
            prev_indices = [j for j in seg_indices if i - 3 <= j < i]
            if not prev_indices:
                continue
            prev_speeds = [speeds[j] for j in prev_indices]

            if avg_vy > 0:
                # Speed drop: current below threshold, any of previous 1-3 above threshold.
                is_spike = center_speed < spike_threshold and any(
                    s > spike_threshold for s in prev_speeds
                )
            else:
                # Speed increase: current above threshold, any of previous 1-3 below threshold.
                is_spike = center_speed > spike_threshold and any(
                    s < spike_threshold for s in prev_speeds
                )
            if not is_spike:
                continue

            frame = int(math.floor(mid_frames[i] + 0.5))
            if frame < 0 or frame >= len(centers):
                continue
            if any(0 <= frame - hf <= 10 for hf in hit_frames):
                continue
            if frame - last_bounce_frame <= 10:
                continue
            point = centers[frame]
            if point is None:
                continue
            x, y = point
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            bounces.append(BounceEvent(frame=frame, x=float(x), y=float(y)))
            last_bounce_frame = frame
            break

    return bounces
