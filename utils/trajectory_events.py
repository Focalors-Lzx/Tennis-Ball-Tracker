import json
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import math

from constant import DOUBLE_LINE_WIDTH, HALF_COURT_LINE_HEIGHT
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
