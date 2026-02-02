import math
import os
from typing import List, Optional, Tuple

import matplotlib

from constant import DOUBLE_LINE_WIDTH, HALF_COURT_LINE_HEIGHT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Point = Tuple[float, float]


def load_keyframe_marks(path: str) -> Tuple[List[int], List[int]]:
    hits: List[int] = []
    bounces: List[int] = []
    if not path or not os.path.exists(path):
        return hits, bounces

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            tag, payload = line.split(":", 1)
            tag = tag.strip().upper()
            payload = payload.strip()
            if not payload:
                continue

            frame_values: List[int] = []
            if "-" in payload:
                parts = payload.split("-", 1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    start = int(parts[0])
                    end = int(parts[1])
                    if start <= end:
                        frame_values = list(range(start, end + 1))
            elif payload.isdigit():
                frame_values = [int(payload)]

            if not frame_values:
                continue
            if tag == "H":
                hits.extend(frame_values)
            elif tag == "B":
                bounces.extend(frame_values)

    return hits, bounces


def compute_interval_velocities(
    trajectory_norm: List[Optional[Point]],
    fps: float,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    if fps <= 0:
        return [], [], [], []

    court_width = DOUBLE_LINE_WIDTH
    court_length = HALF_COURT_LINE_HEIGHT * 2.0
    dt = 1.0 / fps

    mid_frames: List[float] = []
    speeds: List[float] = []
    vx_list: List[float] = []
    vy_list: List[float] = []

    for idx in range(1, len(trajectory_norm)):
        prev_point = trajectory_norm[idx - 1]
        curr_point = trajectory_norm[idx]
        if prev_point is None or curr_point is None:
            continue

        px, py = prev_point
        cx, cy = curr_point
        if not (
            math.isfinite(px)
            and math.isfinite(py)
            and math.isfinite(cx)
            and math.isfinite(cy)
        ):
            continue

        dx = (cx - px) * court_width
        dy = (cy - py) * court_length
        vx = dx / dt
        vy = dy / dt
        speed = math.hypot(vx, vy)

        mid_frames.append(idx - 0.5)
        speeds.append(speed)
        vx_list.append(vx)
        vy_list.append(vy)

    return mid_frames, speeds, vx_list, vy_list


def _median(values: List[float]) -> float:
    sorted_vals = sorted(values)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def smooth_velocity_series(
    values: List[float],
    median_window: int = 5,
    mean_window: int = 3,
    spike_ratio: float = 2.0,
) -> List[float]:
    if not values:
        return []

    if median_window < 1 or mean_window < 1:
        return values[:]

    if median_window % 2 == 0:
        median_window += 1
    if mean_window % 2 == 0:
        mean_window += 1

    half_median = median_window // 2
    half_mean = mean_window // 2

    median_smoothed: List[float] = []
    for i in range(len(values)):
        start = max(0, i - half_median)
        end = min(len(values), i + half_median + 1)
        median_smoothed.append(_median(values[start:end]))

    mean_smoothed: List[float] = []
    for i in range(len(median_smoothed)):
        start = max(0, i - half_mean)
        end = min(len(median_smoothed), i + half_mean + 1)
        mean_smoothed.append(sum(median_smoothed[start:end]) / (end - start))

    # Preserve real spikes by reverting to raw values when they deviate strongly.
    output: List[float] = []
    for raw, base in zip(values, mean_smoothed):
        if base > 0 and (raw >= base * spike_ratio or raw <= base / spike_ratio):
            output.append(raw)
        else:
            output.append(base)

    return output


def plot_velocity_bars(
    mid_frames: List[float],
    speeds: List[float],
    vx_list: List[float],
    vy_list: List[float],
    output_path: str,
    keyframe_path: Optional[str] = None,
    title_suffix: str = "",
) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].bar(mid_frames, speeds, width=0.9, color="#1f77b4")
    axes[0].set_ylabel("speed (m/s)")
    axes[0].set_title(f"Interval Average Velocity{title_suffix}")

    axes[1].bar(mid_frames, vx_list, width=0.9, color="#ff7f0e")
    axes[1].set_ylabel("vx (m/s)")

    axes[2].bar(mid_frames, vy_list, width=0.9, color="#2ca02c")
    axes[2].set_ylabel("vy (m/s)")
    axes[2].set_xlabel("frame (midpoint)")

    if keyframe_path:
        hit_frames, bounce_frames = load_keyframe_marks(keyframe_path)
        if hit_frames or bounce_frames:
            for ax in axes:
                ymin, ymax = ax.get_ylim()
                if hit_frames:
                    ax.vlines(
                        hit_frames,
                        ymin,
                        ymax,
                        colors="#d62728",
                        linestyles="dashed",
                        linewidth=1.2,
                        label="H" if ax is axes[0] else None,
                    )
                if bounce_frames:
                    ax.vlines(
                        bounce_frames,
                        ymin,
                        ymax,
                        colors="#111111",
                        linestyles="dotted",
                        linewidth=1.2,
                        label="B" if ax is axes[0] else None,
                    )
            axes[0].legend(loc="upper right", frameon=False)

    if not mid_frames:
        axes[0].text(
            0.5,
            0.5,
            "No valid velocity data",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
