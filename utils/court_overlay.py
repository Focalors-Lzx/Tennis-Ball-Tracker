import json
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from constant import (
    DOUBLE_LINE_WIDTH,
    HALF_COURT_LINE_HEIGHT,
    SERVICE_LINE_WIDTH,
    SINGLE_LINE_WIDTH,
)

Point = Tuple[float, float]


@dataclass(frozen=True)
class CourtKeypoints:
    image_width: int
    image_height: int
    points: List[Point]


def load_keypoints_json(path: str) -> CourtKeypoints:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw = data.get("keypoints", [])
    if len(raw) % 2 != 0:
        raise ValueError("keypoints length must be even")

    points = [(float(raw[i]), float(raw[i + 1])) for i in range(0, len(raw), 2)]
    return CourtKeypoints(
        image_width=int(data.get("image_width", 0)),
        image_height=int(data.get("image_height", 0)),
        points=points,
    )


def normalized_court_keypoints() -> List[Point]:
    # Normalized to a 1x1 court (doubles width x baseline-to-baseline length).
    court_width = DOUBLE_LINE_WIDTH
    singles_width = SINGLE_LINE_WIDTH
    court_length = HALF_COURT_LINE_HEIGHT * 2.0
    service_line_from_net = SERVICE_LINE_WIDTH

    singles_offset = (court_width - singles_width) / 2.0
    x_s = singles_offset / court_width

    half_length = court_length / 2.0
    service_from_baseline = half_length - service_line_from_net
    y_service_top = service_from_baseline / court_length
    y_service_bottom = 1.0 - y_service_top

    return [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (x_s, 0.0),
        (x_s, 1.0),
        (1.0 - x_s, 0.0),
        (1.0 - x_s, 1.0),
        (x_s, y_service_top),
        (1.0 - x_s, y_service_top),
        (x_s, y_service_bottom),
        (1.0 - x_s, y_service_bottom),
        (0.5, y_service_top),
        (0.5, y_service_bottom),
    ]


def estimate_homography(src_px: Iterable[Point], dst_norm: Iterable[Point]) -> np.ndarray:
    src = np.array(list(src_px), dtype=np.float32)
    dst = np.array(list(dst_norm), dtype=np.float32)
    if src.shape != dst.shape or src.shape[0] < 4:
        raise ValueError("need at least 4 point pairs with matching shape")

    homography, _ = cv2.findHomography(src, dst, method=0)
    if homography is None:
        raise ValueError("failed to estimate homography")
    return homography


def map_points_to_court(
    centers: List[Optional[Point]], homography: np.ndarray
) -> List[Optional[Point]]:
    mapped: List[Optional[Point]] = []
    for point in centers:
        if point is None:
            mapped.append(None)
            continue
        x, y = point
        if not np.isfinite(x) or not np.isfinite(y):
            mapped.append(None)
            continue
        src = np.array([[[float(x), float(y)]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, homography)[0][0]
        mapped.append((float(dst[0]), float(dst[1])))
    return mapped


def draw_court_overlay(
    frame,
    keypoints_norm: List[Point],
    trajectory_norm: List[Optional[Point]],
    tail_len: int = 30,
    size_ratio: float = 0.40,
    margin: int = 12,
):
    height, width = frame.shape[:2]
    court_width = DOUBLE_LINE_WIDTH
    court_length = HALF_COURT_LINE_HEIGHT * 2.0
    max_panel_w = max(120, int(width * size_ratio))
    max_panel_h = max(120, int(height * size_ratio))
    scale = min(max_panel_w / court_width, max_panel_h / court_length)
    panel_w = int(round(court_width * scale))
    panel_h = int(round(court_length * scale))

    x0 = max(margin, width - panel_w - margin)
    y0 = margin

    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:] = (200, 210, 255)

    pad = 8
    inner_w = panel_w - 2 * pad
    inner_h = panel_h - 2 * pad

    def to_panel_coords(point: Point) -> Tuple[int, int]:
        px, py = point
        cx = int(round(pad + px * inner_w))
        cy = int(round(pad + py * inner_h))
        return cx, cy

    tl = (pad, pad)
    br = (pad + inner_w, pad + inner_h)
    line_color = (245, 250, 255)
    cv2.rectangle(panel, tl, br, line_color, 2)

    singles_x = [keypoints_norm[4][0], keypoints_norm[6][0]]
    for x in singles_x:
        cv2.line(panel, to_panel_coords((x, 0.0)), to_panel_coords((x, 1.0)), line_color, 1)

    y_service = [keypoints_norm[8][1], keypoints_norm[10][1]]
    for y in y_service:
        cv2.line(panel, to_panel_coords((0.0, y)), to_panel_coords((1.0, y)), line_color, 1)

    cv2.line(panel, to_panel_coords((0.5, y_service[0])), to_panel_coords((0.5, y_service[1])), line_color, 1)

    for point in keypoints_norm:
        cx, cy = to_panel_coords(point)
        cv2.circle(panel, (cx, cy), 3, (60, 120, 220), -1)

    if trajectory_norm:
        start = max(0, len(trajectory_norm) - tail_len)
        tail = trajectory_norm[start:]
        last_point = None
        for point in tail:
            if point is None:
                last_point = None
                continue
            cx, cy = to_panel_coords(point)
            current = (cx, cy)
            if last_point is not None:
                cv2.line(panel, last_point, current, (0, 190, 140), 2)
            last_point = current
        if last_point is not None:
            cv2.circle(panel, last_point, 4, (0, 200, 255), -1)

    frame[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
    return frame
