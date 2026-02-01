from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import pandas as pd
from ultralytics import YOLO

Point = Tuple[float, float]
Box = List[float]


def box_center(xyxy: Box) -> Point:
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def interpolate_boxes(boxes: List[Optional[Box]], max_gap: Optional[int] = None) -> List[Optional[Box]]:
    rows: List[List[Optional[float]]] = []
    for box in boxes:
        if box is None:
            rows.append([None, None, None, None])
        else:
            rows.append([float(v) for v in box])

    df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"])
    df = df.interpolate(limit=max_gap)
    df = df.bfill()

    filled = df.to_numpy().tolist()
    return [list(row) for row in filled]


@dataclass
class TrackResult:
    centers_raw: List[Optional[Point]]
    centers_filled: List[Optional[Point]]
    boxes: List[Optional[Box]]


class BallTraker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_frame(self, frame):
        results = self.model.predict(frame, verbose=False, conf=0.03)[0]
        best = None
        best_conf = -1.0
        for box in results.boxes:
            conf = float(box.conf.item())
            if conf > best_conf:
                best_conf = conf
                best = box.xyxy.tolist()[0]

        return best

    def detect_frames(self, frames):
        boxes: List[Optional[Box]] = []
        for frame in frames:
            boxes.append(self.detect_frame(frame))
        return boxes

    def track_frames(
        self,
        frames,
        fill_gaps: bool = True,
        max_interp_gap: Optional[int] = None,
    ) -> TrackResult:
        boxes: List[Optional[Box]] = []
        centers_raw: List[Optional[Point]] = []

        for frame in frames:
            xyxy = self.detect_frame(frame)
            boxes.append(xyxy)
            meas: Optional[Point] = box_center(xyxy) if xyxy is not None else None
            centers_raw.append(meas)

        if fill_gaps:
            boxes_filled = interpolate_boxes(boxes, max_gap=max_interp_gap)
        else:
            boxes_filled = boxes[:]

        centers_filled = [
            box_center(xyxy) if xyxy is not None else None for xyxy in boxes_filled
        ]

        return TrackResult(
            centers_raw=centers_raw,
            centers_filled=centers_filled,
            boxes=boxes_filled,
        )
