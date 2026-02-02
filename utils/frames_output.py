import cv2
import math
from pathlib import Path

from utils.video_solve import save_video
from utils.court_overlay import draw_court_overlay


def frames_output(
    video_frames,
    centers,
    output_path,
    tail_len: int = 30,
    court_keypoints_norm=None,
    court_trajectory_norm=None,
    hit_events=None,
    bounce_events=None,
    speed_events=None,
):
    annotated_frames = []
    frames_dir = Path("./output/frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    hit_lookup = {}
    if hit_events:
        hit_lookup = {event.frame: event for event in hit_events}
    bounce_lookup = {}
    if bounce_events:
        bounce_lookup = {event.frame: event for event in bounce_events}
    speed_lookup = {}
    if speed_events:
        speed_lookup = {event.frame: event for event in speed_events}
    last_p1_speed = 0.0
    last_p2_speed = 0.0
    avg_p1 = 0.0
    avg_p2 = 0.0
    for frame_index, (frame, _) in enumerate(zip(video_frames, centers)):
        frame = frame.copy()
        start = max(0, frame_index - tail_len + 1)
        tail = centers[start : frame_index + 1]
        last_point = None
        for point in tail:
            if not point:
                last_point = None
                continue
            try:
                cx, cy = point
                cx = float(cx)
                cy = float(cy)
            except (TypeError, ValueError):
                last_point = None
                continue
            if not (math.isfinite(cx) and math.isfinite(cy)):
                last_point = None
                continue
            current = (int(cx), int(cy))
            if last_point is not None:
                try:
                    cv2.line(frame, last_point, current, (0, 255, 0), 2)
                except Exception:
                    print(
                        f"[frames_output] bad point at frame {frame_index}: {point} -> ({cx}, {cy})"
                    )
            last_point = current
        if last_point is not None:
            cv2.circle(frame, last_point, 4, (0, 255, 255), -1)

        if frame_index in hit_lookup:
            event = hit_lookup[frame_index]
            hit_point = (int(event.x), int(event.y))
            cv2.circle(frame, hit_point, 8, (0, 0, 255), 2)
            cv2.putText(
                frame,
                "HIT",
                (hit_point[0] + 6, hit_point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
        if frame_index in bounce_lookup:
            event = bounce_lookup[frame_index]
            bounce_point = (int(event.x), int(event.y))
            cv2.circle(frame, bounce_point, 8, (255, 0, 0), 2)
            cv2.putText(
                frame,
                "B",
                (bounce_point[0] + 6, bounce_point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )
        if frame_index in speed_lookup:
            event = speed_lookup[frame_index]
            if event.player == "player1":
                last_p1_speed = event.speed_mps
                last_p2_speed = 0.0
            else:
                last_p2_speed = event.speed_mps
                last_p1_speed = 0.0
            avg_p1 = event.avg_p1_mps
            avg_p2 = event.avg_p2_mps
        if court_keypoints_norm and court_trajectory_norm is not None:
            draw_court_overlay(
                frame,
                court_keypoints_norm,
                court_trajectory_norm[: frame_index + 1],
                tail_len=tail_len,
            )

        if speed_events is not None:
            h, w = frame.shape[:2]
            x = max(12, w - 360)
            y = h - 70
            p1_kmh = last_p1_speed * 3.6
            p2_kmh = last_p2_speed * 3.6
            avg_p1_kmh = avg_p1 * 3.6
            avg_p2_kmh = avg_p2 * 3.6
            cv2.putText(
                frame,
                f"player1: {p1_kmh:.1f} km/h  avg {avg_p1_kmh:.1f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"player2: {p2_kmh:.1f} km/h  avg {avg_p2_kmh:.1f}",
                (x, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        annotated_frames.append(frame)
        cv2.imwrite(str(frames_dir / f"{frame_index:06d}.jpg"), frame)

    save_video(annotated_frames, output_path)
