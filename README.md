# Ball Tracker

Track a tennis ball in video, interpolate its trajectory, project it onto a normalized court plane, detect hit events, and render an annotated output video with overlays.

## Project Structure

- `main.py`
  - Entry point. Reads input video and keypoints, runs the tracker, computes court projection, detects hits, computes hit-to-hit speeds, and writes the annotated output video.
- `balltraker.py`
  - Ball detection and tracking logic.
  - Runs YOLO to detect the ball per frame, interpolates missing boxes, and exposes `centers_filled` for downstream use.
- `utils/video_solve.py`
  - Video I/O helpers: `read_video` and `save_video`.
- `utils/frames_output.py`
  - Frame annotation pipeline: draws the ball tail, hit markers, court overlay, and speed stats; then writes the output video.
- `utils/court_overlay.py`
  - Court model and overlay tools:
    - loads `input/keypoints.json` (pixel keypoints)
    - computes homography
    - maps ball centers to normalized court coordinates
    - draws the mini court overlay (top-right)
- `utils/trajectory_events.py`
  - Hit detection and speed computation:
    - detects hit events by vertical direction flips
    - computes hit-to-hit ball speed using court dimensions
- `constant/__init__.py`
  - Court geometry constants (meters) and player height values.
- `input/`
  - `input_video.mp4`: input video
  - `keypoints.json`: 14 keypoints for court homography (pixel coordinates)
- `output/`
  - `output_video.mp4`: annotated result
  - `hit_events.json`: hit event list
- `models/`
  - `yolo5_last.pt`: ball detector weights

## How It Works (Pipeline)

1. **Read video**: `read_video` loads frames from `input/input_video.mp4`.
2. **Detect & track**: `BallTraker.track_frames` detects ball boxes per frame and interpolates missing boxes to get `centers_filled`.
3. **Court projection**:
   - `load_keypoints_json` loads 14 court keypoints (pixel coordinates).
   - `normalized_court_keypoints` creates a 1×1 court model using real court ratios from `constant`.
   - `estimate_homography` maps pixels → normalized court plane.
   - `map_points_to_court` maps `centers_filled` to normalized court coordinates.
4. **Hit detection**: `detect_hits_by_vertical_flip` finds frames where vertical motion flips after a sustained run.
5. **Speed computation**: `compute_hit_speeds` measures distance between consecutive hits in meters and converts to km/h.
6. **Render output**: `frames_output` draws:
   - tail of the ball trajectory (video space)
   - hit markers
   - mini court overlay with keypoints + court-plane trajectory (top-right)
   - player speeds and averages (bottom-right)

## Public Interfaces

### `BallTraker` (balltraker.py)

- `BallTraker(model_path)`
  - Loads the YOLO model.
- `track_frames(frames, fill_gaps=True, max_interp_gap=None) -> TrackResult`
  - `TrackResult.centers_filled`: list of `(x, y)` ball centers per frame.
  - `TrackResult.centers_raw`: raw centers without interpolation.
  - `TrackResult.boxes`: interpolated boxes.

### Court overlay utilities (utils/court_overlay.py)

- `load_keypoints_json(path) -> CourtKeypoints`
- `normalized_court_keypoints() -> List[Point]`
- `estimate_homography(src_px, dst_norm) -> np.ndarray`
- `map_points_to_court(centers, homography) -> List[Optional[Point]]`
- `draw_court_overlay(frame, keypoints_norm, trajectory_norm, tail_len=30, size_ratio=0.40, margin=12)`

### Hit & speed utilities (utils/trajectory_events.py)

- `detect_hits_by_vertical_flip(centers, cooldown_frames=4, min_run_frames=3, min_run_distance=12.0, min_post_frames=3, min_post_distance=12.0) -> List[HitEvent]`
- `compute_hit_speeds(hits, trajectory_norm, fps) -> List[SpeedEvent]`
- `save_hit_events(path, hits)`

### Frame rendering (utils/frames_output.py)

- `frames_output(video_frames, centers, output_path, tail_len=30, court_keypoints_norm=None, court_trajectory_norm=None, hit_events=None, speed_events=None)`

## Inputs

- `input/input_video.mp4`: source video.
- `input/keypoints.json`: pixel coordinates for 14 court keypoints.
  - Must match the assumed keypoint order in `normalized_court_keypoints`.

## Outputs

- `output/output_video.mp4`: annotated video.
- `output/hit_events.json`: list of hit events with frame index and pixel position.

## Run

```bash
python main.py
```

## Notes

- Hit detection is based on vertical motion flips after sustained movement and is configurable via thresholds in `detect_hits_by_vertical_flip`.
- Speed is computed in **km/h** using court size constants from `constant/__init__.py` and the frame rate set in `main.py`.
- If the mini court looks warped, the keypoint order in `input/keypoints.json` likely differs from the assumed order.
