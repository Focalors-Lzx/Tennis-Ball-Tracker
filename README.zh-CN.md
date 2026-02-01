# Ball Tracker（中文说明）

本项目用于网球视频中的网球跟踪、轨迹补全、球场平面映射、击球事件检测，并在输出视频上叠加可视化信息（球轨迹、击球标记、小球场、速度统计）。

## 项目结构

- `main.py`
  - 入口脚本。读取输入视频与球场关键点，执行跟踪、平面映射、击球检测与速度计算，生成最终输出视频。
- `balltraker.py`
  - 球检测与跟踪逻辑。
  - 使用 YOLO 逐帧检测网球，插值补全缺失框，并输出 `centers_filled` 供下游使用。
- `utils/video_solve.py`
  - 视频读写工具：`read_video` 和 `save_video`。
- `utils/frames_output.py`
  - 可视化输出：绘制轨迹尾迹、击球标记、小球场叠加、速度统计等。
- `utils/court_overlay.py`
  - 球场平面映射与小球场绘制：
    - 读取 `input/keypoints.json`
    - 计算单应性矩阵
    - 将像素坐标映射到归一化球场坐标
    - 绘制右上角的小球场
- `utils/trajectory_events.py`
  - 击球检测与速度计算：
    - 基于上下方向速度变号检测击球
    - 计算两次击球之间的球速
- `constant/__init__.py`
  - 球场几何常量（单位：米）与球员身高等常量。
- `input/`
  - `input_video.mp4`：输入视频
  - `keypoints.json`：球场 14 个关键点的像素坐标
- `output/`
  - `output_video.mp4`：输出视频（已叠加可视化）
  - `hit_events.json`：击球事件记录
- `models/`
  - `yolo5_last.pt`：球检测模型权重

## 运行流程（Pipeline）

1. **读取视频**：`read_video` 读取 `input/input_video.mp4`。
2. **检测与轨迹补全**：`BallTraker.track_frames` 逐帧检测球框并插值补全，得到 `centers_filled`。
3. **球场平面映射**：
   - `load_keypoints_json` 读取 14 个像素关键点；
   - `normalized_court_keypoints` 生成 1×1 归一化球场模型（基于常量比例）；
   - `estimate_homography` 计算单应性；
   - `map_points_to_court` 将 `centers_filled` 映射到归一化球场坐标。
4. **击球检测**：`detect_hits_by_vertical_flip` 在上下方向速度变号处判定击球（带前后持续运动约束）。
5. **球速计算**：`compute_hit_speeds` 计算相邻两次击球间的球速（米/秒 → km/h）。
6. **输出视频**：`frames_output` 绘制尾迹、击球点、小球场、速度统计，生成 `output/output_video.mp4`。

## 对外接口（主要函数/类）

### `BallTraker`（balltraker.py）

- `BallTraker(model_path)`：加载 YOLO 模型。
- `track_frames(frames, fill_gaps=True, max_interp_gap=None) -> TrackResult`
  - `centers_filled`：插值后的球中心坐标
  - `centers_raw`：原始检测中心坐标
  - `boxes`：插值后的检测框

### 球场映射与叠加（utils/court_overlay.py）

- `load_keypoints_json(path) -> CourtKeypoints`
- `normalized_court_keypoints() -> List[Point]`
- `estimate_homography(src_px, dst_norm) -> np.ndarray`
- `map_points_to_court(centers, homography) -> List[Optional[Point]]`
- `draw_court_overlay(frame, keypoints_norm, trajectory_norm, tail_len=30, size_ratio=0.40, margin=12)`

### 击球与速度（utils/trajectory_events.py）

- `detect_hits_by_vertical_flip(centers, cooldown_frames=4, min_run_frames=3, min_run_distance=12.0, min_post_frames=3, min_post_distance=12.0) -> List[HitEvent]`
- `compute_hit_speeds(hits, trajectory_norm, fps) -> List[SpeedEvent]`
- `save_hit_events(path, hits)`

### 视频输出（utils/frames_output.py）

- `frames_output(video_frames, centers, output_path, tail_len=30, court_keypoints_norm=None, court_trajectory_norm=None, hit_events=None, speed_events=None)`

## 输入

- `input/input_video.mp4`：原始视频。
- `input/keypoints.json`：球场 14 个关键点像素坐标。
  - 顺序必须与 `normalized_court_keypoints` 中假设的顺序一致。

## 输出

- `output/output_video.mp4`：叠加轨迹、击球点、小球场和速度统计的视频。
- `output/hit_events.json`：击球事件列表（帧号与像素坐标）。

## 运行方式

```bash
python main.py
```

## 备注

- 击球检测基于“上下方向速度变号 + 前后持续运动条件”。
- 球速计算使用球场真实尺寸常量（`constant/__init__.py`），并按 `main.py` 中设置的 fps 计算。
- 小球场显示异常通常是关键点顺序不匹配导致，可根据实际关键点顺序调整映射。
