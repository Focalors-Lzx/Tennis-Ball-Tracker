from balltraker import BallTraker
from utils.court_overlay import (
    estimate_homography,
    load_keypoints_json,
    map_points_to_court,
    normalized_court_keypoints,
)
from utils.frames_output import frames_output
from utils.trajectory_events import (
    compute_hit_speeds,
    detect_hits_by_vertical_flip,
    detect_bounces_by_velocity,
    save_hit_events,
)
from utils.video_solve import read_video
from utils.velocity_plot import (
    compute_interval_velocities,
    plot_velocity_bars,
    smooth_velocity_series,
)


def main():
    input_path = "./input/input_video.mp4"
    output_path = "./output/output_video.mp4"
    ball_model_path = "models/yolo5_last.pt"
    keypoints_path = "./input/keypoints.json"
    fps = 24.0

    video_frames = read_video(input_path)

    ball_tracker = BallTraker(ball_model_path)
    track = ball_tracker.track_frames(video_frames)

    keypoints = load_keypoints_json(keypoints_path)
    court_keypoints_norm = normalized_court_keypoints()
    homography = estimate_homography(keypoints.points, court_keypoints_norm)
    trajectory_norm = map_points_to_court(track.centers_filled, homography)

    mid_frames, speeds, vx_list, vy_list = compute_interval_velocities(trajectory_norm, fps)
    plot_velocity_bars(
        mid_frames,
        speeds,
        vx_list,
        vy_list,
        "./output/velocity_bars.png",
        keyframe_path="./input/keyFrame",
    )
    smooth_speeds = smooth_velocity_series(speeds, median_window=7, mean_window=5, spike_ratio=3.0)
    smooth_vx = smooth_velocity_series(vx_list, median_window=7, mean_window=5, spike_ratio=3.0)
    smooth_vy = smooth_velocity_series(vy_list, median_window=7, mean_window=5, spike_ratio=3.0)
    plot_velocity_bars(
        mid_frames,
        smooth_speeds,
        smooth_vx,
        smooth_vy,
        "./output/velocity_bars_smooth.png",
        keyframe_path="./input/keyFrame",
        title_suffix=" (Smoothed)",
    )

    hits = detect_hits_by_vertical_flip(track.centers_filled, cooldown_frames=4)
    save_hit_events("./output/hit_events.json", hits)
    bounces = detect_bounces_by_velocity(hits, trajectory_norm, track.centers_filled, fps)
    speed_events = compute_hit_speeds(hits, trajectory_norm, fps)

    frames_output(
        video_frames,
        track.centers_filled,
        output_path,
        tail_len=30,
        court_keypoints_norm=court_keypoints_norm,
        court_trajectory_norm=trajectory_norm,
        hit_events=hits,
        bounce_events=bounces,
        speed_events=speed_events,
    )


if __name__ == '__main__':
    main()
