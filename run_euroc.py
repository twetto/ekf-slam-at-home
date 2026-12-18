"""
Run monocular EKF-SLAM VIO on a EuRoC sequence and evaluate it against ground truth.

Usage: python run_euroc.py
"""
import cv2
import numpy as np
import pandas as pd
from dataloader import load_imu_data, load_ground_truth, load_camera_calibration
from ekf_slam import EkfSlam, build_process_noise, initial_state
from frontend import track_klt, detect_new_features, undistort_normalized
from evaluation import evaluate
from visualization import draw_frame, plot_3d_trajectory

SEQUENCE = 'V1_01_easy'
SHOW = True  # Live view; press q to stop early
# 'global': world-frame orientation error, split by gravity into tilt (x, y) and yaw (z).
# 'local': body-frame orientation error, the classic error-state EKF (Sola).
ORIENTATION_ERROR = 'global'

# Landmark management and measurement model
MAX_LANDMARKS = 40
PIXEL_SIGMA = 1.0          # [px] measurement noise
RHO_INIT = 0.5             # Initial inverse depth [1/m] (2 m)
SIGMA_RHO = 0.25           # 2-sigma range covers 1 m to infinity
CHI2_GATE = 5.991          # 95% gate for a 2-DoF residual


def run(sequence=SEQUENCE, show=SHOW, orientation_error=ORIENTATION_ERROR, on_frame=None):
    """
    Run monocular EKF-SLAM VIO over a EuRoC sequence, using only IMU and cam0.

    on_frame, if given, is called after every camera frame with
    (t, img, pts, ekf, rejected_pts, new_pts, num_tracked, num_accepted), for recording;
    pts are the tracked landmarks, row-aligned with ekf.landmarks.

    Returns:
        times: State timestamps in seconds.
        states: Nominal IMU states (N, 16).
        frame_stats: Per camera frame [num tracked, num accepted, num landmarks after update] (F, 3).
    """
    root = f'{sequence}/mav0'
    imu_data = load_imu_data(f'{root}/imu0/data.csv')
    K, dist, T_BC = load_camera_calibration(f'{root}/cam0/sensor.yaml')
    sigma_normalized = PIXEL_SIGMA / K[0, 0]
    # Integer ns for exact matching: every EuRoC camera timestamp is also an IMU timestamp
    imu_ns = pd.read_csv(f'{root}/imu0/data.csv').iloc[:, 0].values
    cam_ns = set(pd.read_csv(f'{root}/cam0/data.csv').iloc[:, 0].values)

    timestamps = imu_data['timestamp'].values
    imu_values = imu_data[['a_x', 'a_y', 'a_z', 'w_x', 'w_y', 'w_z']].values

    x_imu, P_imu = initial_state(imu_values[0, :3])
    imu_rate = 200
    ekf = EkfSlam(x_imu, P_imu, build_process_noise(1 / imu_rate), T_BC, orientation_error)

    # Pixel position of each landmark in the previous frame, row-aligned with ekf.landmarks
    prev_img = None
    pts = np.zeros((0, 2), dtype=np.float32)

    times, states, frame_stats = [], [], []
    for k in range(len(timestamps) - 1):
        # Updates happen at the state's current time, before propagating past it
        if imu_ns[k] in cam_ns:
            img = cv2.imread(f'{root}/cam0/data/{imu_ns[k]}.png', cv2.IMREAD_GRAYSCALE)
            num_tracked = num_accepted = 0
            rejected_pts = np.zeros((0, 2))
            if prev_img is not None and ekf.num_landmarks > 0:
                pts, good = track_klt(prev_img, img, pts)
                tracked = np.flatnonzero(good)
                z_obs = undistort_normalized(pts[tracked], K, dist)
                accepted = ekf.update_landmarks(tracked, z_obs, sigma_normalized, CHI2_GATE)
                # Lost, behind the camera, or gated out: drop the landmark
                rejected_pts = pts[tracked[~accepted]]
                good[tracked[~accepted]] = False
                ekf.remove_landmarks(np.flatnonzero(~good))
                pts = pts[good]
                num_tracked, num_accepted = len(tracked), int(accepted.sum())

            # Top up with new landmarks, initialized at the just-updated pose
            new_pts = detect_new_features(img, pts, MAX_LANDMARKS - ekf.num_landmarks)
            for z in undistort_normalized(new_pts, K, dist):
                ekf.add_landmark(z, np.eye(2) * sigma_normalized**2, RHO_INIT, SIGMA_RHO)
            pts = np.vstack([pts, new_pts]).astype(np.float32)
            prev_img = img
            frame_stats.append([num_tracked, num_accepted, ekf.num_landmarks])

            n_old = len(pts) - len(new_pts)
            if on_frame is not None:
                on_frame(timestamps[k], img, pts[:n_old], ekf, rejected_pts, new_pts,
                         num_tracked, num_accepted)
            if show:
                text = (f"t={timestamps[k] - timestamps[0]:5.1f}s  landmarks {ekf.num_landmarks}  "
                        f"accepted {num_accepted}/{num_tracked}  |v|={np.linalg.norm(ekf.x[3:6]):.2f} m/s")
                trajectory = np.array([ekf.x[:3]] if not states else states[::10] + [ekf.x])
                cv2.imshow('EKF-SLAM', draw_frame(img, pts[:n_old], ekf.landmarks[:n_old, 5], rejected_pts,
                                                  new_pts, trajectory, text))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        ekf.propagate(imu_values[k], timestamps[k + 1] - timestamps[k])
        times.append(timestamps[k + 1])
        states.append(ekf.x.copy())

    if show:
        cv2.destroyAllWindows()
    return np.array(times), np.array(states), np.array(frame_stats)


def main():
    times, states, frame_stats = run()
    gt_data = load_ground_truth(f'{SEQUENCE}/mav0/state_groundtruth_estimate0/data.csv')
    pos_err, rot_err, tilt_err, yaw_err, aligned_positions = evaluate(times, states, gt_data)
    tracked, accepted, _ = frame_stats.sum(axis=0)
    print(f"Frames: {len(frame_stats)}, mean landmarks {frame_stats[:, 2].mean():.1f}, "
          f"gate acceptance {accepted / max(tracked, 1):.1%}")
    print(f"ATE position RMSE: {np.sqrt(np.mean(pos_err**2)):.3f} m (final {pos_err[-1]:.3f} m)")
    print(f"Rotation RMSE:     {np.sqrt(np.mean(rot_err**2)):.2f} deg (final {rot_err[-1]:.2f} deg)")
    print(f"  tilt RMSE:       {np.sqrt(np.mean(tilt_err**2)):.2f} deg, yaw RMSE {np.sqrt(np.mean(yaw_err**2)):.2f} deg")

    plot_3d_trajectory(gt_data, aligned_positions)


if __name__ == '__main__':
    main()
