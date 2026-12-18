"""
Check the EKF-SLAM measurement conventions against ground-truth poses, without the filter.

For each KLT track, camera poses come from GT (body pose composed with T_BC). The landmark is
initialized with init_landmark at its first observation, then (theta, phi, rho) are fitted to all
observations with landmark_measurement. If frames, extrinsics and timing are right, residuals
should be ~1 px and zero-mean. Deliberately wrong variants are included as a contrast.

Run: python test_gt_reprojection.py
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from dataloader import load_ground_truth, load_camera_calibration
from ekf_slam import init_landmark, landmark_measurement
from frontend import track_klt, detect_new_features, undistort_normalized
from run_euroc import SEQUENCE

NUM_FRAMES = 400   # 20 s of camera data
MIN_TRACK_LENGTH = 10
MAX_FEATURES = 80

root = f'{SEQUENCE}/mav0'
K, dist, T_BC = load_camera_calibration(f'{root}/cam0/sensor.yaml')
gt = load_ground_truth(f'{root}/state_groundtruth_estimate0/data.csv')
gt_t = gt['timestamp'].values
gt_p = gt[['p_x', 'p_y', 'p_z']].values
gt_slerp = Slerp(gt_t, R.from_quat(gt[['q_x', 'q_y', 'q_z', 'q_w']].values))
cam_ns = np.loadtxt(f'{root}/cam0/data.csv', delimiter=',', skiprows=1, usecols=0, dtype=np.int64)


def gt_state(t):
    """GT body pose as a 16-vector IMU state (velocity and biases unused by the camera model)."""
    p = np.array([np.interp(t, gt_t, gt_p[:, i]) for i in range(3)])
    return np.hstack([p, np.zeros(3), gt_slerp(t).as_quat(), np.zeros(6)])


def collect_tracks():
    """
    KLT tracks over the first NUM_FRAMES frames inside the GT time span.

    Returns:
        List of tracks, each a list of (frame time [s], normalized observation (2,)).
    """
    frames = [ns for ns in cam_ns if gt_t[0] + 0.05 < ns * 1e-9 < gt_t[-1] - 0.05][:NUM_FRAMES]
    finished, active = [], []  # active: list of [track list, current pixel]
    prev_img = None
    for ns in frames:
        img = cv2.imread(f'{root}/cam0/data/{ns}.png', cv2.IMREAD_GRAYSCALE)
        t = ns * 1e-9
        if prev_img is not None and active:
            pts, good = track_klt(prev_img, img, np.array([a[1] for a in active]))
            z = undistort_normalized(pts, K, dist)
            still = []
            for a, ok, p, zi in zip(active, good, pts, z):
                if ok:
                    a[0].append((t, zi))
                    a[1] = p
                    still.append(a)
                else:
                    finished.append(a[0])
            active = still
        existing = np.array([a[1] for a in active]).reshape(-1, 2)
        new_pts = detect_new_features(img, existing, MAX_FEATURES - len(active))
        for p, zi in zip(new_pts, undistort_normalized(new_pts, K, dist)):
            active.append([[(t, zi)], p])
        prev_img = img
    finished += [a[0] for a in active]
    return [tr for tr in finished if len(tr) >= MIN_TRACK_LENGTH]


def fit_track(track, T_BC_used, time_offset):
    """
    Fit (theta, phi, rho) of one track with the anchor fixed at the first GT camera pose.

    Returns:
        Per-observation residuals in pixels (M, 2), or None if the fit is degenerate.
    """
    R_BC, t_BC = T_BC_used[:3, :3], T_BC_used[:3, 3]
    poses = [gt_state(t + time_offset) for t, _ in track]
    obs = np.array([z for _, z in track])
    lm0, _, _ = init_landmark(poses[0], obs[0], 0.3, R_BC, t_BC)

    def residuals(params):
        lm = np.hstack([lm0[:3], params])
        out = []
        for x, z in zip(poses, obs):
            z_pred, _, _ = landmark_measurement(x, lm, R_BC, t_BC)
            out.append(z - z_pred if z_pred is not None else np.full(2, 1.0))
        return np.concatenate(out) * K[0, 0]

    sol = least_squares(residuals, lm0[3:], bounds=([-np.inf, -np.inf, 1e-3], [np.inf, np.inf, 10.0]))
    return sol.fun.reshape(-1, 2)


def summarize(name, tracks, T_BC_used, time_offset=0.0):
    res = [fit_track(tr, T_BC_used, time_offset) for tr in tracks]
    rms = np.array([np.sqrt(np.mean(np.sum(r**2, 1))) for r in res])
    allres = np.vstack(res)
    print(f"{name:34s} median track RMS {np.median(rms):6.2f} px | tracks < 2 px {np.mean(rms < 2):5.1%} "
          f"| mean residual ({allres[:, 0].mean():+.2f}, {allres[:, 1].mean():+.2f}) px")
    return np.median(rms)


if __name__ == '__main__':
    tracks = collect_tracks()
    print(f"{len(tracks)} tracks, mean length {np.mean([len(t) for t in tracks]):.1f} frames\n")

    summarize("T_BC as used by the filter", tracks, T_BC)
    summarize("T_BC inverted (wrong on purpose)", tracks, np.linalg.inv(T_BC))
    T_no_lever = T_BC.copy()
    T_no_lever[:3, 3] = 0.0
    summarize("T_BC without lever arm", tracks, T_no_lever)

    print("\nGT time offset sweep (camera time + offset):")
    for dt_ms in (-20, -10, -5, -2, 0, 2, 5, 10, 20):
        summarize(f"  offset {dt_ms:+3d} ms", tracks, T_BC, dt_ms * 1e-3)
