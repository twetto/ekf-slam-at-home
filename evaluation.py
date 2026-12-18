"""
Trajectory evaluation against EuRoC ground truth (rigidly aligned ATE).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


def align_se3(est, ref):
    """
    Rigid (rotation + translation, no scale) Umeyama alignment: argmin sum ||R est_i + t - ref_i||^2.

    VIO has metric scale from the IMU, so scale must not be fitted away.
    """
    mu_e, mu_r = est.mean(axis=0), ref.mean(axis=0)
    U, _, Vt = np.linalg.svd((ref - mu_r).T @ (est - mu_e))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])  # Avoid reflections
    R_align = U @ S @ Vt
    return R_align, mu_r - R_align @ mu_e


def evaluate(times, states, gt_data):
    """
    Errors against GT after rigidly aligning the estimate (ATE), over the GT time span.

    Returns:
        pos_err: Position error norms [m].
        rot_err: Rotation error angles [deg].
        tilt_err: Angle between estimated and true gravity directions in the body frame [deg].
        yaw_err: Rotation error about gravity (twist about world z) [deg].
        aligned_positions: Estimated positions in the GT frame (M, 3).
    """
    gt_t = gt_data['timestamp'].values
    mask = (times >= gt_t[0]) & (times <= gt_t[-1])
    t = times[mask]
    gt_p = np.column_stack([np.interp(t, gt_t, gt_data[c].values) for c in ('p_x', 'p_y', 'p_z')])
    gt_rot = Slerp(gt_t, R.from_quat(gt_data[['q_x', 'q_y', 'q_z', 'q_w']].values))(t)

    R_align, t_align = align_se3(states[mask, 0:3], gt_p)
    aligned_positions = states[mask, 0:3] @ R_align.T + t_align
    aligned_rot = R.from_matrix(R_align) * R.from_quat(states[mask, 6:10])

    pos_err = np.linalg.norm(aligned_positions - gt_p, axis=1)
    rot_err = np.degrees((gt_rot.inv() * aligned_rot).magnitude())

    # Split into tilt (observable, from gravity) and yaw (unobservable, about gravity)
    g_est = aligned_rot.inv().apply([0.0, 0.0, 1.0])
    g_gt = gt_rot.inv().apply([0.0, 0.0, 1.0])
    tilt_err = np.degrees(np.arccos(np.clip(np.sum(g_est * g_gt, axis=1), -1.0, 1.0)))
    q_err = (aligned_rot * gt_rot.inv()).as_quat()  # World-frame error [x, y, z, w]
    twist = 2.0 * np.arctan2(q_err[:, 2], q_err[:, 3])  # Swing-twist decomposition about z
    yaw_err = np.degrees(np.abs(np.angle(np.exp(1j * twist))))
    return pos_err, rot_err, tilt_err, yaw_err, aligned_positions
