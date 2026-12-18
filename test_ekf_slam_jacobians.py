"""
Check the analytic EKF-SLAM Jacobians against central finite differences.

Run: python test_ekf_slam_jacobians.py
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from dataloader import load_camera_calibration
from ekf_slam import landmark_measurement, init_landmark, boxplus, EkfSlam, IMU_DIM, LM_DIM
from imu import propagate_imu

EPS = 1e-6
TOL = 1e-6

_, _, T_BC = load_camera_calibration('V2_02_medium/mav0/cam0/sensor.yaml')
R_BC, t_BC = T_BC[:3, :3], T_BC[:3, 3]
rng = np.random.default_rng(0)


def random_imu_state():
    return np.hstack([
        rng.normal(0, 1, 3), rng.normal(0, 0.5, 3),
        R.random(random_state=rng.integers(1 << 31)).as_quat(),
        rng.normal(0, 0.1, 3), rng.normal(0, 0.01, 3),
    ])


def numeric_jacobian(f, n):
    """Central differences of f(delta) at delta = 0, delta of size n."""
    cols = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = EPS
        cols.append((f(e) - f(-e)) / (2 * EPS))
    return np.column_stack(cols)


def check(name, analytic, numeric):
    err = np.abs(analytic - numeric).max()
    scale = max(np.abs(numeric).max(), 1.0)
    status = 'OK ' if err / scale < TOL else 'BAD'
    print(f"[{status}] {name:28s} max abs err {err:.2e} (scale {scale:.2e})")
    assert err / scale < TOL, name


def boxminus(x, x_hat, mode):
    """Error state dx such that boxplus(x_hat, dx, mode) = x."""
    R_x, R_hat = R.from_quat(x[6:10]), R.from_quat(x_hat[6:10])
    dtheta = (R_hat.inv() * R_x if mode == 'local' else R_x * R_hat.inv()).as_rotvec()
    return np.hstack([x[0:6] - x_hat[0:6], dtheta, x[10:16] - x_hat[10:16]])


def test_measurement_and_init(trial, mode):
    # Create a landmark from one pose, then observe it from a nearby second pose
    x0 = random_imu_state()
    z0 = rng.uniform(-0.5, 0.5, 2)
    rho = rng.uniform(0.2, 1.0)
    lm, G_x, G_z = init_landmark(x0, z0, rho, R_BC, t_BC, mode)

    x1 = boxplus(x0, np.hstack([rng.normal(0, 0.1, 3), np.zeros(3), rng.normal(0, 0.05, 3), np.zeros(6)]))
    z, H_x, H_l = landmark_measurement(x1, lm, R_BC, t_BC, mode)
    assert z is not None

    tag = f"{mode} #{trial}"
    check(f"{tag} H_x (measurement/IMU)", H_x,
          numeric_jacobian(lambda d: landmark_measurement(boxplus(x1, d, mode), lm, R_BC, t_BC)[0], IMU_DIM))
    check(f"{tag} H_l (measurement/lm)", H_l,
          numeric_jacobian(lambda d: landmark_measurement(x1, lm + d, R_BC, t_BC)[0], LM_DIM))
    check(f"{tag} G_x (init/IMU)", G_x,
          numeric_jacobian(lambda d: init_landmark(boxplus(x0, d, mode), z0, rho, R_BC, t_BC)[0], IMU_DIM))
    check(f"{tag} G_z (init/pixel)", G_z,
          numeric_jacobian(lambda d: init_landmark(x0, z0 + d, rho, R_BC, t_BC)[0], 2))

    # A fresh landmark seen from its own anchor pose must reproject to the original pixel
    z_back, _, _ = landmark_measurement(x0, lm, R_BC, t_BC)
    check(f"{tag} reprojection round trip", z_back, z0)


def test_propagation(trial, mode):
    # F is only first-order in dt, so compare at a small dt with a tolerance well above dt^2
    dt = 1e-3
    x0 = random_imu_state()
    u = np.hstack([rng.normal(0, 1, 3) + [0, 0, 9.81], rng.normal(0, 1, 3)])
    x1, F = propagate_imu(x0, u, dt, orientation_error=mode)
    F_num = numeric_jacobian(
        lambda d: boxminus(propagate_imu(boxplus(x0, d, mode), u, dt, orientation_error=mode)[0], x1, mode), IMU_DIM)
    err = np.abs(F - F_num).max()
    status = 'OK ' if err < 1e-4 else 'BAD'
    print(f"[{status}] {mode} #{trial} F (propagation)      max abs err {err:.2e} (dt^2 = {dt**2:.0e})")
    assert err < 1e-4, f"{mode} F"


def test_state_bookkeeping():
    ekf = EkfSlam(random_imu_state(), np.eye(IMU_DIM) * 1e-2, np.eye(IMU_DIM) * 1e-6, T_BC)
    for _ in range(3):
        ekf.add_landmark(rng.uniform(-0.3, 0.3, 2), np.eye(2) * 1e-6, 0.5, 0.25)
    assert ekf.P.shape == (IMU_DIM + 3 * LM_DIM,) * 2
    assert np.allclose(ekf.P, ekf.P.T)
    # Only PSD: a fresh anchor is a deterministic function of the pose, so P is singular
    assert np.linalg.eigvalsh(ekf.P).min() > -1e-12

    kept = ekf.landmarks[[0, 2]].copy()
    block = ekf.P[ekf.lm_slice(2), ekf.lm_slice(2)].copy()
    ekf.remove_landmarks([1])
    assert np.allclose(ekf.landmarks, kept)
    assert np.allclose(ekf.P[ekf.lm_slice(1), ekf.lm_slice(1)], block)

    ekf.propagate(np.array([0.1, 0.2, 9.8, 0.01, -0.02, 0.03]), 0.005)
    assert np.allclose(ekf.P, ekf.P.T)
    print("[OK ] state add/remove/propagate bookkeeping")


if __name__ == '__main__':
    for mode in ('local', 'global'):
        for trial in range(5):
            test_measurement_and_init(trial, mode)
            test_propagation(trial, mode)
    test_state_bookkeeping()
    print("All Jacobian checks passed.")
