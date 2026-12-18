"""
Monocular EKF-SLAM: an error-state EKF over the IMU state plus inverse-depth landmarks.

This module is the filter only; see frontend.py for the image side and run_euroc.py for the loop.

The orientation error dtheta can be defined on either side of the nominal rotation:
    'local':  R = R_hat Exp(dtheta), dtheta in the body frame.
    'global': R = Exp(dtheta) R_hat, dtheta in the world frame. Gravity is the world z axis, so
              dtheta_z is pure yaw (unobservable) and dtheta_x, dtheta_y are pure tilt (observable).
Both describe the same uncertainty to first order (dtheta_global = R_hat dtheta_local); they differ
in how the linearization error accumulates and in how readable the covariance is.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from imu import initialize_orientation, propagate_imu, skew_symmetric

# Error-state layout of the IMU block: [dp, dv, dtheta, db_a, db_g]
IMU_DIM = 15
# Inverse-depth landmark: [anchor x, y, z (world), azimuth theta, elevation phi, inverse depth rho]
LM_DIM = 6


def bearing(theta, phi):
    """
    Unit ray from azimuth/elevation, plus its derivatives.

    Returns:
        m: Unit direction (3,).
        dm_dtheta, dm_dphi: Partial derivatives (3,).
    """
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    m = np.array([cp * st, -sp, cp * ct])
    dm_dtheta = np.array([cp * ct, 0.0, -cp * st])
    dm_dphi = np.array([-sp * st, -cp, -sp * ct])
    return m, dm_dtheta, dm_dphi


def landmark_measurement(x_imu, lm, R_BC, t_BC, orientation_error='local'):
    """
    Predict the normalized (undistorted) image coordinates of an inverse-depth landmark.

    The point is p_W = a + m / rho. Projection is scale invariant, so we project
    d = rho * (a - p_WC) + m instead, which stays finite for far points (rho -> 0).

    Args:
        x_imu: Nominal IMU state (16,).
        lm: Landmark [a (3), theta, phi, rho].
        R_BC, t_BC: Camera-to-body rotation and translation.
        orientation_error: 'local' or 'global', see the module docstring.

    Returns:
        z_pred: Predicted normalized coordinates (2,), or None if behind the camera.
        H_x: Jacobian w.r.t. the IMU error state (2x15).
        H_l: Jacobian w.r.t. the landmark (2x6).
    """
    p, q = x_imu[0:3], x_imu[6:10]
    R_WB = R.from_quat(q).as_matrix()
    a, theta, phi, rho = lm[0:3], lm[3], lm[4], lm[5]
    m, dm_dtheta, dm_dphi = bearing(theta, phi)

    p_WC = p + R_WB @ t_BC
    d = rho * (a - p_WC) + m  # Ray to the landmark in world frame, scaled by rho
    h_B = R_WB.T @ d
    h_C = R_BC.T @ h_B
    if h_C[2] <= 1e-6:
        return None, None, None

    z_pred = h_C[:2] / h_C[2]
    J_proj = np.array([
        [1.0 / h_C[2], 0.0, -h_C[0] / h_C[2]**2],
        [0.0, 1.0 / h_C[2], -h_C[1] / h_C[2]**2]
    ])
    dhC_dd = R_BC.T @ R_WB.T

    H_x = np.zeros((2, IMU_DIM))
    H_x[:, 0:3] = J_proj @ (-rho * dhC_dd)  # Position
    # Orientation, including the lever arm t_BC
    if orientation_error == 'local':
        H_x[:, 6:9] = J_proj @ R_BC.T @ (skew_symmetric(h_B) + rho * skew_symmetric(t_BC))
    else:
        H_x[:, 6:9] = J_proj @ dhC_dd @ (skew_symmetric(d) + rho * skew_symmetric(R_WB @ t_BC))

    dd_dl = np.column_stack([rho * np.eye(3), dm_dtheta, dm_dphi, a - p_WC])
    H_l = J_proj @ dhC_dd @ dd_dl
    return z_pred, H_x, H_l


def init_landmark(x_imu, z, rho0, R_BC, t_BC, orientation_error='local'):
    """
    Create an inverse-depth landmark from one normalized observation at the current pose.

    Args:
        x_imu: Nominal IMU state (16,).
        z: Normalized (undistorted) image coordinates (2,).
        rho0: Initial inverse depth.
        R_BC, t_BC: Camera-to-body rotation and translation.
        orientation_error: 'local' or 'global', see the module docstring.

    Returns:
        lm: Landmark (6,).
        G_x: Jacobian w.r.t. the IMU error state (6x15).
        G_z: Jacobian w.r.t. the observation (6x2).
    """
    p, q = x_imu[0:3], x_imu[6:10]
    R_WB = R.from_quat(q).as_matrix()
    p_WC = p + R_WB @ t_BC
    r_B = R_BC @ np.array([z[0], z[1], 1.0])
    r_W = R_WB @ r_B

    rx, ry, rz = r_W
    s2 = rx**2 + rz**2
    s = np.sqrt(s2)
    n2 = s2 + ry**2
    theta = np.arctan2(rx, rz)
    phi = np.arctan2(-ry, s)
    lm = np.array([*p_WC, theta, phi, rho0])

    # d(theta, phi) / d(r_W)
    dang_dr = np.array([
        [rz / s2, 0.0, -rx / s2],
        [rx * ry / (s * n2), -s / n2, rz * ry / (s * n2)]
    ])

    G_x = np.zeros((LM_DIM, IMU_DIM))
    G_x[0:3, 0:3] = np.eye(3)
    if orientation_error == 'local':
        G_x[0:3, 6:9] = -R_WB @ skew_symmetric(t_BC)
        G_x[3:5, 6:9] = dang_dr @ (-R_WB @ skew_symmetric(r_B))
    else:
        G_x[0:3, 6:9] = -skew_symmetric(R_WB @ t_BC)
        G_x[3:5, 6:9] = dang_dr @ (-skew_symmetric(r_W))

    G_z = np.zeros((LM_DIM, 2))
    G_z[3:5, :] = dang_dr @ R_WB @ R_BC[:, :2]
    return lm, G_x, G_z


def boxplus(x_imu, dx, orientation_error='local'):
    """
    Inject an IMU error state into the nominal state: x (+) dx.

    Everything is additive except orientation, which is rotated on the side given by orientation_error.
    """
    p = x_imu[0:3] + dx[0:3]
    v = x_imu[3:6] + dx[3:6]
    if orientation_error == 'local':
        q = (R.from_quat(x_imu[6:10]) * R.from_rotvec(dx[6:9])).as_quat()
    else:
        q = (R.from_rotvec(dx[6:9]) * R.from_quat(x_imu[6:10])).as_quat()
    b_a = x_imu[10:13] + dx[9:12]
    b_g = x_imu[13:16] + dx[12:15]
    return np.hstack([p, v, q, b_a, b_g])


class EkfSlam:
    """
    Error-state EKF with the IMU state and inverse-depth landmarks in one covariance.

    Covariance layout: [IMU error (15) | landmark 0 (6) | landmark 1 (6) | ...]
    """

    def __init__(self, x_imu, P_imu, Q, T_BC, orientation_error='local'):
        self.x = np.asarray(x_imu, dtype=float)
        self.P = np.asarray(P_imu, dtype=float)
        self.Q = Q
        self.R_BC = T_BC[:3, :3]
        self.t_BC = T_BC[:3, 3]
        self.orientation_error = orientation_error
        self.landmarks = np.zeros((0, LM_DIM))

    @property
    def num_landmarks(self):
        return len(self.landmarks)

    def lm_slice(self, j):
        start = IMU_DIM + LM_DIM * j
        return slice(start, start + LM_DIM)

    def propagate(self, imu_measurements, dt):
        """
        IMU prediction. Landmarks are static, so only the IMU block and its
        cross-covariance with the landmarks change.
        """
        self.x, F = propagate_imu(self.x, imu_measurements, dt, orientation_error=self.orientation_error)
        P = self.P
        P[:IMU_DIM, :IMU_DIM] = F @ P[:IMU_DIM, :IMU_DIM] @ F.T + self.Q
        P[:IMU_DIM, IMU_DIM:] = F @ P[:IMU_DIM, IMU_DIM:]
        P[IMU_DIM:, :IMU_DIM] = P[:IMU_DIM, IMU_DIM:].T

    def inject(self, dx):
        self.x = boxplus(self.x, dx[:IMU_DIM], self.orientation_error)
        self.landmarks = self.landmarks + dx[IMU_DIM:].reshape(-1, LM_DIM)

    def update(self, residual, H, R_noise):
        """
        Generic EKF update with the Joseph-form covariance update.
        """
        PHt = self.P @ H.T
        S = H @ PHt + R_noise
        K = np.linalg.solve(S, PHt.T).T
        self.inject(K @ residual)
        IKH = np.eye(len(self.P)) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_noise @ K.T
        # ||I - KH|| is often ~50 here (uncertain inverse depths), so any round-off
        # asymmetry gets amplified ~2500x per update unless we remove it
        self.P = 0.5 * (self.P + self.P.T)

    def predict_landmark(self, j):
        """
        Predicted observation of landmark j and its Jacobian rows over the full state.
        """
        z_pred, H_x, H_l = landmark_measurement(self.x, self.landmarks[j], self.R_BC, self.t_BC,
                                                self.orientation_error)
        if z_pred is None:
            return None, None
        H = np.zeros((2, len(self.P)))
        H[:, :IMU_DIM] = H_x
        H[:, self.lm_slice(j)] = H_l
        return z_pred, H

    def update_landmarks(self, indices, z_obs, sigma, chi2_gate):
        """
        Batch reprojection update for observed landmarks, with per-landmark Mahalanobis gating.

        Args:
            indices: Landmark indices (M,).
            z_obs: Observed normalized coordinates (M, 2).
            sigma: Measurement noise std in normalized coordinates.
            chi2_gate: Gate on the squared Mahalanobis distance.

        Returns:
            accepted: Boolean mask (M,) of observations used in the update.
        """
        accepted = np.zeros(len(indices), dtype=bool)
        R_z = np.eye(2) * sigma**2
        residuals, Hs = [], []
        for i, (j, z) in enumerate(zip(indices, z_obs)):
            z_pred, H = self.predict_landmark(j)
            if z_pred is None:
                continue
            r = z - z_pred
            # H is nonzero only on the IMU block and this landmark's block
            s = self.lm_slice(j)
            cols = np.r_[0:IMU_DIM, s.start:s.stop]
            H_sub = H[:, cols]
            S = H_sub @ self.P[np.ix_(cols, cols)] @ H_sub.T + R_z
            if r @ np.linalg.solve(S, r) > chi2_gate:
                continue
            accepted[i] = True
            residuals.append(r)
            Hs.append(H)

        if residuals:
            self.update(np.concatenate(residuals), np.vstack(Hs), np.eye(2 * len(residuals)) * sigma**2)
        return accepted

    def add_landmark(self, z, R_z, rho0, sigma_rho):
        """
        Augment the state with a new inverse-depth landmark observed at z.

        Returns:
            Index of the new landmark.
        """
        lm, G_x, G_z = init_landmark(self.x, z, rho0, self.R_BC, self.t_BC, self.orientation_error)
        P = self.P
        cross = G_x @ P[:IMU_DIM, :]  # Correlation with everything already in the state
        P_ll = G_x @ P[:IMU_DIM, :IMU_DIM] @ G_x.T + G_z @ R_z @ G_z.T
        P_ll[5, 5] += sigma_rho**2
        self.P = np.block([[P, cross.T], [cross, P_ll]])
        self.landmarks = np.vstack([self.landmarks, lm])
        return self.num_landmarks - 1

    def remove_landmarks(self, indices):
        """
        Marginalize out landmarks: drop their state entries and covariance rows/columns.
        """
        if len(indices) == 0:
            return
        keep_lm = np.ones(self.num_landmarks, dtype=bool)
        keep_lm[list(indices)] = False
        keep = np.concatenate([np.ones(IMU_DIM, dtype=bool), np.repeat(keep_lm, LM_DIM)])
        self.P = self.P[np.ix_(keep, keep)]
        self.landmarks = self.landmarks[keep_lm]


def build_process_noise(dt):
    """
    Discrete process noise from the EuRoC IMU noise densities (sigma_c^2 * dt).

    The same Q serves both orientation-error conventions: the global one sees the gyro noise
    rotated by R, and R sigma^2 I R^T = sigma^2 I because the noise is isotropic.
    """
    acc_noise_density = 2.0000e-3       # [m/s^2/sqrt(Hz)]
    gyro_noise_density = 1.6968e-4      # [rad/s/sqrt(Hz)]
    acc_bias_random_walk = 3.0000e-3    # [m/s^3/sqrt(Hz)]
    gyro_bias_random_walk = 1.9393e-5   # [rad/s^2/sqrt(Hz)]

    Q = np.zeros((IMU_DIM, IMU_DIM))
    Q[3:6, 3:6] = np.eye(3) * acc_noise_density**2 * dt
    Q[6:9, 6:9] = np.eye(3) * gyro_noise_density**2 * dt
    Q[9:12, 9:12] = np.eye(3) * acc_bias_random_walk**2 * dt
    Q[12:15, 12:15] = np.eye(3) * gyro_bias_random_walk**2 * dt
    return Q


def initial_state(first_acc):
    """
    Standalone initialization, no ground truth (same scheme as echo-li).

    Roll and pitch come from gravity in the first accelerometer sample; yaw and position are
    unobservable, so they are simply zero. Velocity and biases start at zero with loose priors,
    and the filter has to estimate them.

    Returns:
        x_imu: Nominal IMU state (16,).
        P_imu: Initial error-state covariance (15x15).
    """
    q0 = initialize_orientation(first_acc)
    x_imu = np.hstack([np.zeros(3), np.zeros(3), q0, np.zeros(3), np.zeros(3)])
    P_imu = np.diag(np.concatenate([
        np.full(3, 1e-4),      # Position [m^2]: gauge, the origin is ours to choose
        np.full(3, 1.0),       # Velocity [m^2/s^2]: loose, tolerates a moving start
        np.full(3, 0.05**2),   # Orientation [rad^2]: gravity alignment error
        np.full(3, 0.5**2),    # Accelerometer bias [m^2/s^4]: EuRoC biases reach ~0.5 m/s^2
        np.full(3, 0.05**2),   # Gyroscope bias [rad^2/s^2]
    ]))
    return x_imu, P_imu
