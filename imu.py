import numpy as np
from scipy.spatial.transform import Rotation as R

def initialize_orientation(accelerometer_reading):
    """
    Initialize orientation based on the first accelerometer reading.

    accelerometer_reading: Gravity vector in the IMU frame [a_x, a_y, a_z].

    Returns:
    q_init: Initial orientation as a quaternion [x, y, z, w] (scipy order).
    """
    # World gravity vector
    g_world = np.array([0, 0, 9.81])

    # Normalize accelerometer reading to get gravity direction in IMU frame
    g_body = accelerometer_reading / np.linalg.norm(accelerometer_reading)

    # Compute rotation from body frame to world frame
    # R.align_vectors aligns g_body -> g_world
    rotation, _ = R.align_vectors([g_world], [g_body])

    # Convert rotation to quaternion
    q_init = rotation.as_quat()  # Quaternion format: [x, y, z, w]
    return q_init

def propagate_imu(x_t, imu_measurements, dt, g=np.array([0, 0, 9.81]), orientation_error='local'):
    """
    Propagate the nominal state and error state using IMU measurements, including gyroscope-driven prediction.

    Args:
        x_t: Current state vector (nominal state).
        imu_measurements: Accelerometer and gyroscope readings.
        dt: Time step.
        g: Gravity vector in the world frame.
        orientation_error: 'local' (R Exp(dtheta), body frame) or 'global' (Exp(dtheta) R, world frame).

    Returns:
        x_t_next: Propagated nominal state vector.
        F_delta: Error-state transition matrix.
    """
    # Extract components from the state
    p_t, v_t, q_t, b_a, b_g = np.split(x_t, [3, 6, 10, 13])

    # Correct IMU measurements for biases
    acc = imu_measurements[:3] - b_a  # Accelerometer
    gyro = imu_measurements[3:] - b_g  # Gyroscope

    # Update orientation (nominal state)
    omega = gyro * dt
    delta_q = R.from_rotvec(omega).as_quat()  # Small rotation as quaternion
    q_t_next = (R.from_quat(q_t) * R.from_quat(delta_q)).as_quat()

    # Update velocity and position
    R_t = R.from_quat(q_t).as_matrix()  # Rotation matrix from quaternion
    acc_world = R_t @ acc - g  # Acceleration in world frame
    v_t_next = v_t + acc_world * dt
    p_t_next = p_t + v_t * dt + 0.5 * acc_world * dt**2

    # Biases remain constant
    b_a_next = b_a
    b_g_next = b_g

    # Combine updated nominal state
    x_t_next = np.hstack([p_t_next, v_t_next, q_t_next, b_a_next, b_g_next])

    # Error-state transition matrix
    F_delta = np.eye(15)
    F_delta[0:3, 3:6] = np.eye(3) * dt  # Position depends on velocity
    F_delta[3:6, 9:12] = -R_t * dt  # Velocity depends on accelerometer bias
    if orientation_error == 'local':
        F_delta[3:6, 6:9] = -R_t @ skew_symmetric(acc) * dt  # Velocity depends on orientation
        # A body-frame error is carried along by the body's own rotation
        F_delta[6:9, 6:9] = R.from_rotvec(gyro * dt).as_matrix().T
        F_delta[6:9, 12:15] = -np.eye(3) * dt  # Orientation depends on gyro bias
    else:
        F_delta[3:6, 6:9] = -skew_symmetric(R_t @ acc) * dt
        # A world-frame error does not move with the body; only gyro bias, rotated to world, drives it
        F_delta[6:9, 12:15] = -R_t * dt

    return x_t_next, F_delta

def skew_symmetric(v):
    """
    Create a skew-symmetric matrix from a 3D vector.
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
