import re
import numpy as np
import pandas as pd

def load_imu_data(file_path):
    """
    Load IMU data from EuRoC ASL format.
    """
    imu_data = pd.read_csv(file_path, skiprows=1, header=None)
    imu_data.columns = ['timestamp', 'w_x', 'w_y', 'w_z', 'a_x', 'a_y', 'a_z']
    imu_data['timestamp'] = imu_data['timestamp'] * 1e-9  # Convert nanoseconds to seconds
    return imu_data

def load_ground_truth(file_path):
    """
    Load ground truth data from EuRoC ASL format.
    """
    gt_data = pd.read_csv(file_path, skiprows=1, header=None)
    gt_data.columns = [
        'timestamp', 'p_x', 'p_y', 'p_z',
        'q_w', 'q_x', 'q_y', 'q_z',
        'v_x', 'v_y', 'v_z',
        'b_wx', 'b_wy', 'b_wz', 'b_ax', 'b_ay', 'b_az'
    ]
    gt_data['timestamp'] = gt_data['timestamp'] * 1e-9  # Convert nanoseconds to seconds
    return gt_data

def load_camera_calibration(sensor_yaml):
    """
    Read a EuRoC cam sensor.yaml without needing PyYAML.

    Returns:
        K: 3x3 intrinsic matrix.
        dist: Radial-tangential distortion coefficients (4,).
        T_BC: 4x4 camera-to-body transform (T_BS in EuRoC terms).
    """
    with open(sensor_yaml) as f:
        text = f.read()

    def numbers(key):
        block = re.search(key + r':\s*(?:\n\s*cols:.*\n\s*rows:.*\n\s*data:)?\s*\[([^\]]*)\]', text).group(1)
        return np.array([float(v) for v in block.replace('\n', ' ').split(',')])

    fu, fv, cu, cv = numbers('intrinsics')
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
    dist = numbers('distortion_coefficients')
    T_BC = numbers('T_BS').reshape(4, 4)
    return K, dist, T_BC
