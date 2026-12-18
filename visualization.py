"""
Live view of the running filter and the final 3-D trajectory plot.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np


def draw_frame(img, pts, rhos, rejected_pts, new_pts, trajectory, text):
    """
    Live view: tracks colored by estimated depth (left), top-down trajectory (right).

    Args:
        img: Grayscale camera image.
        pts: Pixel positions of the landmarks in the state (N, 2).
        rhos: Their inverse depths (N,).
        rejected_pts: Tracks gated out this frame (M, 2).
        new_pts: Landmarks just added this frame (K, 2).
        trajectory: Estimated positions so far (T, 3).
        text: Status line.
    """
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if len(pts):
        # Depth 0.5 m (red) .. 6 m (blue) on the turbo colormap
        depth = 1.0 / np.maximum(rhos, 1e-3)
        levels = np.clip((6.0 - depth) / 5.5 * 255, 0, 255).astype(np.uint8)
        colors = cv2.applyColorMap(levels.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for (x, y), c in zip(pts, colors):
            cv2.circle(vis, (int(x), int(y)), 4, tuple(int(v) for v in c), -1)
    for x, y in rejected_pts:
        cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    for x, y in new_pts:
        cv2.circle(vis, (int(x), int(y)), 6, (255, 255, 255), 1)
    cv2.putText(vis, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "near", (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "far", (60, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 1, cv2.LINE_AA)

    # Top-down (x, y) trajectory, auto-scaled to fit the panel
    size = vis.shape[0]
    panel = np.full((size, size, 3), 30, dtype=np.uint8)
    xy = trajectory[:, :2]
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    scale = 0.85 * size / max(np.ptp(xy, axis=0).max(), 1.0)  # [px/m]
    to_px = lambda p: (int(size / 2 + (p[0] - center[0]) * scale), int(size / 2 - (p[1] - center[1]) * scale))
    cv2.polylines(panel, [np.array([to_px(p) for p in xy], dtype=np.int32)], False, (0, 200, 0), 1, cv2.LINE_AA)
    cv2.circle(panel, to_px(xy[-1]), 5, (0, 255, 255), -1)
    cv2.line(panel, (10, size - 15), (10 + int(scale), size - 15), (200, 200, 200), 2)
    cv2.putText(panel, "1 m", (10, size - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "top view (x, y)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return np.hstack([vis, panel])


# 3D plot of ground truth and the (aligned) VIO estimate
def plot_3d_trajectory(gt_data, predicted_positions):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Ground truth
    ax.plot(
        gt_data['p_x'], gt_data['p_y'], gt_data['p_z'],
        label='Ground Truth', linestyle='--', alpha=0.7
    )

    # Estimated trajectory
    predicted_positions = np.array(predicted_positions)
    ax.plot(
        predicted_positions[:, 0],
        predicted_positions[:, 1],
        predicted_positions[:, 2],
        label='EKF-SLAM (aligned)'
    )

    # Add labels and legend
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Z Position (m)')
    ax.legend()
    ax.set_title('Monocular EKF-SLAM VIO vs. Ground Truth')

    plt.show()
