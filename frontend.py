"""
Visual front end: KLT tracking, corner detection and undistortion for cam0.
"""
import cv2
import numpy as np

MIN_FEATURE_DISTANCE = 20  # [px] between features
FB_THRESHOLD = 1.0         # [px] forward-backward KLT consistency


def track_klt(prev_img, img, prev_pts):
    """
    KLT tracking with a forward-backward consistency check.

    Returns:
        pts: Tracked pixel positions (N, 2).
        good: Boolean mask (N,) of reliable tracks.
    """
    p0 = prev_pts.reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_img, img, p0, None)
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(img, prev_img, p1, None)
    fb_error = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    pts = p1.reshape(-1, 2)
    h, w = img.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_error < FB_THRESHOLD) & inside
    return pts, good


def detect_new_features(img, existing_pts, max_new):
    """
    GFTT corners away from features we already track.
    """
    if max_new <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    mask = np.full(img.shape, 255, dtype=np.uint8)
    for x, y in existing_pts:
        cv2.circle(mask, (int(x), int(y)), MIN_FEATURE_DISTANCE, 0, -1)
    corners = cv2.goodFeaturesToTrack(img, maxCorners=max_new, qualityLevel=0.01,
                                      minDistance=MIN_FEATURE_DISTANCE, mask=mask)
    return np.zeros((0, 2), dtype=np.float32) if corners is None else corners.reshape(-1, 2)


def undistort_normalized(pts, K, dist):
    """
    Distorted pixels -> undistorted normalized image coordinates (N, 2).
    """
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
