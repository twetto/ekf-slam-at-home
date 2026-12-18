"""
Record a run of the filter for the replay player on twetto.idv.tw/notes.

Writes, into OUTPUT_DIR:
    <name>.mp4   the camera feed, half resolution, every STRIDE-th frame
    <name>.bin   per-frame landmarks (pixel position, estimated depth), rejected and new tracks
    <name>.json  timing, the aligned estimated and ground-truth top-down trajectories, per-frame stats

Usage: python tools/record_viz.py OUTPUT_DIR   (needs ffmpeg on PATH)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_euroc import run  # noqa: E402
from ekf_slam import bearing  # noqa: E402
from dataloader import load_ground_truth  # noqa: E402
from evaluation import align_se3  # noqa: E402

SEQUENCE = 'V1_01_easy'
NAME = 'v1_01'
STRIDE = 2           # 20 Hz camera -> 10 Hz player
W, H = 376, 240      # video size (half of 752 x 480)


def camera_depth(ekf, n):
    """Depth [m] of the first n landmarks in the current camera frame (not along the anchor's ray)."""
    R_WB = R.from_quat(ekf.x[6:10]).as_matrix()
    p_WC = ekf.x[0:3] + R_WB @ ekf.t_BC
    lms = ekf.landmarks[:n]
    m = np.array([bearing(theta, phi)[0] for theta, phi in lms[:, 3:5]]).reshape(-1, 3)
    rho = np.maximum(lms[:, 5], 1e-3)
    p_W = lms[:, 0:3] + m / rho[:, None]
    return ((p_W - p_WC) @ R_WB @ ekf.R_BC)[:, 2]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fps = 20 / STRIDE
    ffmpeg = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}', '-r', str(fps),
         '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
         str(out / f'{NAME}.mp4')], stdin=subprocess.PIPE)

    frames, count = [], [0]

    def on_frame(t, img, pts, ekf, rejected, new_pts, num_tracked, num_accepted):
        count[0] += 1
        if (count[0] - 1) % STRIDE:
            return
        ffmpeg.stdin.write(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).tobytes())
        depth_mm = np.clip(1000.0 * camera_depth(ekf, len(pts)), 0, 65535)
        frames.append((t, np.column_stack([pts * 2, depth_mm]), np.asarray(rejected) * 2, np.asarray(new_pts) * 2,
                       num_tracked, num_accepted))

    times, states, _ = run(SEQUENCE, show=False, on_frame=on_frame)
    ffmpeg.stdin.close()
    ffmpeg.wait()

    # Landmarks as one flat uint16 stream: per frame [n_lm, n_rej, n_new, (x2, y2, depth_mm) * n_lm, (x2, y2) * ...]
    stream = [len(frames)]
    for _, lms, rej, new, _, _ in frames:
        stream += [len(lms), len(rej), len(new)]
        for arr in (lms, rej.reshape(-1, 2), new.reshape(-1, 2)):
            stream += np.round(arr).astype(int).ravel().tolist()
    np.array(stream, dtype=np.uint16).tofile(out / f'{NAME}.bin')

    # Top-down trajectories at the frame times, the estimate rigidly aligned to ground truth (as in the evaluation)
    gt = load_ground_truth(f'{SEQUENCE}/mav0/state_groundtruth_estimate0/data.csv')
    gt_t = gt['timestamp'].values
    gt_xyz = gt[['p_x', 'p_y', 'p_z']].values
    in_gt = (times >= gt_t[0]) & (times <= gt_t[-1])
    gt_at = np.column_stack([np.interp(times[in_gt], gt_t, gt_xyz[:, i]) for i in range(3)])
    R_align, t_align = align_se3(states[in_gt, :3], gt_at)
    est = states[:, :3] @ R_align.T + t_align

    ft = np.array([f[0] for f in frames])
    idx = np.clip(np.searchsorted(times, ft), 0, len(times) - 1)
    covered = (ft >= gt_t[0]) & (ft <= gt_t[-1])
    meta = {
        'sequence': SEQUENCE, 'fps': fps, 'size': [752, 480],
        't': np.round(ft - ft[0], 2).tolist(),
        'est': np.round(est[idx, :2] * 100).astype(int).tolist(),
        'gt': [[int(round(np.interp(t, gt_t, gt_xyz[:, 0]) * 100)), int(round(np.interp(t, gt_t, gt_xyz[:, 1]) * 100))]
               if c else None for t, c in zip(ft, covered)],
        'stats': [[int(f[4]), int(f[5])] for f in frames],
    }
    (out / f'{NAME}.json').write_text(json.dumps(meta, separators=(',', ':')), encoding='utf-8')
    for ext in ('mp4', 'bin', 'json'):
        p = out / f'{NAME}.{ext}'
        print(f'wrote {p} ({p.stat().st_size / 1024:.0f} KB)')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
