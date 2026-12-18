# ekf-slam-at-home

A minimal monocular visual-inertial odometry (VIO) tutorial: **EKF-SLAM with inverse-depth landmarks**, about 700 lines of NumPy/OpenCV, running on the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).

The companion notes explain the math from the ground up: [From Bayes' rule to the Kalman filter](https://twetto.idv.tw/notes/part1-map.html) and [Build your EKF-SLAM at home](https://twetto.idv.tw/notes/part2-ekf-slam.html).

It uses only the IMU and the left camera (cam0). Ground truth is used for evaluation and nothing else.

## Setup

```
pip install numpy scipy pandas opencv-python matplotlib
```

Download a EuRoC sequence in ASL format and extract it next to the code:

```
./V2_02_medium/mav0/...
./run_euroc.py
```

## Run

```
python run_euroc.py
```

A live window shows the filter running. Press `q` to stop early. At the end it prints the error against ground truth and plots the aligned 3-D trajectory. Change `SEQUENCE` at the top of `run_euroc.py` to pick another sequence, set `SHOW = False` for a faster headless run, and set `ORIENTATION_ERROR` to `'global'` or `'local'` to pick how the orientation error is defined (see below).

**Live view.** Left: the camera image. Each landmark in the state is a dot colored by its estimated depth (red is near, 0.5 m; blue is far, 6 m). White rings are landmarks added this frame; red crosses are tracks rejected by the χ² gate. Right: the estimated trajectory seen from above. Watch a new landmark's color: it starts at the 2 m prior and settles to its true depth within a few frames of camera motion.

**Expected results** (full sequence, cold start; all parameters were tuned on `V2_02_medium` only). Rotation error is also split into tilt (error in the gravity direction) and yaw (error about gravity):

| sequence | orientation error | ATE position RMSE | rotation RMSE | tilt | yaw |
|---|---|---|---|---|---|
| `V2_02_medium` | global | 0.174 m | 3.08 deg | 2.05 deg | 2.29 deg |
| `V2_02_medium` | local | 0.178 m | 3.34 deg | 2.39 deg | 2.33 deg |
| `V1_01_easy` | global | 0.054 m | 5.74 deg | 2.73 deg | 5.05 deg |
| `V1_01_easy` | local | 0.064 m | 5.58 deg | 2.73 deg | 4.87 deg |

The two formulations perform about the same; the differences are within what a small tuning change would move. Two things to know when reading the tilt column. First, the rigid alignment fits a full 3-D rotation from positions, so on `V2_02_medium` most of the reported tilt comes from the alignment itself (alignment-free tilt is about 1 deg). Second, `V1_01_easy` has a horizontal accelerometer bias of about 0.45 m/s², which tilts the first gravity reading by 2.7 deg. Tilt and horizontal accelerometer bias can only be told apart while the IMU rotates, and this sequence rotates little, so that initial tilt error mostly stays.

## Files

| file | contents |
|---|---|
| `run_euroc.py` | Main loop, tuning parameters, entry point |
| `ekf_slam.py` | The filter: inverse-depth measurement model, `EkfSlam` state/covariance, initialization |
| `imu.py` | IMU propagation (nominal state + error-state transition) and gravity alignment |
| `frontend.py` | KLT tracking with forward-backward check, GFTT detection, undistortion |
| `dataloader.py` | EuRoC CSV and camera calibration loaders |
| `evaluation.py` | Rigid Umeyama alignment and ATE |
| `visualization.py` | Live view and 3-D trajectory plot |
| `test_ekf_slam_jacobians.py` | Analytic Jacobians vs. finite differences; state bookkeeping |
| `test_gt_reprojection.py` | Measurement conventions (extrinsics, timing) checked against GT poses |
| `tools/record_viz.py` | Records a run for the replay player in the notes (needs ffmpeg) |

## How it works

**State.** An error-state EKF. The nominal state is position, velocity, orientation (quaternion), accelerometer bias and gyroscope bias; the covariance lives on a 15-dim error state `[δp, δv, δθ, δb_a, δb_g]` with orientation error as a rotation vector. Each landmark adds 6 entries, and everything shares one covariance matrix:

```
P = [ IMU (15)  | landmark 0 (6) | landmark 1 (6) | ... ]
```

**Orientation error: local or global.** Everything in the state is updated by addition except orientation, which is updated by a small rotation `Exp(δθ)`. That rotation can be applied on either side of the estimate, and `ORIENTATION_ERROR` picks which:

- `'local'`: `R = R̂ Exp(δθ)`. `δθ` is in the body frame. This is the classic error-state EKF (Solà).
- `'global'`: `R = Exp(δθ) R̂`. `δθ` is in the world frame, whose z axis is gravity, so the error splits into the two axes of a gravity-anchored compass: `δθ_x, δθ_y` tilt the gravity direction (observable from the accelerometer), and `δθ_z` turns the heading around it (yaw, unobservable). Gravity needs no extra state, since its direction in the body frame is just `R̂ᵀ e_z`. The orientation block of `P` reads directly as tilt and yaw uncertainty.

To first order the two describe the same uncertainty (`δθ_global = R̂ δθ_local`). Only `boxplus` and the orientation columns of `F`, `H_x` and `G_x` differ, and the tests check both.

**Propagation** (`imu.py`). Every IMU sample integrates the nominal state and propagates the IMU block of `P` with the error-state Jacobian `F`. Landmarks are static, so only the IMU block and its cross-covariance with the landmarks change.

**Landmarks** (`ekf_slam.py`). Each landmark is stored in inverse depth: the camera position where it was first seen (anchor `a`), a bearing (azimuth `θ`, elevation `φ`), and inverse depth `ρ`. The point is `a + m(θ, φ) / ρ`. One image says nothing about depth, but "somewhere between 1 m and infinity" is close to Gaussian in `ρ`, so a landmark can join the state on first sight with `ρ = 0.5 ± 0.25`, and its depth converges as the camera moves.

**Measurement.** A landmark is projected into the current camera as `ρ (a − p_C) + m`, which has the same direction as the point but stays finite when `ρ → 0`, and is compared with the tracked, undistorted feature. Every tracked landmark is gated individually by its Mahalanobis distance, then all accepted ones go into one batch update.

**Scale.** The camera only gives bearings, but the accelerometer is metric. The shared covariance couples them, so metric scale (and the landmark depths) become observable whenever the camera accelerates. There is no separate scale estimation.

**Initialization.** Roll and pitch come from gravity in the first accelerometer sample. Yaw and position are unobservable, so they start at zero; velocity and biases start at zero with loose priors and are estimated by the filter.

**One numerical detail.** New landmarks have very uncertain depth, so `‖I − KH‖` is often around 50 and the Joseph-form update amplifies round-off asymmetry in `P` by roughly 50² per update. Without `P = (P + Pᵀ)/2` after each update, the filter diverges within a few seconds.

## Tests

```
python test_ekf_slam_jacobians.py   # seconds
python test_gt_reprojection.py      # about a minute
```

The first compares every analytic Jacobian (`H_x`, `H_l`, `G_x`, `G_z` and the propagation matrix `F`) with central finite differences, for both orientation-error conventions. The second fits landmarks to ground-truth camera poses with the filter's own measurement model. Correct conventions give about 1.3 px median reprojection error with no bias; an inverted camera extrinsic gives about 130 px, and a camera-IMU time offset shows up as a clear minimum away from 0 ms.

## Limitations

This is a tutorial filter, not a competitive VIO system.

- The update costs O(N²) in the number of landmarks, which is why the state holds 40 at a time. MSCKF and sliding-window optimizers avoid this.
- Like any EKF-SLAM, it becomes overconfident in yaw over long runs. First-estimate Jacobians (FEJ) are the standard fix.
- There is no loop closure, so drift is never corrected once a landmark leaves the view.
- Measurement noise is treated as independent per frame, although KLT drift on long tracks is correlated.
