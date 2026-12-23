# Franka FR3 vision-guided manipulation

An integrated RGB-D pick-and-place experiment for a simulated seven-joint Franka FR3 with a parallel-jaw gripper. The robot identifies the cube from a camera image, generates Cartesian grasp and placement motions, executes them in MuJoCo, and checks finger contact and table support.

The motivating failure is a direct approach to a biased cube-center estimate: the gripper contacted the cube before the intended grasp. A top-surface estimator and staged approach were investigated to address that failure.

![Recorded successful pick-and-place episode, replayed at twice real-time speed](results/replay.gif)

*Visualization of saved lab configurations, rendered in the reconstructed scene. The animation is a replay, not a new trial.*

## Pipeline

1. **Observation:** Render 640 × 480 RGB and axial depth from a fixed external camera. Backproject valid pixels using the camera intrinsics, convert into the world frame, crop the workspace and segment orange points within the cube-height band.
2. **Localization:** Compare a robust percentile bounding box (1st/99th percentiles for XY, 98th-percentile height minus half the cube size for Z) with the top-surface mean (2 mm band below the 98th-percentile height, mean XY and median Z minus half the cube size). Both assume a known 50 mm cube and approximately horizontal upper face.
3. **Cartesian planning:** Generate approximately 2 mm-spaced straight-line pose waypoints. Use damped least-squares Jacobian IK, warm-started from the previous solution, with fixed initial TCP orientation and arm joint-limit clipping. IK uses a separate simulation data object, so planning does not advance the physical simulation.
4. **Motion:** Interpolate between joint waypoints with quintic timing. The MuJoCo arm and gripper position actuators advance the dynamic simulation. An open gripper approaches the estimated center directly, or first moves above the cube and then descends vertically.
5. **Grasp and lift:** Close the gripper, require bilateral finger contact, and reverse the descent/approach path. Guard against sustained loss of finger contact and unexpected table support during transport.
6. **Placement:** Compute the cube-to-TCP translation offset from the initial visual estimate and settled gripper pose. With approximately fixed TCP orientation, command the placement goal minus this offset. Lower until table support is detected, then release and retreat.
7. **Verification:** Observe the scene again. Compare the final perceived center and, separately, the simulation ground truth with the specified goal. The final image is for verification, not corrective motion.

The controller receives the image-derived target rather than the cube's true center. Cube ground truth is used to initialize the simulation and compute evaluation metrics; simulated contact identities and normal forces provide feedback. No ground-truth object pose is passed as a grasp target in the vision-guided runs.

![Six stages from the original successful episode](results/stages.png)

## Original lab recordings

These three saved runs establish the progression from a known-position scripted reference to camera-guided manipulation. Metrics below are recomputed from the original recorded data. Success and stop reason are retained from each original run's saved outcome; the recording does not contain every original check (e.g. final velocity), so the offline benchmark does not pretend to re-run the dynamics or re-establish all original success criteria.

| Original run | Initial localization error (mm) | Max lift (mm) | Final XY distance to goal (mm) | Recorded outcome |
| --- | ---: | ---: | ---: | --- |
| Known-position scripted | N/A | 136.80 | 2.32 | Success |
| Bounding box + direct approach | 17.95 | 0.00 | 155.32 | Stopped during approach |
| Top mean + staged approach | 3.15 | 102.08 | 2.82 | Success |

The failed run stopped on premature finger contact before moving the cube to the goal. Its reported 155.32 mm is the final cube-to-goal distance, not the error of a completed placement. The successful top-mean episode has a final 3D localization residual of 5.90 mm and a visual XY goal residual of 4.94 mm; ground-truth XY placement error is 2.82 mm. The initial localization error fell 82.4% relative to the bounding box for this shifted cube.

![Recorded comparison](results/recorded_comparison.png)

![Original TCP and cube paths](results/approach_paths.png)

![Successful recorded execution: contact, height and opening](results/execution_timeline.png)

The recorded revisions changed both localization and approach/transport geometry. They therefore do not isolate the causal contribution of either modification. The known-position run also used a different starting configuration and goal; it is a reference rather than a controlled comparison.

## Live controlled comparison

A separate experiment runs fresh RGB-D capture and physical simulation for each of four combinations: two center estimators × two approach strategies. These four runs use the same initial cube XY = (0.540, -0.035) m, same goal = (0.550, 0.120, 0.375) m, same orientation and gripper/placement logic, and the same camera and model. Both approaches use a shared 80 mm nominal transport clearance. The staged method adds a separate pre-grasp waypoint 80 mm above the estimated cube top and a 2 s vertical descent; the direct method omits that waypoint. Lift reverses the corresponding approach/descent reference. Consequently lift heights and total time are not held equal across approach variants.

| Estimator | Approach | Initial error (mm) | Max lift (mm) | Final XY distance (mm) | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| Bounding box | Direct | 18.33 | 0.00 | 155.32 | Stopped: finger contact during approach |
| Top mean | Direct | 2.18 | 136.55 | 2.69 | Pass |
| Bounding box | Staged | 18.33 | 92.66 | 2.15 | Placed, but lift criterion missed |
| Top mean | Staged | 2.18 | 102.07 | 2.75 | Pass |

The staged bounding-box attempt completed placement but failed the original greater-than-100 mm lift condition. It did **not** fail to grasp or place the cube. With this initial condition and renderer, the top-surface estimator passes with both approaches; staging alone is not necessary for successful placement here.

![Live controlled comparison](results/live_comparison.png)

![Before and after image segmentation from live staged top mean](results/live_perception.png)

Two additional start locations are evaluated with the staged top-mean method and the same goal:

| Initial cube XY (m) | Initial localization error (mm) | Actual XY placement error (mm) | Outcome |
| --- | ---: | ---: | --- |
| (0.540, −0.065) | 1.95 | 2.65 | Pass |
| (0.560, 0.025) | 1.79 | 2.52 | Pass |

Four of the six live trials passed all criteria, including all three tested staged top-mean initial positions. These are six deterministic trials, not an estimate of real-world reliability. The figures and CSV contain the reference results for the tested runtime. Fresh rendering with newer models/software or a different graphics backend can shift the measurements relative to the original recordings and affect borderline thresholds.

### Vision-guided success criteria

A successful run must complete placement and retreat without a failure, achieve lift > 100 mm, actual and perceived XY goal error < 15 mm, final true vertical error < 5 mm, final cube speed < 0.01 m/s, final table normal force within 15% of the cube weight, and both finger normal forces < 0.05 N. The cube weighs approximately 0.981 N. A bilateral-grasp guard allows up to 0.10 s of consecutive loss of contact during an active grasp.

## Reproduce

Python 3.12 and the pinned dependencies are recommended.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out runs/recorded
```

These commands are offline after dependency installation: the tests include a simple built-in MuJoCo prismatic rig for the Jacobian IK regression, and the benchmark reads the supplied recorded data without rendering or downloading robot assets.

To execute one new simulated pick-and-place trial:

```bash
python simulate.py --estimator top_mean --approach staged --out runs/live/demo.npz
```

To run the six fresh RGB-D/dynamics comparisons, save per-trial logs and generate plots:

```bash
python live_benchmark.py --out runs/live_full
```

To reproduce the GIF and stage snapshots from recorded configurations:

```bash
python replay.py --out runs/replay
```

The live and replay commands require MuJoCo graphics support and may download the FR3 and Panda hand models from MuJoCo Menagerie on first use. On a headless Linux host with EGL drivers, prefix the commands with `MUJOCO_GL=egl`. On Windows use the default supported renderer. The command-line options `--arm-xml` and `--hand-xml` also accept local model paths.

## Data and structure

The three files in `data/` are unmodified recordings from the lab manipulation experiments:
- `known_position.npz`: Lesson 06, originally `franka_pick_place.npz`.
- `bbox_direct.npz`: Lesson 07, originally `franka_vision_pick_place.npz`.
- `top_mean_staged.npz`: Lesson 07, originally `franka_vision_pick_place_topmean.npz`.

The logs include simulation time, phase, generalized configuration, TCP position, gripper opening and contact force. The generalized state in these recordings has 16 coordinates (seven arm joints, two gripper joints, and the cube free joint with three translation and four quaternion coordinates). The vision recordings additionally include initial/final estimated and actual cube centers and goal coordinates.

| File | Responsibility |
| --- | --- |
| `scene.py` | FR3/gripper/table/camera model, state initialization and rendering |
| `geometry.py`, `localization.py`, `perception.py` | RGB-D backprojection, segmentation and object localization |
| `planning.py` | Damped Jacobian pose IK, Cartesian waypoint planning and timing |
| `contacts.py` | Contact force measurements and task guards |
| `simulate.py` | Feedback-guarded manipulation state sequence |
| `live_benchmark.py` | Fresh simulation and controlled experiment cases |
| `benchmark.py`, `report.py` | Recorded evaluation and charts |
| `replay.py` | Render saved configurations for visualization |
| `tests/` | 22 algorithm and recorded regression tests |
| `results/` | Reference plots, tables and replay |

## Scope

- The object is a known-size cube with a known color; its initial yaw is aligned with the gripper. The camera uses simulator-known intrinsics/extrinsics, not a hardware calibration.
- The visual estimate is made before planning and after the task; contact feedback is used during manipulation. This is not continuous visual servoing, learning-based grasp prediction, or a general six-dimensional object pose estimator.
- Waypoints are Cartesian pose IK, not sampling-based obstacle-aware RRT in this task. The approach trajectory is checked through simulation contact guards rather than a complete collision certificate. Quintic progress is applied to piecewise linear joint waypoint interpolation; it does not prove acceleration continuity at every internal waypoint.
- The arm uses the built-in position actuators, not the separate torque-feedforward controller studied in the trajectory-control project. Contact readings are simulator-instrumented, not measured physical force sensors. The staged geometry and success criteria are specific to these tabletop trials.
- No hardware safety, real-world success rate or general end-to-end robustness is established. Next steps include camera calibration, randomized object pose and lighting, grasp orientation estimation, and repeated error/noise sweeps.

Related repositories: [motion planning](https://github.com/MeisamKhorshidi/franka-motion-planning), [trajectory control](https://github.com/MeisamKhorshidi/franka-trajectory-control), [robot perception](https://github.com/MeisamKhorshidi/franka-robot-perception).

The robot and hand models are supplied by [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and retain their original licenses.
