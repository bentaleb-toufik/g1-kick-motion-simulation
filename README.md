# G1 Kick Motion Simulation (MuJoCo + TSID)

Simulation-only demo of a coordinated single-leg kick on a **Unitree G1 (29-DoF)** using **MuJoCo** and a whole-body **TSID** (Task-Space Inverse Dynamics) QP controller.

> Status: simulation demo (not hardware-validated). No walking claim.

## What this shows

- Weight shift onto the support leg (CoM lateral shift).
- Measured unload gate before releasing the swing foot (MuJoCo contact forces).
- Smooth kick trajectory: stabilize → chamber (flex) → extend → retract → return/hold.
- Arm counterbalance + torso/waist coordination.
- In-scene trajectories: actual vs reference vs predicted swing-foot path.

## Measured result (simulation)

Run: 14 s, 2 ms control, 29 torque actuators, MuJoCo G1 MJCF.

- solve_failures = 0, 
onfinite = 0 (7000 control solves)
- max_inclination = 0.127 rad, inal_inclination = 0.090 rad
- max_tau = 40.31 (no saturation)
- end support split: left_fz = 326.1 N, ight_fz = 0.97 N (99.7% / 0.3%)
- kick amplitude: **+22 cm Z** lift, **+35 cm X** forward

The binary's static standing gate may print FAIL for this demo mode because CoM is intentionally shifted over the support leg; the measured balance/solver/force metrics above are the relevant evidence.

## Method

- **Physics:** MuJoCo torque-controlled simulation (models/g1/scene_torque.xml, models/g1/g1_torque.xml).
- **Whole-body control:** TSID QP at 2 ms. Tasks/constraints include CoM, posture, foot contact constraints, and swing-foot SE3 reference tracking.
- **Contact logic:** COM is shifted over the support foot; swing contact is removed only after measured force unload (left/right force split gate). Foot trajectory is then commanded as a smooth quintic.
- **Stability measures used for the large kick:** slight crouch (lower COM), 0.13 m lateral COM shift, stronger arm counterbalance, torso roll/yaw coordination, slower 2 s motion phases.

## Files

- pps/g1_kick_motion.cpp — MuJoCo + TSID kick demo (viewer/recording/trajectories).
- include/wbc/tsid_wbc.hpp, src/wbc/tsid_wbc.cpp — TSID whole-body controller wrapper.
- models/g1/ — Unitree G1 MJCF model/assets used by the demo.
- esults/g1_kick_motion.mp4 — recorded simulation video.

## Dependencies

- MuJoCo 3.x
- TSID
- Pinocchio
- Eigen3
- qpOASES / eiquadprog (as required by your TSID build)
- GLFW (optional, for viewer)
- CMake + C++17 compiler

## Build (example)

This is a minimal package extracted from a larger workspace. Adjust TSID/Pinocchio/MuJoCo paths for your machine.



## Run



Controls: left-drag rotate, right-drag pan, scroll zoom.

## Notes / limits

- Simulation only; no hardware safety or real-robot claim.
- The 22 cm / 35 cm kick is stable with the stabilizing measures above in this simulation; larger/faster motions can destabilize without additional balance control (e.g. explicit angular momentum/ZMP regulation).
- G1 model assets are from Unitree's unitree_mujoco distribution (see models/g1/LICENSE and provenance files).
