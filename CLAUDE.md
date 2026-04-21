# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Standalone implementation of the FACTR low-cost force-feedback teleoperation system (paper: https://arxiv.org/abs/2502.17432). A leader arm built from Dynamixel servos drives a Franka follower arm over ZMQ. The leader provides gravity compensation, null-space regulation, static-friction compensation, and joint-limit barriers so a human can backdrive it freely.

## Common commands

Hardware prerequisite for every run — USB latency timer must be 1, otherwise `teleop.py` raises immediately on startup:
```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
```

Run teleop connected to a `franka_server` instance:
```bash
python main.py --config config.yaml --server-ip 172.16.0.2
```

Standalone mode (leader arm only, no Franka follower):
```bash
python main.py --config config.yaml --no-zmq
```

Data collection with two RealSense cameras (records commanded leader joints, actual Franka joints, MP4 videos, optionally depth):
```bash
python main_collect.py --config config.yaml --server-ip 172.16.0.2 --save-dir ./data
# In-session keys: r=start recording, s=stop+save, q=quit
```

There is no test suite, linter, or build step — this is a single-process Python control loop.

## Architecture

The code is intentionally flat (no package). Three layers:

1. **`dynamixel_driver.py`** — `DynamixelDriver` wraps `dynamixel-sdk` GroupSyncRead/Write at 4 Mbaud. Servos run in current-control mode (operating mode 0). `set_torque()` converts Nm to mA via per-servo `TORQUE_TO_CURRENT_MAPPING`; new servo models must be added to that table.

2. **`teleop.py`** — `FACTRTeleop` is the controller. Each `control_step()` reads joint state, then sums torques from `joint_limit_barrier` + `null_space_regulation` + (optional) `gravity_compensation` + `friction_compensation` + (optional) `torque_feedback`, and writes via `set_joint_torque`. Inverse dynamics use Pinocchio with the URDF in `urdf/`. The gripper is the last Dynamixel motor, **read-only** (always commanded zero torque); its angle is mapped to a 0–1 ratio used to open/close the Franka gripper.

3. **`main.py` / `main_collect.py`** — entry points. They own the ZMQ side: import `franka_server` (`FrankaClient`, `GripperClient`, `GripperController`), set `JOINT_IMPEDANCE` mode, push gains from `config.yaml`'s `franka.joint_stiffness` / `joint_damping`, then in a 500 Hz loop send `arm_pos + leader_to_franka_offset` as the Franka target. `franka_server` is an external dependency, not in this repo.

## Startup sequence (important)

`FACTRTeleop.__init__` runs three blocking phases that the user physically participates in — do not reorder:

1. `_calibrate_offsets()` — leader arm must be in `arm_teleop.initialization.calibration_joint_pos` at process start. Offsets are picked by sweeping ±20π and matching the configured calibration pose.
2. `_match_start_pos()` — loops at 2 Hz printing per-joint error until the operator moves the leader to `initial_match_joint_pos` (within 0.6 rad total).
3. In `main.py`, a second match loop holds the Franka at its current `q` while the operator moves the leader so `leader_pos + leader_to_franka_offset ≈ franka_q` (also 0.6 rad threshold). This is what prevents the Franka from snapping when the loop starts.

## Configuration notes

- `config.yaml` is the single source of truth. `dynamixel.joint_signs` flips per-joint direction to match the follower convention; the last entry is the gripper.
- `franka.leader_to_franka_offset` is added to leader joint positions before being sent to Franka — this is how the two arms can have different home poses.
- `controller.frequency: 500` requires the latency-timer fix above; below ~200 Hz it can run without it but you'll lose force-feedback fidelity.
- `controller.torque_feedback.enable` consumes `state.tau_ext_hat_filtered` from Franka and applies it back to the leader (Eq. 1 of the paper).
