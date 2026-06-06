"""
LeRobot dataset writer for FACTR teleop data collection.

Parallel to DataCollector in main_collect.py — same recording interface
(start_recording / stop_recording / record_step / cleanup), but writes
LeRobotDataset format (parquet under the hood) instead of HDF5+MP4.

Subsamples the 500 Hz control loop down to a target record_fps (default 30).
Action schema: 8 floats — 7 commanded Franka joints + gripper ratio in [0, 1].
Observation schema: 15 floats — 7 q, 7 dq, gripper width (m).

Cameras are not wired up in this milestone (proprio-only). Add image features
to FEATURES once the schema for the camera writer is settled.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


ARM_DOF = 7

STATE_NAMES = (
    [f"q_{i}" for i in range(ARM_DOF)]
    + [f"dq_{i}" for i in range(ARM_DOF)]
    + ["gripper_width"]
)
ACTION_NAMES = [f"q_cmd_{i}" for i in range(ARM_DOF)] + ["gripper_cmd"]

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (len(STATE_NAMES),),
        "names": STATE_NAMES,
    },
    "action": {
        "dtype": "float32",
        "shape": (len(ACTION_NAMES),),
        "names": ACTION_NAMES,
    },
}


class LeRobotCollector:
    """Writes FACTR teleop episodes to a LeRobotDataset on disk.

    Interface mirrors main_collect.DataCollector so main() can pick one or
    the other by --format.
    """

    def __init__(
        self,
        save_dir: str,
        repo_id: str = "local/franka_factr_teleop",
        record_fps: int = 30,
        control_fps: int = 500,
        task: str = "factr teleop",
        gripper_max_width: float = 0.08,
        gripper_actuation_range: float = 0.8,
        # Camera args kept for signature compatibility; not used yet.
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: int = 30,
        wrist_camera_serial: Optional[str] = None,
        external_camera_serial: Optional[str] = None,
        record_depth: bool = False,
    ):
        self.save_dir = Path(save_dir)
        self.repo_id = repo_id
        self.record_fps = record_fps
        self.control_fps = control_fps
        self.task = task
        self.gripper_max_width = gripper_max_width
        self.gripper_actuation_range = gripper_actuation_range

        # 500 / 30 ≈ 17 — record 1 of every `decimation` control steps.
        self.decimation = max(1, round(control_fps / record_fps))

        self.is_recording = False
        self.recording_id = 0
        self._step_in_episode = 0  # counts control steps since start_recording
        self._frames_written = 0

        self.save_dir.mkdir(parents=True, exist_ok=True)

        info_path = self.save_dir / "meta" / "info.json"
        if info_path.exists():
            self.dataset = LeRobotDataset(repo_id=repo_id, root=self.save_dir)
            print(f"[LeRobotCollector] Loaded existing dataset at {self.save_dir} "
                  f"({self.dataset.num_episodes} episodes already)")
        else:
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=record_fps,
                features=FEATURES,
                root=self.save_dir,
                robot_type="franka_panda",
                use_videos=False,
            )
            print(f"[LeRobotCollector] Created new dataset at {self.save_dir}")

    # Signature parity with DataCollector; cameras come later.
    def setup_cameras(self):
        print("[LeRobotCollector] Cameras not yet wired up in LeRobot path; proprio-only.")

    def start_recording(self):
        if self.is_recording:
            print("[LeRobotCollector] Already recording!")
            return
        self.is_recording = True
        self.recording_id += 1
        self._step_in_episode = 0
        self._frames_written = 0
        print(f"\n[LeRobotCollector] *** RECORDING STARTED (Episode {self.recording_id}) ***")

    def stop_recording(self):
        if not self.is_recording:
            print("[LeRobotCollector] Not recording!")
            return
        self.is_recording = False
        if self._frames_written == 0:
            print("[LeRobotCollector] No frames written; discarding empty episode.")
            self.dataset.clear_episode_buffer()
            return
        print(f"\n[LeRobotCollector] *** RECORDING STOPPED — saving {self._frames_written} frames ***")
        self.dataset.save_episode()
        print(f"[LeRobotCollector] Saved episode {self.recording_id} "
              f"(total episodes: {self.dataset.num_episodes})")

    def record_step(
        self,
        timestamp: float,
        commanded_joints: np.ndarray,
        commanded_gripper: float,
        actual_joints: np.ndarray,
        actual_velocities: np.ndarray,
        gripper_width: float,
    ):
        """Called every control-loop tick. Subsamples to record_fps."""
        if not self.is_recording:
            return

        if self._step_in_episode % self.decimation == 0:
            gripper_cmd_ratio = float(
                np.clip(commanded_gripper / self.gripper_actuation_range, 0.0, 1.0)
            )

            state = np.concatenate(
                [
                    np.asarray(actual_joints, dtype=np.float32),
                    np.asarray(actual_velocities, dtype=np.float32),
                    np.array([gripper_width], dtype=np.float32),
                ]
            ).astype(np.float32)

            action = np.concatenate(
                [
                    np.asarray(commanded_joints, dtype=np.float32),
                    np.array([gripper_cmd_ratio], dtype=np.float32),
                ]
            ).astype(np.float32)

            self.dataset.add_frame(
                {"observation.state": state, "action": action},
                task=self.task,
            )
            self._frames_written += 1

        self._step_in_episode += 1

    def cleanup(self):
        # Save anything mid-episode (mirrors DataCollector's safety net).
        if self.is_recording:
            self.stop_recording()
        print(f"[LeRobotCollector] Done. Dataset at {self.save_dir} "
              f"({self.dataset.num_episodes} episodes)")
