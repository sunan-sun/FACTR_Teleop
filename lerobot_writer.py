"""
LeRobot dataset writer for FACTR teleop data collection.

Parallel to DataCollector in main_collect.py — same recording interface
(setup_cameras / start_recording / stop_recording / record_step / cleanup),
but writes LeRobotDataset format (parquet + MP4) instead of HDF5+MP4.

Subsamples the 500 Hz control loop down to a target record_fps (default 30).
Action schema:      8 floats  — 7 commanded Franka joints + gripper ratio in [0, 1].
Observation schema: 15 floats — 7 q, 7 dq, gripper width (m).
Cameras (optional, both RealSense via the SDK):
  - observation.images.wrist     — wrist camera (e.g. D435i).
  - observation.images.external  — third-person camera (e.g. D455).

Cameras are grabbed by background threads so the 500 Hz teleop loop is never
blocked waiting on a ~30 fps video stream; record_step() reads the latest frame.
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


ARM_DOF = 7

# 8-d state matching MolmoAct2 training format: [q(7), gripper_norm]
# gripper_norm = actual_width / max_width  (1.0=open, 0.0=closed)
STATE_NAMES = [f"q_{i}" for i in range(ARM_DOF)] + ["gripper_norm"]
ACTION_NAMES = [f"q_cmd_{i}" for i in range(ARM_DOF)] + ["gripper_norm"]

WRIST_IMAGE_KEY = "observation.images.wrist"
EXTERNAL_IMAGE_KEY = "observation.images.external"


def _connected_serials() -> list:
    import pyrealsense2 as rs

    return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]


def _resolve_wrist_serial(requested: str) -> str:
    """Validate the wrist RealSense serial; fall back to the only connected
    camera if the requested serial isn't found but exactly one is present."""
    serials = _connected_serials()
    if not serials:
        raise RuntimeError("Wrist camera requested but no RealSense camera is connected.")
    if requested in serials:
        return requested
    if len(serials) == 1:
        print(f"[LeRobotCollector] WARNING: requested wrist serial '{requested}' not found; "
              f"using the only connected camera '{serials[0]}'.")
        return serials[0]
    raise RuntimeError(f"Wrist camera serial '{requested}' not found. Connected: {serials}")


def _resolve_external_serial(requested: str, wrist_serial: Optional[str]) -> str:
    """Resolve the external RealSense serial.

    `requested` may be an explicit serial or the literal 'auto', in which case
    the connected RealSense that is not the wrist camera is chosen.
    """
    serials = _connected_serials()
    if not serials:
        raise RuntimeError("External camera requested but no RealSense camera is connected.")
    if requested and requested != "auto":
        if requested in serials:
            return requested
        raise RuntimeError(f"External camera serial '{requested}' not found. Connected: {serials}")
    others = [s for s in serials if s != wrist_serial]
    if len(others) == 1:
        return others[0]
    if not others:
        raise RuntimeError("External camera 'auto': only the wrist camera is connected.")
    raise RuntimeError(f"External camera 'auto' is ambiguous — multiple non-wrist "
                       f"cameras connected: {others}. Pass an explicit serial.")


class _ThreadedCamera:
    """Background RealSense RGB grabber.

    Continuously pulls frames at the camera's native fps on its own thread and
    keeps only the latest one, so the control loop reads without blocking.
    """

    def __init__(self, serial: str, width: int, height: int, fps: int, name: str = "wrist"):
        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps
        self.name = name
        self._pipeline = None
        self._latest: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        # rs.format.rgb8 -> frames are already RGB HxWx3 uint8 (no BGR->RGB needed).
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        self._pipeline.start(cfg)

        for _ in range(30):  # warm up auto-exposure; seed the latest frame
            frames = self._pipeline.wait_for_frames()
            color = frames.get_color_frame()
            if color:
                self._latest = np.asanyarray(color.get_data())

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"cam-{self.name}")
        self._thread.start()
        print(f"[LeRobotCollector] {self.name.capitalize()} camera {self.serial} started "
              f"({self.width}x{self.height} @ {self.fps} fps).")
        return self

    def _loop(self):
        while self._running:
            try:
                frames = self._pipeline.wait_for_frames(2000)
            except RuntimeError:
                continue
            color = frames.get_color_frame()
            if not color:
                continue
            img = np.asanyarray(color.get_data())
            with self._lock:
                self._latest = img

    def get_latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
        print(f"[LeRobotCollector] {self.name.capitalize()} camera {self.serial} stopped.")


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
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: int = 30,
        wrist_camera_serial: Optional[str] = None,
        external_camera: Optional[str] = None,         # RealSense serial / 'auto' / None
        external_camera_serial: Optional[str] = None,  # accepted for parity; not used
        record_depth: bool = False,                    # accepted for parity; not used
    ):
        self.save_dir = Path(save_dir)
        self.repo_id = repo_id
        self.record_fps = record_fps
        self.control_fps = control_fps
        self.task = task
        self.gripper_max_width = gripper_max_width
        self.gripper_actuation_range = gripper_actuation_range

        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps

        # 500 / 30 ≈ 17 — record 1 of every `decimation` control steps.
        self.decimation = max(1, round(control_fps / record_fps))

        # Cameras — both RealSense via the SDK. Serials are resolved now (before
        # create()) so a missing camera fails fast rather than after the dataset
        # directory is written.
        self.use_wrist_camera = bool(wrist_camera_serial)
        self._wrist_serial = None
        if self.use_wrist_camera:
            self._wrist_serial = _resolve_wrist_serial(wrist_camera_serial)

        self.use_external_camera = bool(external_camera)
        self._external_serial = None
        if self.use_external_camera:
            self._external_serial = _resolve_external_serial(external_camera, self._wrist_serial)

        self.wrist_camera: Optional[_ThreadedCamera] = None
        self.external_camera: Optional[_ThreadedCamera] = None
        self._last_wrist_img: Optional[np.ndarray] = None
        self._last_external_img: Optional[np.ndarray] = None

        self.is_recording = False
        self.recording_id = 0
        self._step_in_episode = 0
        self._frames_written = 0

        # DataCollector interface parity (read by main_collect.py).
        self.timestamps = []
        self.running = True
        self.key_pressed = None

        features = self._build_features()
        any_camera = self.use_wrist_camera or self.use_external_camera

        # NB: do not pre-create save_dir — LeRobotDataset.create() (0.5.2)
        # calls mkdir(exist_ok=False) and fails if the directory exists.
        info_path = self.save_dir / "meta" / "info.json"
        tasks_path = self.save_dir / "meta" / "tasks.parquet"
        episodes_dir = self.save_dir / "meta" / "episodes"
        # A resumable dataset needs the episode index (meta/episodes/*.parquet),
        # not just info.json + tasks.parquet. Without it, resume() fails locally
        # and falls back to the HF Hub, producing a confusing 404.
        has_episode_index = episodes_dir.is_dir() and any(episodes_dir.rglob("*.parquet"))
        resumable = info_path.exists() and tasks_path.exists() and has_episode_index

        if info_path.exists() and not resumable:
            # Not resumable (no loadable episode index). Two cases:
            data_dir = self.save_dir / "data"
            has_data = data_dir.is_dir() and any(data_dir.rglob("*.parquet"))
            if has_data:
                # Real frame data but a missing index — preserve it for recovery.
                backup = self.save_dir.with_name(f"{self.save_dir.name}.broken-{int(time.time())}")
                print(f"[LeRobotCollector] {self.save_dir} has data but no episode index; "
                      f"moving it to {backup} and creating fresh.")
                shutil.move(str(self.save_dir), str(backup))
            else:
                # Empty stub from an aborted run (started but no episode saved).
                # Nothing to keep — delete silently rather than littering .broken dirs.
                print(f"[LeRobotCollector] Removing empty dataset stub at {self.save_dir} "
                      f"(no episodes were saved).")
                shutil.rmtree(self.save_dir)

        if resumable:
            # lerobot 0.5.2: the plain LeRobotDataset(...) constructor opens
            # read-only. resume() loads the existing dataset *with* a writer.
            self.dataset = LeRobotDataset.resume(repo_id=repo_id, root=self.save_dir)
            existing = getattr(getattr(self.dataset, "meta", None), "features", {}) or {}
            want = {k for k in features if k.startswith("observation.images.")}
            have = {k for k in existing if k.startswith("observation.images.")}
            if want != have:
                raise RuntimeError(
                    f"Existing dataset at {self.save_dir} has cameras {sorted(have)}, but "
                    f"this run has {sorted(want)}. Use a fresh --save-dir.")
            print(f"[LeRobotCollector] Resumed existing dataset at {self.save_dir} "
                  f"({self.dataset.num_episodes} episodes already)")
        else:
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=record_fps,
                features=features,
                root=self.save_dir,
                robot_type="franka_panda",
                use_videos=any_camera,
                # async PNG writing so camera frames don't stall record_step
                image_writer_threads=4 if any_camera else 0,
            )
            cams = [k.split(".")[-1] for k in features if k.startswith("observation.images.")]
            print(f"[LeRobotCollector] Created new dataset at {self.save_dir} "
                  f"(cameras: {cams or 'none'})")

        # Continue episode numbering from whatever is already on disk.
        self.recording_id = self.dataset.num_episodes

    def _build_features(self) -> dict:
        features = {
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
        image_feature = {
            "dtype": "video",
            "shape": (self.camera_height, self.camera_width, 3),
            "names": ["height", "width", "channels"],
        }
        if self.use_wrist_camera:
            features[WRIST_IMAGE_KEY] = dict(image_feature)
        if self.use_external_camera:
            features[EXTERNAL_IMAGE_KEY] = dict(image_feature)
        return features

    def setup_cameras(self):
        """Open the wrist and/or external RealSense cameras."""
        if not (self.use_wrist_camera or self.use_external_camera):
            print("[LeRobotCollector] No cameras enabled; proprio-only recording.")
            return
        opened = []
        try:
            if self.use_wrist_camera:
                self.wrist_camera = _ThreadedCamera(
                    self._wrist_serial, self.camera_width, self.camera_height,
                    self.camera_fps, name="wrist",
                ).start()
                opened.append(self.wrist_camera)
            if self.use_external_camera:
                self.external_camera = _ThreadedCamera(
                    self._external_serial, self.camera_width, self.camera_height,
                    self.camera_fps, name="external",
                ).start()
                opened.append(self.external_camera)
        except Exception:
            for cam in opened:  # don't leave RealSense pipelines running on a crash
                cam.stop()
            raise

    def start_recording(self):
        if self.is_recording:
            print("[LeRobotCollector] Already recording!")
            return
        self.is_recording = True
        # Truth is the dataset's episode count — robust across discards/resumes.
        self.recording_id = self.dataset.num_episodes + 1
        self._step_in_episode = 0
        self._frames_written = 0
        self.timestamps = []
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

    def discard_recording(self):
        """Abort the current episode without saving it — return to idle.

        Lets the operator drop a bad take without it becoming an episode."""
        if not self.is_recording:
            print("[LeRobotCollector] Not recording!")
            return
        self.is_recording = False
        self.dataset.clear_episode_buffer()
        print(f"\n[LeRobotCollector] *** RECORDING DISCARDED "
              f"({self._frames_written} frames dropped, not saved) ***")
        self._frames_written = 0
        self.timestamps = []

    def _grab(self, camera, last_attr: str) -> Optional[np.ndarray]:
        """Read the latest frame from a threaded camera, falling back to the
        previous frame so per-feature frame counts stay consistent."""
        img = camera.get_latest()
        if img is None:
            img = getattr(self, last_attr)
        else:
            setattr(self, last_attr, img)
        return img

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
            gripper_norm = float(
                np.clip(gripper_width / self.gripper_max_width, 0.0, 1.0)
            )

            # 8-d state: [q(7), gripper_norm]  — matches MolmoAct2 training format
            state = np.concatenate(
                [
                    np.asarray(actual_joints[:ARM_DOF], dtype=np.float32),
                    np.array([gripper_norm], dtype=np.float32),
                ]
            ).astype(np.float32)

            # 8-d action: [q_cmd(7), gripper_norm]
            action = np.concatenate(
                [
                    np.asarray(commanded_joints[:ARM_DOF], dtype=np.float32),
                    np.array([gripper_norm], dtype=np.float32),
                ]
            ).astype(np.float32)

            # lerobot 0.5.2: add_frame(frame) takes no `task=` kwarg —
            # `task` must be a key inside the frame dict.
            frame = {
                "observation.state": state,
                "action": action,
                "task": self.task,
            }

            for enabled, camera, key, last_attr in (
                (self.use_wrist_camera, self.wrist_camera, WRIST_IMAGE_KEY, "_last_wrist_img"),
                (self.use_external_camera, self.external_camera, EXTERNAL_IMAGE_KEY, "_last_external_img"),
            ):
                if not enabled:
                    continue
                if camera is None:
                    raise RuntimeError(
                        f"Camera feature '{key}' is enabled but the camera was not "
                        "opened — setup_cameras() must be called before recording.")
                img = self._grab(camera, last_attr)
                if img is None:
                    # No frame yet (should not happen after warm-up). Skip this
                    # tick so every feature has the same frame count.
                    self._step_in_episode += 1
                    return
                frame[key] = img

            self.dataset.add_frame(frame)
            self._frames_written += 1
            self.timestamps.append(timestamp)

        self._step_in_episode += 1

    def cleanup(self):
        if self.is_recording:
            self.stop_recording()
        if self.wrist_camera is not None:
            self.wrist_camera.stop()
        if self.external_camera is not None:
            self.external_camera.stop()
        # lerobot 0.5.2: finalize() flushes buffered episode metadata and writes
        # parquet footers. Without it, datasets with < metadata_buffer_size (10)
        # episodes are left invalid on disk. Idempotent; no-op on read-only loads.
        finalize = getattr(self.dataset, "finalize", None)
        if callable(finalize):
            finalize()
        print(f"[LeRobotCollector] Done. Dataset at {self.save_dir} "
              f"({self.dataset.num_episodes} episodes)")
