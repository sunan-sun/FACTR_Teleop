#!/usr/bin/env python3
"""Run a Predicate Perception diffusion policy on a Franka + D455.

Standalone from teleop. Pipeline:
  1. Connect to policy HTTP service (see client.py) and franka_server.
  2. Load reference keypoints (pre-computed on the server side).
  3. Grab first RGB+depth frame, call start_episode().
  4. Loop: frame -> step() -> execute a chunk of the returned action on Franka.

Assumptions (verify with --dry-run + --print-config first):
  * Server /step returns action shaped (n_action_steps, action_dim).
  * action_dim == 7 -> joint positions only; == 8 -> joints + gripper in [0, 1].
  * Policy expects joint_positions (not eef_pose); server does FK.
  * D455 color + aligned-depth at the configured resolution.
"""

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import Client

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

try:
    from franka_server import FrankaClient, ControlMode
    from franka_server import GripperClient, GripperController
    HAS_FRANKA_SERVER = True
except ImportError:
    HAS_FRANKA_SERVER = False


class JointStreamer:
    """Continuously re-send the latest joint target to franka_server so its
    impedance controller never starves between policy inference calls."""

    def __init__(self, franka_client, initial_target, rate_hz=100.0):
        self.client = franka_client
        self._target = np.asarray(initial_target, dtype=float).copy()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._period = 1.0 / rate_hz
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def set_target(self, q):
        with self._lock:
            self._target = np.asarray(q, dtype=float).copy()

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                t = self._target.copy()
            try:
                self.client.send_joint_position(t, blocking=False)
            except Exception as e:
                print(f"[streamer] send error: {e}")
            time.sleep(self._period)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class AlignedCamera:
    """D455 color + depth aligned to color frame."""

    def __init__(self, serial, width, height, fps):
        if rs is None:
            raise RuntimeError("pyrealsense2 not installed")
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)

        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self.intrinsics = [intr.fx, intr.fy, intr.ppx, intr.ppy]

        # Warm up (auto-exposure settles).
        for _ in range(30):
            self.pipeline.wait_for_frames()

    def grab(self):
        frames = self.align.process(self.pipeline.wait_for_frames())
        color = np.asanyarray(frames.get_color_frame().get_data())  # bgr uint8
        depth = np.asanyarray(frames.get_depth_frame().get_data())  # uint16, mm
        return color, depth

    def stop(self):
        self.pipeline.stop()


def encode_rgb_jpeg(bgr, quality=90):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def encode_depth_png(depth_u16):
    ok, buf = cv2.imencode(".png", depth_u16)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def run(args):
    # --- Policy service ---
    policy = Client(args.service_url)
    if not policy.health():
        raise SystemExit(f"Policy service unreachable at {args.service_url}")
    cfg = policy.config()
    print(f"[policy] service config: {cfg}")
    if args.print_config:
        return

    if args.ref_dir:
        policy.load_reference(args.ref_dir)
        print(f"[policy] loaded references from {args.ref_dir}")
    else:
        print("[policy] no --ref-dir given; assuming server has references pre-loaded")

    # --- Camera ---
    cam = AlignedCamera(args.camera_serial, args.width, args.height, args.fps)
    print(f"[cam] intrinsics (fx, fy, cx, cy) = {[round(v, 3) for v in cam.intrinsics]}")

    # --- Franka ---
    franka = None
    streamer = None
    gripper_client = None
    gripper_ctrl = None
    if not args.dry_run:
        if not HAS_FRANKA_SERVER:
            raise SystemExit("franka_server not installed; rerun with --dry-run or install it")
        franka = FrankaClient(server_ip=args.server_ip)
        franka.start()
        if not franka.wait_for_state(timeout=10.0):
            raise SystemExit("No state received from franka_server")
        franka.set_control_mode(ControlMode.JOINT_IMPEDANCE)
        franka.set_gains(
            joint_stiffness=args.joint_stiffness,
            joint_damping=args.joint_damping,
        )
        initial_q = np.asarray(franka.latest_state.q, dtype=float)
        print(f"[franka] connected; initial q = {np.round(initial_q, 3)}")
        streamer = JointStreamer(franka, initial_q, rate_hz=args.stream_hz)
        streamer.start()
        print(f"[streamer] holding current q at {args.stream_hz} Hz")

        if args.use_gripper:
            gripper_client = GripperClient(server_ip=args.server_ip, timeout=10.0)
            gripper_client.connect()
            gripper_client.update_state()
            gripper_ctrl = GripperController(
                gripper_client,
                min_width=args.gripper_min_width,
                max_width=args.gripper_max_width,
                speed=args.gripper_speed,
                grasp_force=args.gripper_grasp_force,
            )
            gripper_ctrl.start()
            print("[gripper] controller started")

    def current_joints():
        if franka is None:
            return [0.0] * 7
        return list(franka.latest_state.q)

    # --- Episode init ---
    bgr, depth = cam.grab()
    start_q = current_joints()
    start = policy.start_episode(
        image=encode_rgb_jpeg(bgr),
        depth=encode_depth_png(depth),
        intrinsics=cam.intrinsics,
        joint_positions=start_q,
        category=args.category,
    )
    print(f"[policy] start_episode ok: keys={list(start.keys())}")

    # --- Control loop (async inference) ---
    # Pattern: while executing chunk N, a background thread computes chunk N+1.
    # The streamer keeps re-sending the last target during any remaining gap.
    period = 1.0 / args.control_hz if args.control_hz > 0 else 0.0
    step_idx = 0
    print(f"[run] starting control loop @ {args.control_hz} Hz, horizon={args.action_horizon} (async inference)")

    def submit_step(executor):
        """Grab a fresh frame + joints and launch a background /step call."""
        bgr_, depth_ = cam.grab()
        joints_ = current_joints()
        img_bytes = encode_rgb_jpeg(bgr_)
        depth_bytes = encode_depth_png(depth_)
        return executor.submit(
            policy.step,
            image=img_bytes,
            depth=depth_bytes,
            joint_positions=joints_,
        )

    def play_chunk(action_chunk):
        """Push a chunk's actions into the streamer, dwelling `period` on each."""
        if action_chunk.ndim != 2:
            raise RuntimeError(f"unexpected action shape {action_chunk.shape}")
        n_exec = min(args.action_horizon, action_chunk.shape[0])
        action_dim = action_chunk.shape[1]
        for a in action_chunk[:n_exec]:
            if action_dim == 7:
                q_target = a
                grip_cmd = None
            elif action_dim == 8:
                q_target = a[:7]
                grip_cmd = float(a[7])
            else:
                raise RuntimeError(f"unsupported action_dim={action_dim}; edit run_policy.py")
            if streamer is not None:
                streamer.set_target(q_target)
            if gripper_ctrl is not None and grip_cmd is not None:
                # Policy convention (matches teleop): low g = close, high g = open.
                gripper_ctrl.set_state(grip_cmd < 0.5)
            if period:
                time.sleep(period)
        return n_exec

    executor = ThreadPoolExecutor(max_workers=1)
    pending = None
    try:
        # Seed: one sync step so we have a chunk to execute while the next one is inferred.
        t_seed = time.time()
        bgr, depth = cam.grab()
        seed = policy.step(
            image=encode_rgb_jpeg(bgr),
            depth=encode_depth_png(depth),
            joint_positions=current_joints(),
        )
        current_chunk = np.asarray(seed["action"])
        print(f"[run] seed chunk ready in {1000*(time.time()-t_seed):.0f}ms")

        while step_idx < args.max_steps or args.max_steps <= 0:
            t0 = time.time()
            pending = submit_step(executor)
            t_submit = time.time() - t0
            n_exec = play_chunk(current_chunk)
            t_play = time.time() - t0 - t_submit
            next_result = pending.result()
            t_wait = time.time() - t0 - t_submit - t_play
            pending = None
            infer_ms = next_result.get("inference_ms")
            current_chunk = np.asarray(next_result["action"])

            step_idx += 1
            if step_idx % args.log_every == 0 or args.dry_run:
                q_str = " ".join(f"{v:+.2f}" for v in current_chunk[0][:7])
                grip_str = f" g=[{current_chunk[0][7]:+.2f} {current_chunk[-1][7]:+.2f}]" if current_chunk.shape[1] >= 8 else ""
                print(f"[step {step_idx:4d}] infer={infer_ms}ms cycle={time.time()-t0:.2f}s q0=[{q_str}]{grip_str}")
    except KeyboardInterrupt:
        print("\n[run] interrupted")
    finally:
        if pending is not None:
            try:
                pending.result(timeout=2.0)
            except Exception:
                pass
        executor.shutdown(wait=False)
        if streamer is not None:
            streamer.stop()
        if gripper_ctrl is not None:
            gripper_ctrl.stop()
        if gripper_client is not None:
            try:
                gripper_client.disconnect()
            except Exception:
                pass
        if franka is not None:
            franka.set_control_mode(ControlMode.IDLE)
            franka.stop()
        cam.stop()
        try:
            policy.reset()
        except Exception:
            pass
        print("[run] shutdown complete")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--service-url", default="http://localhost:8500")
    p.add_argument("--server-ip", default="localhost")
    p.add_argument("--ref-dir", default=None,
                   help="Path on policy server with ref_points.npy. Omit if server already has refs loaded.")
    p.add_argument("--category", default=None, help="CleanDIFT category prompt")

    p.add_argument("--camera-serial", default="053422251545")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)

    p.add_argument("--action-horizon", type=int, default=8,
                   help="How many actions from each chunk to execute before re-querying")
    p.add_argument("--control-hz", type=float, default=20.0,
                   help="Rate at which individual actions from a chunk are advanced; 0 = as fast as possible")
    p.add_argument("--stream-hz", type=float, default=100.0,
                   help="Background rate at which the latest target is re-sent to franka_server")
    p.add_argument("--max-steps", type=int, default=0, help="0 = unlimited")
    p.add_argument("--log-every", type=int, default=5, help="Log every N steps (set 1 for every step)")

    p.add_argument("--joint-stiffness", type=float, nargs=7,
                   default=[60, 60, 60, 60, 30, 10, 10])
    p.add_argument("--joint-damping", type=float, nargs=7,
                   default=[15, 15, 15, 15, 8, 5, 3])

    p.add_argument("--use-gripper", action="store_true")
    p.add_argument("--gripper-min-width", type=float, default=0.0)
    p.add_argument("--gripper-max-width", type=float, default=0.08)
    p.add_argument("--gripper-speed", type=float, default=0.1)
    p.add_argument("--gripper-grasp-force", type=float, default=40.0)

    p.add_argument("--dry-run", action="store_true",
                   help="Skip franka_server; still runs camera + policy for shape/timing sanity check")
    p.add_argument("--print-config", action="store_true",
                   help="Print policy service config and exit")

    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
