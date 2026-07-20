#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# FACTR Teleop - Data Collection Script
# Based on FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# ---------------------------------------------------------------------------

"""
Data Collection for FACTR Teleop with ZMQ Communication to FrankaServer

Collects:
- Commanded joint states (from leader arm)
- Actual joint states (from Franka)
- RGB images from two RealSense cameras (wrist and external)

Saves:
- RGB videos as MP4 files
- Joint data in HDF5 format

Usage:
    python main_collect.py --config config.yaml --server-ip 172.16.0.2 --save-dir ./data
    
Controls:
    Press 'r' to start recording
    Press 's' to stop recording and save
    Press 'q' to quit
"""

import argparse
import time
import yaml
import numpy as np
import h5py
import cv2
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from collections import deque

try:
    import pyrealsense2 as rs
    HAS_REALSENSE = True
except ImportError:
    HAS_REALSENSE = False
    print("[Warning] pyrealsense2 not installed. Install with: pip install pyrealsense2")

from teleop import FACTRTeleop

# Try to import franka_server client
try:
    from franka_server import FrankaClient, ControlMode
    from franka_server import GripperClient, GripperController
    HAS_FRANKA_SERVER = True
except ImportError:
    HAS_FRANKA_SERVER = False
    print("[Warning] franka_server not installed. Install with: pip install franka_server")


class RealSenseCamera:
    """RealSense camera wrapper for RGB capture."""
    
    def __init__(self, serial_number=None, width=640, height=480, fps=30, name="camera"):
        self.serial_number = serial_number
        self.width = width
        self.height = height
        self.fps = fps
        self.name = name
        self.pipeline = None
        
    def start(self):
        """Initialize and start the RealSense pipeline."""
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        if self.serial_number:
            config.enable_device(self.serial_number)
        
        # Enable color and depth streams
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        
        # Start streaming
        profile = self.pipeline.start(config)
        
        # Get device info
        device = profile.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        print(f"[{self.name}] Started RealSense camera: {serial}")
        
        # Warm up
        print(f"[{self.name}] Warming up camera...")
        for _ in range(30):
            self.pipeline.wait_for_frames()
            
        return self
    
    def get_frames(self):
        """Get RGB frame."""
        frames = self.pipeline.wait_for_frames()
        
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        
        if not color_frame:
            return None, None
        
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data()) if depth_frame else None
        
        return color_image, depth_image
    
    def stop(self):
        """Stop the RealSense pipeline."""
        if self.pipeline:
            self.pipeline.stop()
            print(f"[{self.name}] Stopped RealSense camera")


class DataCollector:
    """Data collector for FACTR teleop demonstrations."""
    
    def __init__(self, save_dir, camera_width=640, camera_height=480, camera_fps=30,
                 wrist_camera_serial=None, external_camera_serial=None, record_depth=False):
        self.save_dir = save_dir
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.wrist_camera_serial = wrist_camera_serial
        self.external_camera_serial = external_camera_serial
        self.record_depth = record_depth
        
        # Recording state
        self.is_recording = False
        self.recording_id = 0
        
        # Data buffers
        self.timestamps = []
        self.commanded_joint_positions = []
        self.commanded_gripper_positions = []
        self.actual_joint_positions = []
        self.actual_joint_velocities = []
        self.actual_gripper_widths = []
        
        # Video writers
        self.wrist_video_writer = None
        self.external_video_writer = None
        self.wrist_frames = []
        self.external_frames = []
        
        # Depth data buffers
        self.wrist_depth_frames = []
        self.external_depth_frames = []
        
        # Cameras
        self.wrist_camera = None
        self.external_camera = None
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Keyboard state
        self.key_pressed = None
        self.running = True
        
        # Background save thread pool
        self._save_executor = ThreadPoolExecutor(max_workers=2)
        self._save_futures = []
        
    def setup_cameras(self):
        """Initialize RealSense cameras."""
        if not HAS_REALSENSE:
            print("[DataCollector] RealSense not available, skipping camera setup")
            return
        
        # Get available devices
        ctx = rs.context()
        devices = ctx.query_devices()
        
        if len(devices) == 0:
            print("[DataCollector] No RealSense cameras found!")
            return
        
        print(f"[DataCollector] Found {len(devices)} RealSense camera(s)")
        for i, dev in enumerate(devices):
            serial = dev.get_info(rs.camera_info.serial_number)
            name = dev.get_info(rs.camera_info.name)
            print(f"  [{i}] {name} - Serial: {serial}")
        
        # Setup cameras based on available devices.
        # Empty / None serial = skip that camera. Non-empty but missing = error.
        serials = [dev.get_info(rs.camera_info.serial_number) for dev in devices]

        if self.wrist_camera_serial:
            if self.wrist_camera_serial not in serials:
                raise RuntimeError(f"[DataCollector] Wrist camera serial '{self.wrist_camera_serial}' not found! Available: {serials}")
            self.wrist_camera = RealSenseCamera(
                serial_number=self.wrist_camera_serial,
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps,
                name="wrist_camera"
            ).start()
        else:
            print("[DataCollector] Wrist camera disabled (empty serial)")

        if self.external_camera_serial:
            if self.external_camera_serial not in serials:
                raise RuntimeError(f"[DataCollector] External camera serial '{self.external_camera_serial}' not found! Available: {serials}")
            self.external_camera = RealSenseCamera(
                serial_number=self.external_camera_serial,
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps,
                name="external_camera"
            ).start()
        else:
            print("[DataCollector] External camera disabled (empty serial)")
            
    def start_recording(self):
        """Start a new recording session."""
        if self.is_recording:
            print("[DataCollector] Already recording!")
            return
        
        self.is_recording = True
        self.recording_id += 1
        
        # Reset buffers
        self.timestamps = []
        self.commanded_joint_positions = []
        self.commanded_gripper_positions = []
        self.actual_joint_positions = []
        self.actual_joint_velocities = []
        self.actual_gripper_widths = []
        self.wrist_frames = []
        self.external_frames = []
        self.wrist_depth_frames = []
        self.external_depth_frames = []
        
        depth_str = " (with depth)" if self.record_depth else ""
        print(f"\n[DataCollector] *** RECORDING STARTED (Episode {self.recording_id}){depth_str} ***")
        
    def stop_recording(self):
        """Stop recording and save data in background."""
        if not self.is_recording:
            print("[DataCollector] Not recording!")
            return
        
        self.is_recording = False
        print(f"\n[DataCollector] *** RECORDING STOPPED - Saving in background... ***")
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        episode_name = f"episode_{self.recording_id:04d}_{timestamp}"
        episode_dir = os.path.join(self.save_dir, episode_name)
        os.makedirs(episode_dir, exist_ok=True)
        
        # Copy data for background saving (so buffers can be reused immediately)
        save_data = {
            'recording_id': self.recording_id,
            'timestamps': list(self.timestamps),
            'commanded_joint_positions': [p.copy() for p in self.commanded_joint_positions],
            'commanded_gripper_positions': list(self.commanded_gripper_positions),
            'actual_joint_positions': [p.copy() for p in self.actual_joint_positions],
            'actual_joint_velocities': [v.copy() for v in self.actual_joint_velocities],
            'actual_gripper_widths': list(self.actual_gripper_widths),
            'wrist_frames': [f.copy() for f in self.wrist_frames],
            'external_frames': [f.copy() for f in self.external_frames],
            'wrist_depth_frames': [f.copy() for f in self.wrist_depth_frames] if self.record_depth else [],
            'external_depth_frames': [f.copy() for f in self.external_depth_frames] if self.record_depth else [],
            'record_depth': self.record_depth,
            'camera_fps': self.camera_fps,
        }
        
        # Submit save task to background thread
        future = self._save_executor.submit(
            self._save_episode_data, episode_dir, episode_name, save_data
        )
        self._save_futures.append(future)
        
        # Clean up completed futures
        self._save_futures = [f for f in self._save_futures if not f.done()]
        
        print(f"[DataCollector] Episode queued for saving. You can continue recording.")
    
    def _save_episode_data(self, episode_dir, episode_name, data):
        """Save all episode data (runs in background thread)."""
        try:
            # Save joint data to HDF5
            self._save_joint_data(episode_dir, episode_name, data)
            
            # Save videos
            self._save_videos(episode_dir, episode_name, data)
            
            # Save depth data
            if data['record_depth']:
                self._save_depth_data(episode_dir, episode_name, data)
            
            print(f"\n[DataCollector] ✓ Saved episode to: {episode_dir}")
        except Exception as e:
            print(f"\n[DataCollector] ✗ Error saving episode: {e}")
        
    def _save_joint_data(self, episode_dir, episode_name, data):
        """Save joint data to HDF5 file."""
        h5_path = os.path.join(episode_dir, f"{episode_name}.h5")
        
        with h5py.File(h5_path, 'w') as f:
            # Metadata
            f.attrs['episode_id'] = data['recording_id']
            f.attrs['timestamp'] = datetime.now().isoformat()
            f.attrs['num_frames'] = len(data['timestamps'])
            
            # Time
            f.create_dataset('timestamps', data=np.array(data['timestamps']))
            
            # Commanded (leader arm) data
            commanded_grp = f.create_group('commanded')
            commanded_grp.create_dataset('joint_positions', 
                                         data=np.array(data['commanded_joint_positions']))
            commanded_grp.create_dataset('gripper_positions',
                                         data=np.array(data['commanded_gripper_positions']))
            
            # Actual (Franka) data
            actual_grp = f.create_group('actual')
            actual_grp.create_dataset('joint_positions',
                                      data=np.array(data['actual_joint_positions']))
            actual_grp.create_dataset('joint_velocities',
                                      data=np.array(data['actual_joint_velocities']))
            actual_grp.create_dataset('gripper_widths',
                                      data=np.array(data['actual_gripper_widths']))
        
        print(f"[DataCollector] Saved joint data: {h5_path}")
        print(f"  - {len(data['timestamps'])} frames")
        print(f"  - Commanded joints shape: {np.array(data['commanded_joint_positions']).shape}")
        print(f"  - Actual joints shape: {np.array(data['actual_joint_positions']).shape}")
        
    def _save_videos(self, episode_dir, episode_name, data):
        """Save camera frames as MP4 videos."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        wrist_frames = data['wrist_frames']
        external_frames = data['external_frames']
        camera_fps = data['camera_fps']
        
        # Save wrist camera video
        if len(wrist_frames) > 0:
            wrist_path = os.path.join(episode_dir, f"{episode_name}_wrist.mp4")
            height, width = wrist_frames[0].shape[:2]
            writer = cv2.VideoWriter(wrist_path, fourcc, camera_fps, (width, height))
            for frame in wrist_frames:
                writer.write(frame)
            writer.release()
            print(f"[DataCollector] Saved wrist video: {wrist_path} ({len(wrist_frames)} frames)")
        
        # Save external camera video
        if len(external_frames) > 0:
            external_path = os.path.join(episode_dir, f"{episode_name}_external.mp4")
            height, width = external_frames[0].shape[:2]
            writer = cv2.VideoWriter(external_path, fourcc, camera_fps, (width, height))
            for frame in external_frames:
                writer.write(frame)
            writer.release()
            print(f"[DataCollector] Saved external video: {external_path} ({len(external_frames)} frames)")
    
    def _save_depth_data(self, episode_dir, episode_name, data):
        """Save depth frames to HDF5 file (16-bit depth images)."""
        h5_path = os.path.join(episode_dir, f"{episode_name}_depth.h5")
        wrist_depth_frames = data['wrist_depth_frames']
        external_depth_frames = data['external_depth_frames']
        
        with h5py.File(h5_path, 'w') as f:
            # Metadata
            f.attrs['episode_id'] = data['recording_id']
            f.attrs['timestamp'] = datetime.now().isoformat()
            f.attrs['depth_scale'] = 0.001  # RealSense default: 1mm per unit
            
            # Save wrist camera depth
            if len(wrist_depth_frames) > 0:
                wrist_depth_array = np.array(wrist_depth_frames, dtype=np.uint16)
                f.create_dataset('wrist_depth', data=wrist_depth_array,
                                 compression='gzip', compression_opts=4)
                print(f"[DataCollector] Saved wrist depth: {wrist_depth_array.shape}")
            
            # Save external camera depth
            if len(external_depth_frames) > 0:
                external_depth_array = np.array(external_depth_frames, dtype=np.uint16)
                f.create_dataset('external_depth', data=external_depth_array,
                                 compression='gzip', compression_opts=4)
                print(f"[DataCollector] Saved external depth: {external_depth_array.shape}")
        
        print(f"[DataCollector] Saved depth data: {h5_path}")
    
    def record_step(self, timestamp, commanded_joints, commanded_gripper,
                    actual_joints, actual_velocities, gripper_width):
        """Record one timestep of data."""
        if not self.is_recording:
            return
        
        self.timestamps.append(timestamp)
        self.commanded_joint_positions.append(commanded_joints.copy())
        self.commanded_gripper_positions.append(commanded_gripper)
        self.actual_joint_positions.append(actual_joints.copy())
        self.actual_joint_velocities.append(actual_velocities.copy())
        self.actual_gripper_widths.append(gripper_width)
        
        # Capture camera frames
        if self.wrist_camera:
            rgb, depth = self.wrist_camera.get_frames()
            if rgb is not None:
                self.wrist_frames.append(rgb.copy())
            if self.record_depth and depth is not None:
                self.wrist_depth_frames.append(depth.copy())
        
        if self.external_camera:
            rgb, depth = self.external_camera.get_frames()
            if rgb is not None:
                self.external_frames.append(rgb.copy())
            if self.record_depth and depth is not None:
                self.external_depth_frames.append(depth.copy())
    
    def cleanup(self):
        """Clean up resources."""
        # Wait for any pending saves to complete
        if self._save_futures:
            pending = [f for f in self._save_futures if not f.done()]
            if pending:
                print(f"[DataCollector] Waiting for {len(pending)} background save(s) to complete...")
                for future in pending:
                    try:
                        future.result(timeout=60)  # Wait up to 60 seconds per save
                    except Exception as e:
                        print(f"[DataCollector] Error in background save: {e}")
        
        # Shutdown thread pool
        self._save_executor.shutdown(wait=True)
        
        if self.wrist_camera:
            self.wrist_camera.stop()
        if self.external_camera:
            self.external_camera.stop()


def keyboard_listener(collector):
    """Listen for keyboard input in a separate thread."""
    import sys
    import tty
    import termios
    
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    
    try:
        tty.setcbreak(fd)
        while collector.running:
            if sys.stdin in select.select([sys.stdin], [], [], 0.1)[0]:
                key = sys.stdin.read(1)
                collector.key_pressed = key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def run_collection_with_franka(teleop, config, server_ip: str, collector: DataCollector):
    """Run data collection with ZMQ communication to FrankaServer."""
    if not HAS_FRANKA_SERVER:
        print("[ERROR] franka_server package not installed!")
        return
    
    import select
    import sys
    import tty
    import termios
    
    # Setup cameras
    collector.setup_cameras()
    
    # Connect to FrankaServer
    print(f"[{teleop.name}] Connecting to FrankaServer at {server_ip}...")
    client = FrankaClient(server_ip=server_ip)
    client.start()
    
    # Wait for state from Franka
    print(f"[{teleop.name}] Waiting for Franka state...")
    if not client.wait_for_state(timeout=10.0):
        print(f"[{teleop.name}] ERROR: No state received from Franka server!")
        client.stop()
        return
    
    state = client.latest_state
    franka_q = np.array(state.q)
    print(f"[{teleop.name}] Franka connected! Current Franka q: {np.round(franka_q, 3)}")
    
    # Set control mode to joint impedance
    print(f"[{teleop.name}] Setting control mode to JOINT_IMPEDANCE...")
    client.set_control_mode(ControlMode.JOINT_IMPEDANCE)
    
    # Set impedance gains
    franka_config = config.get("franka", {})
    joint_stiffness = franka_config.get("joint_stiffness", [80, 80, 80, 80, 40, 20, 10])
    joint_damping = franka_config.get("joint_damping", [15, 15, 15, 15, 8, 5, 3])
    print(f"[{teleop.name}] Setting impedance gains: stiffness={joint_stiffness}")
    client.set_gains(
        joint_stiffness=joint_stiffness,
        joint_damping=joint_damping,
    )
    
    # Offsets between leader arm and Franka
    leader_to_franka_offset = np.array(franka_config.get("leader_to_franka_offset", 
                                                          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    print(f"[{teleop.name}] Leader-to-Franka offset: {leader_to_franka_offset}")
    
    # Connect to gripper server
    gripper_client = None
    gripper_controller = None
    gripper_config = config.get("gripper", {})
    enable_gripper = gripper_config.get("enable", True)
    
    if enable_gripper:
        print(f"[{teleop.name}] Connecting to GripperServer at {server_ip}...")
        try:
            gripper_client = GripperClient(server_ip=server_ip, timeout=10.0)
            gripper_client.connect()
            gripper_client.update_state()
            print(f"[{teleop.name}] Gripper connected! Width: {gripper_client.width:.4f}m")
            
            if gripper_config.get("homing_on_start", False):
                print(f"[{teleop.name}] Performing gripper homing...")
                gripper_client.homing()
            
            gripper_controller = GripperController(
                gripper_client,
                min_width=gripper_config.get("min_width", 0.0),
                max_width=gripper_config.get("max_width", 0.08),
                speed=gripper_config.get("speed", 0.1),
                grasp_force=gripper_config.get("grasp_force", 40.0),
            )
            gripper_controller.start()
            print(f"[{teleop.name}] Gripper controller started.")
            
        except Exception as e:
            print(f"[{teleop.name}] WARNING: Failed to connect to gripper: {e}")
            gripper_client = None
            gripper_controller = None
    
    # Wait for leader arm to match Franka position
    print(f"[{teleop.name}] Holding Franka at current position...")
    print(f"[{teleop.name}] Please move the leader arm to match Franka position.")
    
    while True:
        client.send_joint_position(franka_q, blocking=False)
        leader_pos, _, _, _ = teleop.get_joint_states()
        franka_target = leader_pos + leader_to_franka_offset
        position_error = np.linalg.norm(franka_target - franka_q)
        
        if position_error < 0.6:
            print(f"\n[{teleop.name}] Leader arm matched! Starting teleoperation...")
            break
        
        per_joint_error = franka_target - franka_q
        error_str = ", ".join([f"J{i+1}:{e:+.2f}" for i, e in enumerate(per_joint_error)])
        print(f"\r[{teleop.name}] Match leader to Franka. Error: {position_error:.2f} rad | {error_str}   ", 
              end="", flush=True)
        time.sleep(0.02)
    
    print(f"\n[{teleop.name}] === DATA COLLECTION MODE ===")
    print(f"[{teleop.name}] Controls:")
    print(f"[{teleop.name}]   Press 'r' to START recording")
    print(f"[{teleop.name}]   Press 's' to STOP recording and save")
    print(f"[{teleop.name}]   Press 'd' to DISCARD/forfeit the current episode")
    print(f"[{teleop.name}]   Press 'q' to QUIT")
    print(f"[{teleop.name}] =============================\n")

    # Setup non-blocking keyboard input
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    print_counter = 0
    start_time_global = time.time()

    try:
        while True:
            start_time = time.time()

            # Check for keyboard input (non-blocking)
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1).lower()
                if key == 'r':
                    collector.start_recording()
                elif key == 's':
                    collector.stop_recording()
                elif key == 'd':
                    if hasattr(collector, 'discard_recording'):
                        collector.discard_recording()
                    else:
                        print("\n[discard] not supported for this output format")
                elif key == 'q':
                    print(f"\n[{teleop.name}] Quitting...")
                    break
            
            # Get external torque from Franka for force feedback
            if teleop.enable_torque_feedback:
                state = client.latest_state
                if state is not None and hasattr(state, 'tau_ext_hat_filtered'):
                    tau_ext = np.array(state.tau_ext_hat_filtered)
                    if len(tau_ext) >= teleop.num_arm_joints:
                        teleop.external_torque = tau_ext[:teleop.num_arm_joints]
            
            # Run control step (gets commanded positions from leader arm)
            arm_pos, arm_vel, gripper_pos, gripper_vel = teleop.control_step()
            
            # Apply offset and send joint position command to Franka
            franka_target = arm_pos + leader_to_franka_offset
            client.send_joint_position(franka_target, blocking=False)
            
            # Update gripper
            if gripper_controller is not None:
                gripper_ratio = np.clip(gripper_pos / teleop.gripper_limit_max, 0.0, 1.0)
                gripper_controller.set_state(gripper_ratio < 0.5)
            
            # Get actual Franka state
            state = client.latest_state
            actual_q = np.array(state.q) if state else franka_target
            actual_dq = np.array(state.dq) if state else np.zeros(7)
            
            # Update gripper state and get actual width
            if gripper_client:
                gripper_client.update_state()
                actual_gripper_width = gripper_client.width
            else:
                actual_gripper_width = 0.0
            
            # Record data if recording
            timestamp = time.time() - start_time_global
            collector.record_step(
                timestamp=timestamp,
                commanded_joints=franka_target,  # commanded = leader + offset
                commanded_gripper=gripper_pos,
                actual_joints=actual_q,
                actual_velocities=actual_dq,
                gripper_width=actual_gripper_width
            )
            
            # Print status
            print_counter += 1
            if print_counter >= 50:
                rec_status = "🔴 REC" if collector.is_recording else "⏸️  IDLE"
                frames = len(collector.timestamps) if collector.is_recording else 0
                joint_str = " ".join([f"J{i+1}:{p:+.3f}" for i, p in enumerate(arm_pos)])
                print(f"\r[{rec_status}] Frames: {frames:5d} | {joint_str} Command G:{gripper_pos:+.3f} Actual G:{actual_gripper_width:+.3f}   ", 
                      end="", flush=True)
                print_counter = 0
            
            # Maintain control frequency
            elapsed = time.time() - start_time
            if elapsed < teleop.dt:
                time.sleep(teleop.dt - elapsed)
                
    except KeyboardInterrupt:
        print(f"\n[{teleop.name}] Interrupted...")
    finally:
        # Restore terminal settings
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        
        # Save any ongoing recording
        if collector.is_recording:
            print(f"\n[{teleop.name}] Saving ongoing recording...")
            collector.stop_recording()
        
        # Cleanup
        if gripper_controller is not None:
            print(f"[{teleop.name}] Stopping gripper controller...")
            gripper_controller.stop()
        
        print(f"[{teleop.name}] Setting control mode to IDLE...")
        client.set_control_mode(ControlMode.IDLE)
        
        if gripper_client is not None:
            print(f"[{teleop.name}] Disconnecting gripper...")
            try:
                gripper_client.disconnect()
            except:
                pass
        
        collector.cleanup()
        teleop.shutdown()
        client.stop()


def run_collection_standalone(teleop, collector: DataCollector):
    """Run data collection in standalone mode (no Franka)."""
    import select
    import sys
    import tty
    import termios
    
    # Setup cameras
    collector.setup_cameras()
    
    print(f"\n[{teleop.name}] === DATA COLLECTION MODE (Standalone) ===")
    print(f"[{teleop.name}] Controls:")
    print(f"[{teleop.name}]   Press 'r' to START recording")
    print(f"[{teleop.name}]   Press 's' to STOP recording and save")
    print(f"[{teleop.name}]   Press 'd' to DISCARD/forfeit the current episode")
    print(f"[{teleop.name}]   Press 'q' to QUIT")
    print(f"[{teleop.name}] ==========================================\n")
    
    # Setup non-blocking keyboard input
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    
    print_counter = 0
    start_time_global = time.time()
    
    try:
        while True:
            start_time = time.time()
            
            # Check for keyboard input (non-blocking)
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1).lower()
                if key == 'r':
                    collector.start_recording()
                elif key == 's':
                    collector.stop_recording()
                elif key == 'd':
                    if hasattr(collector, 'discard_recording'):
                        collector.discard_recording()
                    else:
                        print("\n[discard] not supported for this output format")
                elif key == 'q':
                    print(f"\n[{teleop.name}] Quitting...")
                    break
            
            # Run control step
            arm_pos, arm_vel, gripper_pos, gripper_vel = teleop.control_step()
            
            # Record data if recording (in standalone, commanded = actual)
            timestamp = time.time() - start_time_global
            collector.record_step(
                timestamp=timestamp,
                commanded_joints=arm_pos,
                commanded_gripper=gripper_pos,
                actual_joints=arm_pos,  # Same as commanded in standalone
                actual_velocities=arm_vel,
                gripper_width=gripper_pos
            )
            
            # Print status
            print_counter += 1
            if print_counter >= 50:
                rec_status = "🔴 REC" if collector.is_recording else "⏸️  IDLE"
                frames = len(collector.timestamps) if collector.is_recording else 0
                joint_str = " ".join([f"J{i+1}:{p:+.3f}" for i, p in enumerate(arm_pos)])
                print(f"\r[{rec_status}] Frames: {frames:5d} | {joint_str} G:{gripper_pos:+.3f}   ", 
                      end="", flush=True)
                print_counter = 0
            
            # Maintain control frequency
            elapsed = time.time() - start_time
            if elapsed < teleop.dt:
                time.sleep(teleop.dt - elapsed)
                
    except KeyboardInterrupt:
        print(f"\n[{teleop.name}] Interrupted...")
    finally:
        # Restore terminal settings
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        
        # Save any ongoing recording
        if collector.is_recording:
            print(f"\n[{teleop.name}] Saving ongoing recording...")
            collector.stop_recording()
        
        collector.cleanup()
        teleop.shutdown()


def main():
    parser = argparse.ArgumentParser(description="FACTR Teleop Data Collection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--server-ip", type=str, default="localhost", help="FrankaServer IP address")
    parser.add_argument("--no-zmq", action="store_true", help="Run without ZMQ communication (standalone mode)")
    parser.add_argument("--save-dir", type=str, default="./data", help="Directory to save collected data")
    parser.add_argument("--camera-width", type=int, default=640, help="Camera frame width")
    parser.add_argument("--camera-height", type=int, default=480, help="Camera frame height")
    parser.add_argument("--camera-fps", type=int, default=30, help="Camera frame rate")
    parser.add_argument("--wrist-camera-serial", type=str, default="309622300814", 
                        help="Serial number of wrist RealSense camera")
    parser.add_argument("--external-camera-serial", type=str, default="146322071961",
                        help="Serial number of external RealSense camera")
    parser.add_argument("--record-depth", action="store_true",
                        help="Also record depth images from cameras (saved to HDF5)")
    parser.add_argument("--format", choices=["hdf5", "lerobot"], default="hdf5",
                        help="Output format. 'hdf5' (default) = legacy HDF5+MP4. "
                             "'lerobot' = LeRobotDataset (proprio-only for now).")
    parser.add_argument("--lerobot-repo-id", type=str, default="local/franka_factr_teleop",
                        help="HuggingFace-style repo_id for the LeRobotDataset (local only).")
    parser.add_argument("--record-fps", type=int, default=30,
                        help="Target record rate (Hz) for LeRobot format. "
                             "Control loop runs at controller.frequency in config.yaml.")
    parser.add_argument("--external-camera", type=str, default="",
                        help="External/third-person RealSense camera for the LeRobot path: "
                             "a serial number, or 'auto' to pick the connected RealSense "
                             "that is not the wrist camera. Empty = disabled.")
    parser.add_argument("--task", type=str,
                        default="pick up the cube and place it into the red bowl",
                        help="Language instruction stored with each LeRobot episode "
                             "(the conditioning signal for VLA training).")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize teleop controller
    teleop = FACTRTeleop(args.config)
    
    # Initialize collector
    if args.format == "lerobot":
        from lerobot_writer import LeRobotCollector
        control_fps = config["controller"]["frequency"]
        collector = LeRobotCollector(
            save_dir=args.save_dir,
            repo_id=args.lerobot_repo_id,
            record_fps=args.record_fps,
            control_fps=control_fps,
            gripper_max_width=config.get("gripper", {}).get("max_width", 0.08),
            gripper_actuation_range=config["gripper_teleop"]["actuation_range"],
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            camera_fps=args.camera_fps,
            wrist_camera_serial=args.wrist_camera_serial,
            external_camera=args.external_camera,
            external_camera_serial=args.external_camera_serial,
            task=args.task,
        )
    else:
        collector = DataCollector(
            save_dir=args.save_dir,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            camera_fps=args.camera_fps,
            wrist_camera_serial=args.wrist_camera_serial,
            external_camera_serial=args.external_camera_serial,
            record_depth=args.record_depth
        )
    
    if args.no_zmq:
        # Standalone mode
        run_collection_standalone(teleop, collector)
    else:
        # Connect to FrankaServer
        run_collection_with_franka(teleop, config, args.server_ip, collector)


if __name__ == "__main__":
    main()
