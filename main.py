#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# FACTR Teleop - Main Entry Point
# Based on FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# ---------------------------------------------------------------------------

"""
FACTR Teleop with ZMQ Communication to FrankaServer

Usage:
    python main.py --config config.yaml --server-ip 172.16.0.2
    python main.py --config config.yaml --no-zmq  # Run without ZMQ (standalone mode)
"""

import argparse
import time
import yaml
import numpy as np

from teleop import FACTRTeleop

# Try to import franka_server client
try:
    from franka_server import FrankaClient, ControlMode
    from franka_server import GripperClient, GripperController
    HAS_FRANKA_SERVER = True
except ImportError:
    HAS_FRANKA_SERVER = False
    print("[Warning] franka_server not installed. Install with: pip install franka_server")


def run_with_franka(teleop, config, server_ip: str, blocking_send: bool = False):
    """Run teleop with ZMQ communication to FrankaServer."""
    if not HAS_FRANKA_SERVER:
        print("[ERROR] franka_server package not installed!")
        return
    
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
    
    # Set control mode to joint impedance (compliant, won't fight hard at limits)
    print(f"[{teleop.name}] Setting control mode to JOINT_IMPEDANCE...")
    if not client.set_control_mode(ControlMode.JOINT_IMPEDANCE):
        print(f"[{teleop.name}] ERROR: Franka REJECTED the JOINT_IMPEDANCE mode switch!")
        print(f"[{teleop.name}] The robot will only float in gravity-comp and never follow the leader.")
        print(f"[{teleop.name}] Check the Franka for errors (Desk pendant), unlock joints, and ensure FCI is enabled.")
        client.stop()
        return
    
    # Set lower impedance gains to avoid torque limit violations
    franka_config = config.get("franka", {})
    joint_stiffness = franka_config.get("joint_stiffness", [80, 80, 80, 80, 40, 20, 10])
    joint_damping = franka_config.get("joint_damping", [15, 15, 15, 15, 8, 5, 3])
    print(f"[{teleop.name}] Setting impedance gains: stiffness={joint_stiffness}")
    if not client.set_gains(joint_stiffness=joint_stiffness, joint_damping=joint_damping):
        print(f"[{teleop.name}] WARNING: set_gains was rejected; server defaults will be used.")

    # Diagnostic: verify a command actually round-trips to the server (REQ/REP path).
    # The teleop loop uses the PUB stream, which is fire-and-forget and cannot be ACKed;
    # if this blocking command fails, the server is not accepting joint commands at all.
    if not client.send_joint_position(franka_q, blocking=True):
        print(f"[{teleop.name}] ERROR: server rejected a blocking joint-position command!")
        client.stop()
        return

    # Diagnostic: report what mode the server and the robot are actually in.
    # A backdrivable arm means the server fell back to gravity-comp because either
    # control_mode != JOINT_IMPEDANCE, or libfranka refuses control (robot_mode).
    time.sleep(0.2)
    diag_state = client.latest_state
    robot_mode_names = {0: "Other", 1: "Idle", 2: "Move", 3: "Guiding",
                        4: "Reflex", 5: "UserStopped", 6: "AutomaticErrorRecovery"}
    cm = getattr(diag_state, "control_mode", None)
    rm = getattr(diag_state, "robot_mode", None)
    print(f"[{teleop.name}] Server control_mode={cm} (expect 6 = JOINT_IMPEDANCE), "
          f"robot_mode={rm} ({robot_mode_names.get(rm, '?')})")
    if cm != int(ControlMode.JOINT_IMPEDANCE):
        print(f"[{teleop.name}] >>> control_mode did NOT stick — the server will only gravity-comp.")
    if rm in (3, 4, 5):
        print(f"[{teleop.name}] >>> Robot is in '{robot_mode_names.get(rm)}' — libfranka will NOT "
              f"accept control, so the arm stays backdrivable.")
        print(f"[{teleop.name}] >>> Release the user-stop button / enabling device, clear any "
              f"errors in Franka Desk, then restart.")
    
    # Offsets between leader arm and Franka (leader_pos + offset = franka_target)
    leader_to_franka_offset = np.array(franka_config.get("leader_to_franka_offset", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    print(f"[{teleop.name}] Leader-to-Franka offset: {leader_to_franka_offset}")
    
    # Connect to gripper server (using GripperController for non-blocking control)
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
            print(f"[{teleop.name}] Gripper connected! Width: {gripper_client.width:.4f}m, Max: {gripper_client.max_width:.4f}m")
            
            # Homing if needed
            if gripper_config.get("homing_on_start", False):
                print(f"[{teleop.name}] Performing gripper homing...")
                gripper_client.homing()
            
            # Create non-blocking gripper controller (runs in separate thread)
            gripper_controller = GripperController(
                gripper_client,
                min_width=gripper_config.get("min_width", 0.0),
                max_width=gripper_config.get("max_width", 0.08),
                speed=gripper_config.get("speed", 0.1),
                grasp_force=gripper_config.get("grasp_force", 40.0),
            )
            gripper_controller.start()
            print(f"[{teleop.name}] Gripper controller started (non-blocking).")
            
        except Exception as e:
            print(f"[{teleop.name}] WARNING: Failed to connect to gripper: {e}")
            gripper_client = None
            gripper_controller = None
    
    # IMPORTANT: Keep sending Franka's current position to prevent sudden movement
    # while waiting for leader arm to match
    print(f"[{teleop.name}] Holding Franka at current position...")
    print(f"[{teleop.name}] Please move the leader arm to match Franka position.")
    
    # Wait for leader arm to roughly match Franka position
    while True:
        # Keep Franka at its current position
        client.send_joint_position(franka_q, blocking=False)
        
        # Get leader arm position and apply offset
        leader_pos, _, _, _ = teleop.get_joint_states()
        franka_target = leader_pos + leader_to_franka_offset
        position_error = np.linalg.norm(franka_target - franka_q)
        
        if position_error < 0.6:  # ~34 degrees total error
            print(f"\n[{teleop.name}] Leader arm matched! Starting teleoperation...")
            break
        
        # Print error to help user
        per_joint_error = franka_target - franka_q
        error_str = ", ".join([f"J{i+1}:{e:+.2f}" for i, e in enumerate(per_joint_error)])
        print(f"\r[{teleop.name}] Match leader to Franka. Error: {position_error:.2f} rad | {error_str}   ", end="", flush=True)
        time.sleep(0.02)  # 50Hz update while waiting
    
    print(f"[{teleop.name}] Starting control loop. Press Ctrl+C to stop.")
    
    print_counter = 0
    try:
        while True:
            start_time = time.time()
            
            # Get external torque from Franka for force feedback
            if teleop.enable_torque_feedback:
                state = client.latest_state
                if state is not None and hasattr(state, 'tau_ext_hat_filtered'):
                    tau_ext = np.array(state.tau_ext_hat_filtered)
                    if len(tau_ext) >= teleop.num_arm_joints:
                        teleop.external_torque = tau_ext[:teleop.num_arm_joints]
            
            # Run control step
            arm_pos, arm_vel, gripper_pos, gripper_vel = teleop.control_step()
            
            # Apply offset and send joint position command to Franka
            franka_target = arm_pos + leader_to_franka_offset
            client.send_joint_position(franka_target, blocking=blocking_send)
            
            # Update gripper state (non-blocking, handled by GripperController thread)
            if gripper_controller is not None:
                # gripper_pos = 0 -> fully closed, gripper_pos = actuation_range -> fully open
                gripper_ratio = np.clip(gripper_pos / teleop.gripper_limit_max, 0.0, 1.0)
                # set_state(True) = close, set_state(False) = open
                gripper_controller.set_state(gripper_ratio < 0.5)
            
            # Print joint positions every ~100ms
            print_counter += 1
            if print_counter >= 50:
                joint_str = " ".join([f"J{i+1}:{p:+.3f}" for i, p in enumerate(arm_pos)])
                tau_str = ""
                if teleop.enable_torque_feedback:
                    tau_str = f" | tau[0]:{teleop.external_torque[0]:+.2f}"
                print(f"\r{joint_str} G:{gripper_pos:+.3f}{tau_str}", end="", flush=True)
                print_counter = 0
            
            # Maintain control frequency
            elapsed = time.time() - start_time
            if elapsed < teleop.dt:
                time.sleep(teleop.dt - elapsed)
                
    except KeyboardInterrupt:
        print(f"\n[{teleop.name}] Shutting down...")
    finally:
        # Stop gripper controller first
        if gripper_controller is not None:
            print(f"[{teleop.name}] Stopping gripper controller...")
            gripper_controller.stop()
        
        # Set to idle mode before disconnecting
        print(f"[{teleop.name}] Setting control mode to IDLE...")
        client.set_control_mode(ControlMode.IDLE)
        
        # Disconnect gripper client
        if gripper_client is not None:
            print(f"[{teleop.name}] Disconnecting gripper...")
            try:
                gripper_client.disconnect()
            except:
                pass
        
        teleop.shutdown()
        client.stop()


def main():
    parser = argparse.ArgumentParser(description="FACTR Teleop")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--server-ip", type=str, default="localhost", help="FrankaServer IP address")
    parser.add_argument("--no-zmq", action="store_true", help="Run without ZMQ communication (standalone mode)")
    parser.add_argument("--blocking-send", action="store_true",
                        help="Diagnostic: send Franka targets over the REQ/REP socket instead of the PUB stream")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    teleop = FACTRTeleop(args.config)
    
    if args.no_zmq:
        # Standalone mode - no communication
        teleop.run()
    else:
        # Connect to FrankaServer
        run_with_franka(teleop, config, args.server_ip, blocking_send=args.blocking_send)


if __name__ == "__main__":
    main()
