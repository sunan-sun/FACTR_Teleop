# ---------------------------------------------------------------------------
# FACTR Teleop - Controller
# Based on FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# ---------------------------------------------------------------------------

import os
import time
import yaml
import numpy as np
import pinocchio as pin

from dynamixel_driver import DynamixelDriver
from utils import check_latency_timer


class FACTRTeleop:
    """
    FACTR low-cost force-feedback teleoperation controller.
    
    Features:
    - Gravity compensation using inverse dynamics
    - Null-space regulation for redundancy resolution
    - Static friction compensation
    - Joint limit protection
    - Force feedback support (external torque input)
    """
    
    def __init__(self, config_path):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.name = self.config["name"]
        self.dt = 1 / self.config["controller"]["frequency"]
        print(f"[{self.name}] FACTRTeleop starting up...", flush=True)

        # Setup hardware
        print(f"[{self.name}] Setting up Dynamixel...", flush=True)
        self._setup_dynamixel()
        self._setup_dynamics_model()
        
        # Arm parameters
        self.num_arm_joints = self.config["arm_teleop"]["num_arm_joints"]
        safety_margin = self.config["arm_teleop"]["arm_joint_limits_safety_margin"]
        self.arm_joint_limits_max = np.array(self.config["arm_teleop"]["arm_joint_limits_max"]) - safety_margin
        self.arm_joint_limits_min = np.array(self.config["arm_teleop"]["arm_joint_limits_min"]) + safety_margin
        self.calibration_joint_pos = np.array(self.config["arm_teleop"]["initialization"]["calibration_joint_pos"])
        self.initial_match_joint_pos = np.array(self.config["arm_teleop"]["initialization"]["initial_match_joint_pos"])
        
        # Gripper parameters
        self.gripper_limit_min = 0.0
        self.gripper_limit_max = self.config["gripper_teleop"]["actuation_range"]
        self.gripper_pos = 0.0
        self.gripper_pos_prev = 0.0
        
        # Controller parameters
        self.enable_gravity_comp = self.config["controller"]["gravity_comp"]["enable"]
        self.gravity_comp_modifier = self.config["controller"]["gravity_comp"]["gain"]
        self.tau_g = np.zeros(self.num_arm_joints)
        
        self.stiction_comp_enable_speed = self.config["controller"]["static_friction_comp"]["enable_speed"]
        self.stiction_comp_gain = self.config["controller"]["static_friction_comp"]["gain"]
        self.stiction_dither_flag = np.ones(self.num_arm_joints, dtype=bool)
        
        self.joint_limit_kp = self.config["controller"]["joint_limit_barrier"]["kp"]
        self.joint_limit_kd = self.config["controller"]["joint_limit_barrier"]["kd"]
        
        self.null_space_joint_target = np.array(self.config["controller"]["null_space_regulation"]["null_space_joint_target"])
        self.null_space_kp = self.config["controller"]["null_space_regulation"]["kp"]
        self.null_space_kd = self.config["controller"]["null_space_regulation"]["kd"]
        
        # Torque feedback parameters
        self.enable_torque_feedback = self.config["controller"]["torque_feedback"]["enable"]
        self.torque_feedback_gain = self.config["controller"]["torque_feedback"]["gain"]
        self.torque_feedback_motor_scalar = self.config["controller"]["torque_feedback"]["motor_scalar"]
        self.torque_feedback_damping = self.config["controller"]["torque_feedback"]["damping"]
        self.external_torque = np.zeros(self.num_arm_joints)  # Set externally
        
        # Calibrate
        self._calibrate_offsets()
        
        # Wait for user to move arm to initial position
        self._match_start_pos()
        
        print(f"[{self.name}] FACTR Teleop initialized. Running at {1/self.dt:.0f} Hz")

    def _setup_dynamixel(self):
        """Initialize Dynamixel servos."""
        self.servo_types = self.config["dynamixel"]["servo_types"]
        self.num_motors = len(self.servo_types)
        self.joint_signs = np.array(self.config["dynamixel"]["joint_signs"], dtype=float)
        port_name = self.config["dynamixel"]["dynamixel_port"]
        self.dynamixel_port = f"/dev/serial/by-id/{port_name}"
        
        # Check latency timer
        check_latency_timer(port_name)
        
        joint_ids = np.arange(self.num_motors) + 1
        self.driver = DynamixelDriver(joint_ids, self.servo_types, self.dynamixel_port)
        self.driver.set_torque_mode(False)
        self.driver.set_operating_mode(0)  # Current control mode
        self.driver.set_torque_mode(True)

    def _setup_dynamics_model(self):
        """Load URDF model for inverse dynamics calculations."""
        import sys
        script_dir = os.path.dirname(os.path.abspath(__file__))
        urdf_path = os.path.join(script_dir, "urdf", self.config["arm_teleop"]["leader_urdf"])
        print(f"[{self.name}] Loading URDF: {urdf_path}", flush=True)
        self.pin_model = pin.buildModelFromUrdf(urdf_path)
        self.pin_data = self.pin_model.createData()
        print(f"[{self.name}] URDF loaded OK", flush=True)

    def _calibrate_offsets(self):
        """Calibrate Dynamixel servo offsets to match follower arm conventions."""
        print(f"[{self.name}] Calibrating joint offsets...", flush=True)

        # Warm up
        print(f"[{self.name}] Warming up servos...", flush=True)
        for _ in range(10):
            self.driver.get_positions_and_velocities()

        self.joint_offsets = []
        curr_joints, _ = self.driver.get_positions_and_velocities()
        print(f"[{self.name}] Raw servo positions: {np.round(curr_joints, 3)}", flush=True)

        for i in range(self.num_arm_joints):
            best_offset = 0
            best_error = float('inf')
            for offset in np.linspace(-20 * np.pi, 20 * np.pi, 81):
                joint_i = self.joint_signs[i] * (curr_joints[i] - offset)
                error = abs(joint_i - self.calibration_joint_pos[i])
                if error < best_error:
                    best_error = error
                    best_offset = offset
            self.joint_offsets.append(best_offset)
            print(f"[{self.name}]   J{i+1}: offset={best_offset:.3f}  error={best_error:.3f}", flush=True)

        # Gripper offset
        self.joint_offsets.append(curr_joints[-1])
        self.joint_offsets = np.array(self.joint_offsets)

        print(f"[{self.name}] Calibration complete. Offsets: {np.round(self.joint_offsets, 3)}", flush=True)

    def _match_start_pos(self):
        """
        Waits until the leader arm is manually moved to roughly the same configuration 
        as the follower arm before the follower arm starts mirroring the leader arm.
        """
        curr_pos, _, _, _ = self.get_joint_states()
        target_pos = self.initial_match_joint_pos[:self.num_arm_joints]
        
        THRESHOLD = 1.2  # raised from 0.6 — easier to match with a physical leader arm
        while True:
            curr_pos, _, _, _ = self.get_joint_states()
            per_joint_error = curr_pos - target_pos
            joint_error = np.linalg.norm(per_joint_error)

            if joint_error < THRESHOLD:
                break

            # Only show joints that are still far off (> 0.15 rad)
            bad = [(i+1, e) for i, e in enumerate(per_joint_error) if abs(e) > 0.15]
            bad_str = "  ".join([f"J{j}:{e:+.2f}" for j, e in bad])
            print(f"\r[{self.name}] Total error: {joint_error:.2f} rad  |  Fix: {bad_str}   ",
                  end="", flush=True)
            time.sleep(0.3)
        
        print(f"[{self.name}] Initial joint position matched! Starting control loop...")

    def get_joint_states(self):
        """Get current joint positions and velocities."""
        self.gripper_pos_prev = self.gripper_pos
        joint_pos, joint_vel = self.driver.get_positions_and_velocities()
        
        arm_pos = (joint_pos[:self.num_arm_joints] - self.joint_offsets[:self.num_arm_joints]) * self.joint_signs[:self.num_arm_joints]
        arm_vel = joint_vel[:self.num_arm_joints] * self.joint_signs[:self.num_arm_joints]
        self.gripper_pos = (joint_pos[-1] - self.joint_offsets[-1]) * self.joint_signs[-1]
        gripper_vel = (self.gripper_pos - self.gripper_pos_prev) / self.dt
        
        return arm_pos, arm_vel, self.gripper_pos, gripper_vel

    def set_joint_torque(self, arm_torque, gripper_torque=0.0):
        """Apply torque to the arm. Gripper motor is not actuated (read-only)."""
        # Always send zero torque to gripper - we only read its position
        torque = np.append(arm_torque, 0.0)
        self.driver.set_torque(torque * self.joint_signs)

    def gravity_compensation(self, arm_pos, arm_vel):
        """Compute gravity compensation torques using inverse dynamics."""
        self.tau_g = pin.rnea(
            self.pin_model, self.pin_data,
            arm_pos, arm_vel, np.zeros_like(arm_vel)
        )
        return self.tau_g * self.gravity_comp_modifier

    def friction_compensation(self, arm_vel):
        """Compute static friction compensation torques."""
        tau_ss = np.zeros(self.num_arm_joints)
        for i in range(self.num_arm_joints):
            if abs(arm_vel[i]) < self.stiction_comp_enable_speed:
                sign = 1 if self.stiction_dither_flag[i] else -1
                tau_ss[i] = sign * self.stiction_comp_gain * abs(self.tau_g[i])
                self.stiction_dither_flag[i] = not self.stiction_dither_flag[i]
        return tau_ss

    def joint_limit_barrier(self, arm_pos, arm_vel, gripper_pos, gripper_vel):
        """Compute repulsive torques to prevent joint limit violations."""
        tau_l = np.zeros(self.num_arm_joints)
        
        exceed_max = arm_pos > self.arm_joint_limits_max
        tau_l += (-self.joint_limit_kp * (arm_pos - self.arm_joint_limits_max) 
                  - self.joint_limit_kd * arm_vel) * exceed_max
        
        exceed_min = arm_pos < self.arm_joint_limits_min
        tau_l += (-self.joint_limit_kp * (arm_pos - self.arm_joint_limits_min) 
                  - self.joint_limit_kd * arm_vel) * exceed_min
        
        tau_gripper = 0.0
        if gripper_pos > self.gripper_limit_max:
            tau_gripper = -self.joint_limit_kp * (gripper_pos - self.gripper_limit_max) - self.joint_limit_kd * gripper_vel
        elif gripper_pos < self.gripper_limit_min:
            tau_gripper = -self.joint_limit_kp * (gripper_pos - self.gripper_limit_min) - self.joint_limit_kd * gripper_vel
        
        return tau_l, tau_gripper

    def null_space_regulation(self, arm_pos, arm_vel):
        """Compute null-space regulation torques for redundancy resolution."""
        J = pin.computeJointJacobian(self.pin_model, self.pin_data, arm_pos, self.num_arm_joints)
        J_pinv = np.linalg.pinv(J)
        null_space_proj = np.eye(self.num_arm_joints) - J_pinv @ J
        q_error = arm_pos - self.null_space_joint_target[:self.num_arm_joints]
        return null_space_proj @ (-self.null_space_kp * q_error - self.null_space_kd * arm_vel)

    def torque_feedback(self, arm_vel):
        """
        Compute force feedback torques based on external joint torques.
        Implements Equation 1 in Section III.A of the FACTR paper.
        Set self.external_torque externally before calling control_step().
        """
        tau_ff = -1.0 * self.torque_feedback_gain / self.torque_feedback_motor_scalar * self.external_torque
        tau_ff -= self.torque_feedback_damping * arm_vel
        return tau_ff

    def control_step(self):
        """Execute one control loop iteration."""
        arm_pos, arm_vel, gripper_pos, gripper_vel = self.get_joint_states()
        
        # Compute control torques
        torque_arm = np.zeros(self.num_arm_joints)
        
        # Joint limit protection
        tau_limit, tau_gripper = self.joint_limit_barrier(arm_pos, arm_vel, gripper_pos, gripper_vel)
        torque_arm += tau_limit
        
        # Null-space regulation
        torque_arm += self.null_space_regulation(arm_pos, arm_vel)
        
        # Gravity and friction compensation
        if self.enable_gravity_comp:
            torque_arm += self.gravity_compensation(arm_pos, arm_vel)
            torque_arm += self.friction_compensation(arm_vel)
        
        # Force feedback from Franka
        if self.enable_torque_feedback:
            torque_arm += self.torque_feedback(arm_vel)
        
        # Apply torques to leader arm
        self.set_joint_torque(torque_arm, tau_gripper)
        
        return arm_pos, arm_vel, gripper_pos, gripper_vel

    def run(self):
        """Run the main control loop (standalone mode without communication)."""
        print(f"[{self.name}] Starting control loop. Press Ctrl+C to stop.")
        
        print_counter = 0
        try:
            while True:
                start_time = time.time()
                
                arm_pos, arm_vel, gripper_pos, gripper_vel = self.control_step()
                
                # Print joint positions every ~100ms (every 50 iterations at 500Hz)
                print_counter += 1
                if print_counter >= 50:
                    joint_str = " ".join([f"J{i+1}:{p:+.3f}" for i, p in enumerate(arm_pos)])
                    print(f"\r{joint_str} G:{gripper_pos:+.3f}", end="", flush=True)
                    print_counter = 0
                
                # Maintain control frequency
                elapsed = time.time() - start_time
                if elapsed < self.dt:
                    time.sleep(self.dt - elapsed)
                    
        except KeyboardInterrupt:
            print(f"\n[{self.name}] Shutting down...")
            self.shutdown()

    def shutdown(self):
        """Disable torques and close connections."""
        self.set_joint_torque(np.zeros(self.num_arm_joints), 0.0)
        self.driver.set_torque_mode(False)
        self.driver.close()
        print(f"[{self.name}] Shutdown complete.")
