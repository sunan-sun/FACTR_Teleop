# ---------------------------------------------------------------------------
# FACTR Teleop - Dynamixel Driver
# Based on FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# ---------------------------------------------------------------------------

import numpy as np
from dynamixel_sdk import (
    PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite,
    COMM_SUCCESS, DXL_LOBYTE, DXL_HIBYTE
)

# Dynamixel Control Table Addresses
ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_CURRENT = 102
LEN_GOAL_CURRENT = 2
ADDR_PRESENT_POSITION = 132
LEN_PRESENT_POSITION = 4
ADDR_PRESENT_VELOCITY = 128
LEN_PRESENT_VELOCITY = 4
ADDR_OPERATING_MODE = 11
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

# Torque to current mapping for different servo types
TORQUE_TO_CURRENT_MAPPING = {
    "XC330_T288_T": 1158.73,
    "XM430_W210_T": 1000 / 2.69,
}


class DynamixelDriver:
    """Driver for interfacing with Dynamixel servos."""
    
    def __init__(self, ids, servo_types, port="/dev/ttyUSB0", baudrate=4000000):
        self._ids = ids
        
        self._portHandler = PortHandler(port)
        self._packetHandler = PacketHandler(2.0)
        self._groupSyncRead = GroupSyncRead(
            self._portHandler, self._packetHandler,
            ADDR_PRESENT_VELOCITY, LEN_PRESENT_POSITION + LEN_PRESENT_VELOCITY,
        )
        self._groupSyncWrite = GroupSyncWrite(
            self._portHandler, self._packetHandler,
            ADDR_GOAL_CURRENT, LEN_GOAL_CURRENT,
        )
        
        if not self._portHandler.openPort():
            raise RuntimeError("Failed to open the port")
        if not self._portHandler.setBaudRate(baudrate):
            raise RuntimeError(f"Failed to change the baudrate to {baudrate}")

        for dxl_id in self._ids:
            if not self._groupSyncRead.addParam(dxl_id):
                raise RuntimeError(f"Failed to add parameter for Dynamixel with ID {dxl_id}")
        
        self.torque_to_current_map = np.array(
            [TORQUE_TO_CURRENT_MAPPING[servo] for servo in servo_types]
        )
        self._torque_enabled = False
        self._positions = np.zeros(len(self._ids), dtype=int)
        self._velocities = np.zeros(len(self._ids), dtype=int)

    def set_torque_mode(self, enable):
        """Enable or disable torque on all servos."""
        torque_value = TORQUE_ENABLE if enable else TORQUE_DISABLE
        for dxl_id in self._ids:
            result, error = self._packetHandler.write1ByteTxRx(
                self._portHandler, dxl_id, ADDR_TORQUE_ENABLE, torque_value
            )
            if result != COMM_SUCCESS or error != 0:
                raise RuntimeError(f"Failed to set torque mode for Dynamixel ID {dxl_id}")
        self._torque_enabled = enable

    def set_operating_mode(self, mode):
        """Set operating mode (0 = current control, 3 = position control)."""
        for dxl_id in self._ids:
            result, error = self._packetHandler.write1ByteTxRx(
                self._portHandler, dxl_id, ADDR_OPERATING_MODE, mode
            )
            if result != COMM_SUCCESS or error != 0:
                raise RuntimeError(f"Failed to set operating mode for Dynamixel ID {dxl_id}")

    def get_positions_and_velocities(self):
        """Get current positions (radians) and velocities (rad/s) of all servos."""
        _positions = np.zeros(len(self._ids), dtype=int)
        _velocities = np.zeros(len(self._ids), dtype=int)
        
        result = self._groupSyncRead.txRxPacket()
        if result == COMM_SUCCESS:
            for i, dxl_id in enumerate(self._ids):
                if self._groupSyncRead.isAvailable(dxl_id, ADDR_PRESENT_VELOCITY, LEN_PRESENT_VELOCITY):
                    velocity = self._groupSyncRead.getData(dxl_id, ADDR_PRESENT_VELOCITY, LEN_PRESENT_VELOCITY)
                    if velocity > 0x7FFFFFFF:
                        velocity -= 0x100000000
                    _velocities[i] = velocity
                
                if self._groupSyncRead.isAvailable(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                    position = self._groupSyncRead.getData(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
                    if position > 0x7FFFFFFF:
                        position -= 0x100000000
                    _positions[i] = position
            
            self._positions = _positions
            self._velocities = _velocities
        
        positions_in_radians = self._positions / 2048.0 * np.pi
        velocities_in_units = self._velocities * 0.229 * 2 * np.pi / 60
        return positions_in_radians, velocities_in_units

    def set_current(self, currents):
        """Set goal current for all servos (in mA)."""
        currents = np.clip(currents, -900, 900)
        for dxl_id, current in zip(self._ids, currents):
            current_value = int(current)
            param = [DXL_LOBYTE(current_value), DXL_HIBYTE(current_value)]
            if not self._groupSyncWrite.addParam(dxl_id, param):
                raise RuntimeError(f"Failed to set current for Dynamixel ID {dxl_id}")
        
        result = self._groupSyncWrite.txPacket()
        if result != COMM_SUCCESS:
            raise RuntimeError("Failed to syncwrite goal current")
        self._groupSyncWrite.clearParam()

    def set_torque(self, torques):
        """Set goal torque for all servos (converted to current internally)."""
        currents = self.torque_to_current_map * torques
        self.set_current(currents)

    def close(self):
        """Close the port connection."""
        self._portHandler.closePort()
