# ---------------------------------------------------------------------------
# FACTR Teleop - Utility Functions
# Based on FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# ---------------------------------------------------------------------------

import os
import subprocess


def find_ttyusb(port_name):
    """
    Locate the underlying ttyUSB device from a /dev/serial/by-id/ path.
    
    Args:
        port_name: The port name (without /dev/serial/by-id/ prefix)
        
    Returns:
        The ttyUSB device name (e.g., 'ttyUSB0')
    """
    base_path = "/dev/serial/by-id/"
    full_path = os.path.join(base_path, port_name)
    
    if not os.path.exists(full_path):
        raise Exception(f"Port '{port_name}' does not exist in {base_path}")
    
    resolved_path = os.readlink(full_path)
    actual_device = os.path.basename(resolved_path)
    
    if actual_device.startswith("ttyUSB"):
        return actual_device
    raise Exception(f"Port '{port_name}' does not correspond to a ttyUSB device")


def check_latency_timer(port_name):
    """
    Check if the USB latency timer is set to 1 for high-frequency control.
    
    The latency timer must be 1 for control loops above 200 Hz.
    
    Args:
        port_name: The port name (without /dev/serial/by-id/ prefix)
        
    Raises:
        Exception if latency timer is not 1
    """
    ttyUSBx = find_ttyusb(port_name)
    command = f"cat /sys/bus/usb-serial/devices/{ttyUSBx}/latency_timer"
    result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
    latency = int(result.stdout)
    
    if latency != 1:
        raise Exception(
            f"Please set latency timer of {ttyUSBx} to 1 for high-frequency control:\n"
            f"echo 1 | sudo tee /sys/bus/usb-serial/devices/{ttyUSBx}/latency_timer"
        )
