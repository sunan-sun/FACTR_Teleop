# FACTR Teleop - Minimal Local Version

```python main_collect.py --config config.yaml --server-ip 10.42.0.1 --format lerobot --save-dir ./data_lerobot --lerobot-repo-id local/franka_factr_teleop --record-fps 30 --wrist-camera-serial 146322071961```

```
python main_collect.py --config config.yaml --server-ip 10.42.0.1 --format lerobot --save-dir ./data_lerobot_2cam --lerobot-repo-id local/franka_factr_teleop --record-fps 30 --wrist-camera-serial 146322071961 --external-camera auto
```

A simplified standalone implementation of the FACTR low-cost force-feedback teleoperation system.

Based on [FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning](https://arxiv.org/abs/2502.17432)

## Features

- **Gravity compensation** using inverse dynamics (Pinocchio)
- **Null-space regulation** for redundancy resolution  
- **Static friction compensation**
- **Joint limit protection**

## Requirements

```bash
pip install numpy pyyaml pinocchio dynamixel-sdk
```

## Hardware Setup

1. Connect your Dynamixel servos via USB
2. Find your port: `ls /dev/serial/by-id/`
3. Set USB latency timer to 1 for high-frequency control:
   ```bash
   echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
   ```

## Usage

1. Edit `config.yaml` with your hardware settings (port name, servo types, etc.)
2. Place the leader arm in the calibration position
3. Run:
   ```bash
   python main.py --config config.yaml
   ```

## Files

- `main.py` - Main script with Dynamixel driver and teleop controller
- `config.yaml` - Configuration file for your hardware
- `urdf/` - URDF models for dynamics calculations

## Configuration

Key settings in `config.yaml`:

- `dynamixel.dynamixel_port` - USB port name from `/dev/serial/by-id/`
- `dynamixel.servo_types` - Type of each servo (for torque-to-current mapping)
- `dynamixel.joint_signs` - Direction of each joint
- `arm_teleop.leader_urdf` - URDF file for dynamics model
- `controller.frequency` - Control loop frequency (default 500 Hz)

## License

Apache License 2.0. See original [FACTR](https://github.com/RaindragonD/factr/) project.
