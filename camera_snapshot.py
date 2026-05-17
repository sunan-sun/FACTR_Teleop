#!/usr/bin/env python3
"""Grab one frame from the wrist RealSense and save it as camera_snapshot.png.

Usage:
    python camera_snapshot.py [--serial 146322071961] [--out camera_snapshot.png]

Run it with the workspace lit and the gripper in view to check camera framing.
"""

import argparse

import numpy as np
import pyrealsense2 as rs
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="146322071961", help="RealSense serial number")
    ap.add_argument("--out", default="camera_snapshot.png", help="Output PNG path")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.rgb8, 30)
    pipe.start(cfg)
    try:
        for _ in range(40):  # warm up auto-exposure
            frames = pipe.wait_for_frames()
    finally:
        img = np.asanyarray(frames.get_color_frame().get_data())
        pipe.stop()

    Image.fromarray(img).save(args.out)
    print(f"saved {args.out}  shape={img.shape}")


if __name__ == "__main__":
    main()
