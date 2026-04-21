#!/usr/bin/env python3
"""Print color + depth intrinsics for the connected RealSense camera(s)."""

import argparse
import pyrealsense2 as rs


def print_intrinsics(label, intr):
    print(f"  {label}")
    print(f"    width x height : {intr.width} x {intr.height}")
    print(f"    fx, fy         : {intr.fx:.4f}, {intr.fy:.4f}")
    print(f"    ppx, ppy       : {intr.ppx:.4f}, {intr.ppy:.4f}")
    print(f"    model          : {intr.model}")
    print(f"    coeffs         : {list(intr.coeffs)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", type=str, default=None, help="Specific camera serial; default = all")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        raise SystemExit("No RealSense cameras found.")

    serials = [d.get_info(rs.camera_info.serial_number) for d in devices]
    targets = [args.serial] if args.serial else serials

    for serial in targets:
        if serial not in serials:
            print(f"[{serial}] not connected. Available: {serials}")
            continue

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        profile = pipeline.start(config)

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()

        print(f"\n=== Camera {serial} ({profile.get_device().get_info(rs.camera_info.name)}) ===")
        print_intrinsics("color", color_stream.get_intrinsics())
        print_intrinsics("depth", depth_stream.get_intrinsics())

        extr = depth_stream.get_extrinsics_to(color_stream)
        print("  depth -> color extrinsics")
        print(f"    rotation    : {list(extr.rotation)}")
        print(f"    translation : {list(extr.translation)}")

        depth_sensor = profile.get_device().first_depth_sensor()
        print(f"  depth_scale (m/unit): {depth_sensor.get_depth_scale()}")

        pipeline.stop()


if __name__ == "__main__":
    main()
