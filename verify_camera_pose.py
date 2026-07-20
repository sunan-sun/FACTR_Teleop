#!/usr/bin/env python3
"""
Camera position verifier using ArUco marker.

Place a printed ArUco marker (ID=0, DICT_4X4_50) flat on the table at a fixed
taped-down position. Run this script once to save the reference pixel corners,
then run it before every recording session to check if cameras have moved.

Usage:
    # First time — saves reference:
    python verify_camera_pose.py --save-ref

    # Every session — checks against reference:
    python verify_camera_pose.py

    # With explicit camera serials:
    python verify_camera_pose.py \
        --wrist-serial 146322071961 \
        --external-serial 309622300814
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

REF_FILE = Path(__file__).parent / "camera_pose_reference.json"
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
MAX_DRIFT_PX = 5.0  # pixels — warn if any corner drifts more than this


def _grab_frame(serial: str) -> np.ndarray:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    pipeline.start(cfg)
    try:
        for _ in range(30):  # warm up auto-exposure
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        color = frames.get_color_frame()
        img = np.asanyarray(color.get_data())
        return img
    finally:
        pipeline.stop()


def _detect_marker(img: np.ndarray, cam_name: str):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or MARKER_ID not in ids.flatten():
        print(f"  [{cam_name}] ERROR: ArUco marker ID={MARKER_ID} not found in frame!")
        print(f"  [{cam_name}] Make sure the marker is visible and flat on the table.")
        return None
    idx = list(ids.flatten()).index(MARKER_ID)
    corners_px = corners[idx][0]  # (4, 2) float32
    print(f"  [{cam_name}] Marker found. Corners (px): {np.round(corners_px, 1).tolist()}")
    return corners_px.tolist()


def _connected_serials():
    return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wrist-serial",    default="146322071961")
    p.add_argument("--external-serial", default="309622300814")
    p.add_argument("--save-ref", action="store_true",
                   help="Save current corners as the reference (first-time setup)")
    p.add_argument("--threshold", type=float, default=MAX_DRIFT_PX,
                   help="Max allowed drift in pixels before warning")
    args = p.parse_args()

    available = _connected_serials()
    cameras = {}
    for name, serial in [("wrist", args.wrist_serial), ("external", args.external_serial)]:
        if serial in available:
            cameras[name] = serial
        else:
            print(f"[warn] {name} camera {serial} not connected, skipping")

    if not cameras:
        sys.exit("No cameras found.")

    print("Capturing frames...")
    results = {}
    for name, serial in cameras.items():
        img = _grab_frame(serial)
        corners = _detect_marker(img, name)
        if corners is None:
            sys.exit(1)
        results[name] = {"serial": serial, "corners": corners}

    if args.save_ref:
        REF_FILE.write_text(json.dumps(results, indent=2))
        print(f"\n[OK] Reference saved to {REF_FILE}")
        print("Run without --save-ref before each session to verify camera position.")
        return

    if not REF_FILE.exists():
        sys.exit(f"No reference file found at {REF_FILE}. Run with --save-ref first.")

    ref = json.loads(REF_FILE.read_text())
    print(f"\nComparing to reference ({REF_FILE}):")
    all_ok = True
    for name, data in results.items():
        if name not in ref:
            print(f"  [{name}] not in reference, skipping")
            continue
        cur = np.array(data["corners"])
        ref_c = np.array(ref[name]["corners"])
        drifts = np.linalg.norm(cur - ref_c, axis=1)  # per-corner drift in px
        max_drift = drifts.max()
        status = "OK" if max_drift <= args.threshold else "MOVED"
        print(f"  [{name}] max corner drift = {max_drift:.1f} px  [{status}]")
        if max_drift > args.threshold:
            print(f"           corner drifts: {np.round(drifts, 1).tolist()} px")
            print(f"           Camera has moved! Re-mount and re-run --save-ref.")
            all_ok = False

    print()
    if all_ok:
        print("Camera positions OK — safe to record.")
    else:
        print("WARNING: camera(s) moved. Fix mounting before recording.")
        sys.exit(1)


if __name__ == "__main__":
    main()
