#!/usr/bin/env python3
"""
Live camera alignment overlay.

Shows a live feed from the external camera with the saved reference keypoints
overlaid. Move the camera until the green circles line up with the real scene
features, then press S to save a new reference or Q to quit.

Usage:
    python align_camera.py
    python align_camera.py --external-serial 309622300814
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

REF_FILE = Path(__file__).parent / "keypoint_reference.json"


def _grab_live(serial: str):
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(cfg)
    return pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--external-serial", default="311322301567")
    args = p.parse_args()

    if not REF_FILE.exists():
        sys.exit(f"No reference file at {REF_FILE}. Run verify_camera_keypoints.py --save-ref first.")

    ref = json.loads(REF_FILE.read_text())
    if "external" not in ref:
        sys.exit("No external camera keypoints in reference file.")

    points = ref["external"]["points"]   # list of [x, y]
    print(f"Loaded {len(points)} reference points.")
    print("Move the camera until green circles align with scene features.")
    print("  Q = quit    S = save current view as new reference snapshot")

    pipeline = _grab_live(args.external_serial)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color  = frames.get_color_frame()
            if not color:
                continue
            frame = np.asanyarray(color.get_data()).copy()

            # Draw reference points
            for i, (rx, ry) in enumerate(points):
                rx, ry = int(rx), int(ry)
                # outer ring — easy to see
                cv2.circle(frame, (rx, ry), 14, (0, 0, 0),   2)
                cv2.circle(frame, (rx, ry), 14, (0, 255, 0), 1)
                # crosshair
                cv2.line(frame, (rx - 18, ry), (rx + 18, ry), (0, 255, 0), 1)
                cv2.line(frame, (rx, ry - 18), (rx, ry + 18), (0, 255, 0), 1)
                # label
                cv2.putText(frame, str(i + 1), (rx + 16, ry - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

            cv2.putText(frame, "Align camera: match circles to scene  |  Q=quit  S=snapshot",
                        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

            cv2.imshow("Camera Alignment", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            if key == ord('s'):
                out = Path(__file__).parent / "alignment_snapshot.jpg"
                cv2.imwrite(str(out), frame)
                print(f"Snapshot saved to {out}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
