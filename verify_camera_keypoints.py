#!/usr/bin/env python3
"""
Camera position verifier via manual keypoints + template matching.

First run: captures a photo, you click on stable scene points (tape corners,
table edge, robot base bolt, bowl rim, etc.). Saves pixel coords + image
patches to a reference file.

Every subsequent run: captures a new photo, auto-finds the saved patches via
template matching, compares pixel positions to reference. Warns if camera moved.

Usage:
    # First time — take photo and click keypoints:
    python verify_camera_keypoints.py --save-ref \
        --wrist-serial 146322071961 --external-serial 309622300814

    # Every session — fully automatic check:
    python verify_camera_keypoints.py \
        --wrist-serial 146322071961 --external-serial 309622300814

    # Just take a snapshot without checking:
    python verify_camera_keypoints.py --snapshot
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

REF_FILE   = Path(__file__).parent / "keypoint_reference.json"
PATCH_SIZE = 40   # pixels around each clicked point saved as template
MAX_DRIFT  = 5.0  # pixels — warn if any point drifts more than this


# ── camera ──────────────────────────────────────────────────────────────────

def _grab_frame(serial: str) -> np.ndarray:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(cfg)
    try:
        for _ in range(40):          # warm up auto-exposure
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        color  = frames.get_color_frame()
        return np.asanyarray(color.get_data()).copy()  # already BGR for OpenCV
    finally:
        pipeline.stop()


def _connected_serials():
    return [d.get_info(rs.camera_info.serial_number)
            for d in rs.context().query_devices()]


# ── interactive clicking ─────────────────────────────────────────────────────

_clicks = []

def _on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        _clicks.append((x, y))
        img = param["img"].copy()
        for cx, cy in _clicks:
            cv2.circle(img, (cx, cy), 6, (0, 255, 0), -1)
            cv2.circle(img, (cx, cy), 6, (0, 0, 0),   1)
        label = f"({x},{y})  [{len(_clicks)} pts]"
        cv2.putText(img, label, (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imshow(param["win"], img)


def _collect_clicks(img: np.ndarray, cam_name: str) -> list:
    """Open window, let user click keypoints, return list of (x, y)."""
    global _clicks
    _clicks = []
    win = f"[{cam_name}]  Click stable scene points  |  ENTER = done  |  R = undo last"
    param = {"img": img, "win": win}

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    cv2.imshow(win, img)
    cv2.setMouseCallback(win, _on_click, param)

    print(f"\n  [{cam_name}] Click on stable points (tape corners, table edge, bolt, bowl rim).")
    print(f"  [{cam_name}]  ENTER / S = save    D / R = delete last    ESC = cancel")

    def _redraw():
        redraw = img.copy()
        for idx, (cx, cy) in enumerate(_clicks):
            cv2.circle(redraw, (cx, cy), 6, (0, 255, 0), -1)
            cv2.circle(redraw, (cx, cy), 6, (0, 0, 0), 1)
            cv2.putText(redraw, str(idx + 1), (cx + 8, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        hint = f"{len(_clicks)} pts | ENTER/S=save  D/R=delete  ESC=cancel"
        cv2.putText(redraw, hint, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.imshow(win, redraw)

    _redraw()

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, ord('s')):    # ENTER or S = save
            break
        if key in (ord('d'), ord('r')) and _clicks:  # D or R = delete last
            removed = _clicks.pop()
            print(f"  [{cam_name}]   deleted point {len(_clicks)+1} ({removed[0]},{removed[1]})")
            _redraw()
        if key == 27:                    # ESC = cancel
            cv2.destroyWindow(win)
            return []
    cv2.destroyWindow(win)
    return list(_clicks)


# ── patch extraction / matching ──────────────────────────────────────────────

def _extract_patch(img: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    h, w = img.shape[:2]
    x0, x1 = max(0, cx - half), min(w, cx + half)
    y0, y1 = max(0, cy - half), min(h, cy + half)
    return img[y0:y1, x0:x1].copy()


def _find_patch(img: np.ndarray, patch: np.ndarray,
                ref_x: int, ref_y: int, search_r: int = 60):
    """Template match `patch` inside a search window around (ref_x, ref_y)."""
    h, w = img.shape[:2]
    ph, pw = patch.shape[:2]
    x0 = max(0, ref_x - search_r)
    x1 = min(w, ref_x + search_r + pw)
    y0 = max(0, ref_y - search_r)
    y1 = min(h, ref_y + search_r + ph)
    roi = img[y0:y1, x0:x1]
    if roi.shape[0] < ph or roi.shape[1] < pw:
        return None, 0.0
    result = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    found_x = x0 + loc[0] + pw // 2
    found_y = y0 + loc[1] + ph // 2
    return (found_x, found_y), float(score)


# ── main ─────────────────────────────────────────────────────────────────────

def save_reference(cameras: dict):
    ref = {}
    for cam_name, serial in cameras.items():
        print(f"\n[{cam_name}] Capturing frame...")
        img = _grab_frame(serial)
        pts = _collect_clicks(img, cam_name)
        if not pts:
            print(f"  [{cam_name}] No points selected, skipping.")
            continue
        patches = []
        for x, y in pts:
            p = _extract_patch(img, x, y, PATCH_SIZE)
            patches.append(p.tolist())
            print(f"  [{cam_name}]   saved point ({x}, {y})")
        ref[cam_name] = {"serial": serial, "points": pts, "patches": patches}

    REF_FILE.write_text(json.dumps(ref))
    print(f"\n[OK] Reference saved to {REF_FILE}")
    print("Run without --save-ref before each session to verify camera positions.")


def verify(cameras: dict, threshold: float):
    if not REF_FILE.exists():
        sys.exit(f"No reference file. Run with --save-ref first.")

    ref = json.loads(REF_FILE.read_text())
    all_ok = True

    for cam_name, serial in cameras.items():
        if cam_name not in ref:
            print(f"[{cam_name}] not in reference, skipping.")
            continue
        print(f"\n[{cam_name}] Capturing frame...")
        img = _grab_frame(serial)
        cam_ref = ref[cam_name]

        drifts = []
        for i, ((rx, ry), patch_list) in enumerate(
                zip(cam_ref["points"], cam_ref["patches"])):
            patch = np.array(patch_list, dtype=np.uint8)
            (fx, fy), score = _find_patch(img, patch, rx, ry)
            if fx is None or score < 0.5:
                print(f"  [{cam_name}] point {i+1} ({rx},{ry}): NOT FOUND (score={score:.2f})")
                drifts.append(999.0)
                continue
            drift = np.sqrt((fx - rx)**2 + (fy - ry)**2)
            status = "OK" if drift <= threshold else "MOVED"
            print(f"  [{cam_name}] point {i+1} ({rx},{ry}) -> found ({fx},{fy})  "
                  f"drift={drift:.1f}px  score={score:.2f}  [{status}]")
            drifts.append(drift)

        max_drift = max(drifts) if drifts else 0
        if max_drift > threshold:
            print(f"  [{cam_name}] WARNING: camera moved (max drift {max_drift:.1f}px)!")
            all_ok = False

    print()
    if all_ok:
        print("Camera positions OK — safe to record.")
    else:
        print("WARNING: camera(s) moved. Re-mount and re-run --save-ref.")
        sys.exit(1)


def snapshot(cameras: dict):
    for cam_name, serial in cameras.items():
        img = _grab_frame(serial)  # already BGR
        out = Path(__file__).parent / f"snapshot_{cam_name}.jpg"
        cv2.imwrite(str(out), img)
        print(f"[{cam_name}] saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wrist-serial",    default="146322071961")
    p.add_argument("--external-serial", default="309622300814")
    p.add_argument("--save-ref",  action="store_true", help="Click keypoints and save reference")
    p.add_argument("--snapshot",  action="store_true", help="Just save photos, no verification")
    p.add_argument("--threshold", type=float, default=MAX_DRIFT,
                   help="Max allowed drift in pixels (default 5)")
    args = p.parse_args()

    available = _connected_serials()
    cameras = {}
    for name, serial in [("wrist", args.wrist_serial), ("external", args.external_serial)]:
        if args.save_ref and name == "wrist":
            continue  # only save reference for external camera
        if serial in available:
            cameras[name] = serial
        else:
            print(f"[warn] {name} camera {serial} not connected, skipping")

    if not cameras:
        sys.exit("No cameras connected.")

    if args.snapshot:
        snapshot(cameras)
    elif args.save_ref:
        save_reference(cameras)
    else:
        verify(cameras, args.threshold)


if __name__ == "__main__":
    main()
