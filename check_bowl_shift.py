#!/usr/bin/env python3
"""
Detect pink/magenta bowl position in first frame of each episode's external video.
Uses ffmpeg (libdav1d) to decode AV1 videos — no hardware AV1 needed.

Usage:
    python check_bowl_shift.py [--data-dir /path/to/data_lerobot]
"""

import argparse
import subprocess
import tempfile
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def load_episode_meta(data_dir: Path):
    ep_dir = data_dir / "meta/episodes/chunk-000"
    dfs = []
    for f in sorted(ep_dir.glob("*.parquet")):
        try:
            dfs.append(pd.read_parquet(f))
        except Exception as e:
            print(f"  [warn] skip {f.name}: {e}")
    if not dfs:
        sys.exit("No episode metadata found.")
    return pd.concat(dfs).sort_values("episode_index").reset_index(drop=True)


def grab_frame_ffmpeg(video_path: Path, timestamp: float) -> np.ndarray:
    """Seek to timestamp in video and return the frame as a BGR numpy array."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{timestamp:.6f}",
        "-i", str(video_path),
        "-vframes", "1",
        "-update", "1",
        "-q:v", "2",
        tmp_path,
    ]
    ret = subprocess.run(cmd, capture_output=True)
    if ret.returncode != 0:
        return None
    frame = cv2.imread(tmp_path)
    Path(tmp_path).unlink(missing_ok=True)
    return frame


def find_bowl_centroid(frame: np.ndarray):
    """
    Find pink/magenta bowl centroid via HSV masking.
    Returns (cx, cy) or None if not found.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Pink/magenta in HSV — wraps around red end of hue wheel
    # Range 1: H=130-180 (magenta/purple-pink)
    mask1 = cv2.inRange(hsv, (130, 50, 50), (180, 255, 255))
    # Range 2: H=0-15 (red-pink that wraps)
    mask2 = cv2.inRange(hsv, (0, 60, 60), (15, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find largest blob
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, mask
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 200:
        return None, mask
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, mask
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy), mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/home/sunan/FACTR_Teleop/data_lerobot")
    p.add_argument("--threshold", type=float, default=30.0,
                   help="Pixel distance from mean to flag as SHIFTED (default 30)")
    p.add_argument("--save-frames", action="store_true",
                   help="Save annotated first frames to /tmp/bowl_check/")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    vid_dir = data_dir / "videos/observation.images.external/chunk-000"

    df = load_episode_meta(data_dir)
    print(f"Found {len(df)} episodes.\n")

    results = []
    for _, row in df.iterrows():
        ep = int(row["episode_index"])
        fid = int(row["videos/observation.images.external/file_index"])
        ts = float(row["videos/observation.images.external/from_timestamp"])
        vid = vid_dir / f"file-{fid:03d}.mp4"

        frame = grab_frame_ffmpeg(vid, ts)
        if frame is None:
            print(f"  ep{ep:02d}: FAILED to decode frame (ts={ts:.2f}s, {vid.name})")
            results.append((ep, None, None))
            continue

        centroid, mask = find_bowl_centroid(frame)
        if centroid is None:
            print(f"  ep{ep:02d}: bowl NOT FOUND (ts={ts:.2f}s)")
            results.append((ep, None, None))
        else:
            print(f"  ep{ep:02d}: bowl @ ({centroid[0]:3d},{centroid[1]:3d})  (ts={ts:.2f}s)")
            results.append((ep, centroid[0], centroid[1]))

        if args.save_frames and frame is not None:
            out_dir = Path("/tmp/bowl_check")
            out_dir.mkdir(exist_ok=True)
            ann = frame.copy()
            if centroid:
                cv2.circle(ann, centroid, 15, (0, 255, 0), 2)
                cv2.putText(ann, f"ep{ep:02d} ({centroid[0]},{centroid[1]})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(out_dir / f"ep{ep:02d}.jpg"), ann)

    # Compare centroids
    found = [(ep, x, y) for ep, x, y in results if x is not None]
    if len(found) < 2:
        print("\nNot enough valid detections to compare positions.")
        return

    xs = np.array([x for _, x, _ in found])
    ys = np.array([y for _, _, y in found])
    mean_x, mean_y = xs.mean(), ys.mean()
    print(f"\nMean bowl position: ({mean_x:.1f}, {mean_y:.1f})")
    print(f"Shift threshold: {args.threshold} px\n")

    flagged = []
    for ep, x, y in found:
        dist = np.sqrt((x - mean_x)**2 + (y - mean_y)**2)
        status = "SHIFTED" if dist > args.threshold else "OK"
        if status == "SHIFTED":
            flagged.append(ep)
        print(f"  ep{ep:02d}: ({x:3d},{y:3d})  dist={dist:5.1f}px  [{status}]")

    print()
    if flagged:
        print(f"SHIFTED episodes: {flagged}")
        print("These trajectories have a different bowl position — consider re-collecting them.")
    else:
        print("All episodes: bowl position consistent.")

    if args.save_frames:
        print(f"\nAnnotated frames saved to /tmp/bowl_check/")


if __name__ == "__main__":
    main()
