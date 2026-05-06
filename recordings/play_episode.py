"""
Play back camera frames from a recorded episode using OpenCV.
Usage:
    python play_episode.py [recording_dir] [--episode N] [--camera NAME] [--fps F]

Cameras are discovered automatically from the recorded zarr topics.

Controls:
    Space   pause / resume
    q       quit
    n       next episode
    p       previous episode
    c       cycle camera
    +/-     speed up / slow down
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import zarr


_DROP_TOKENS = {"cam", "camera", "image", "raw", "image_raw", "compressed"}


def _friendly_name(topic: str) -> str:
    parts = [p for p in topic.split("__") if p and p not in _DROP_TOKENS]
    return "_".join(parts) if parts else topic


def discover_cameras(z) -> dict:
    """Return {friendly_name: (data_path, mode)} for every image topic in this episode."""
    cams = {}
    try:
        topics = z["topics"]
    except KeyError:
        return cams
    for topic_name in topics:
        try:
            data = topics[topic_name]["data"]
        except (KeyError, AttributeError, TypeError):
            continue
        if data.dtype == object:
            mode = "jpeg"
        elif data.ndim == 4 and data.shape[-1] == 2:
            mode = "yuyv"
        elif data.ndim == 4 and data.shape[-1] == 3:
            mode = "bgr"
        else:
            continue
        cams[_friendly_name(topic_name)] = (f"topics/{topic_name}/data", mode)
    return dict(sorted(cams.items()))


def decode_frame(raw, mode: str) -> np.ndarray:
    if mode == "yuyv":
        return cv2.cvtColor(np.array(raw, dtype=np.uint8), cv2.COLOR_YUV2BGR_YUYV)
    if mode == "bgr":
        return np.array(raw, dtype=np.uint8)
    # jpeg: zarr returns a 0-d object ndarray wrapping a 0-d bytes scalar — unwrap to bytes
    item = raw
    while isinstance(item, np.ndarray):
        item = item.item()
    buf = np.frombuffer(item, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def play(episode_dirs: list, start_ep: int, camera: str | None, target_fps: float, out_dir: Path):
    ep_idx = start_ep
    paused = False
    requested_cam = camera  # may be None — then pick first discovered

    while 0 <= ep_idx < len(episode_dirs):
        ep_dir = episode_dirs[ep_idx]
        z = zarr.open(str(ep_dir), mode="r")

        cameras = discover_cameras(z)
        if not cameras:
            raise RuntimeError(f"No camera topics found in {ep_dir}")
        cam_names = list(cameras.keys())

        if requested_cam is not None and requested_cam in cameras:
            camera = requested_cam
        elif camera not in cameras:
            camera = cam_names[0]
        cam_idx = cam_names.index(camera)

        key_path, mode = cameras[camera]
        ts = z["steps/timestamp_ns"][:]
        data = z[key_path]
        n_frames = data.shape[0]

        print(f"Playing {ep_dir.name}  ({n_frames} frames, camera={camera})")
        cv2.namedWindow("episode player", cv2.WINDOW_NORMAL)

        # save first frame as thumbnail
        thumb = decode_frame(data[0], mode)
        if thumb is not None:
            thumb_path = out_dir / f"{ep_dir.name}_{camera}.png"
            cv2.imwrite(str(thumb_path), thumb)
            print(f"  Saved thumbnail: {thumb_path}")

        frame_idx = 0
        next_ep = None  # None = stay, +1 = next, -1 = prev, 0 = quit

        while frame_idx < n_frames:
            if not paused:
                t0 = time.perf_counter()
                frame = decode_frame(data[frame_idx], mode)
                if frame is None:
                    frame_idx += 1
                    continue

                # overlay info
                info = f"Ep {ep_idx:02d} | frame {frame_idx+1}/{n_frames} | {camera}"
                cv2.putText(frame, info, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # compute real playback delay from timestamps, subtract decode time
                if frame_idx + 1 < n_frames and frame_idx + 1 < len(ts):
                    dt_ms = int((ts[frame_idx + 1] - ts[frame_idx]) / 1e6 / (target_fps / 30.0))
                    dt_ms = max(1, min(dt_ms, 500))
                else:
                    dt_ms = 33

                cv2.imshow("episode player", frame)
                frame_idx += 1

                decode_ms = int((time.perf_counter() - t0) * 1000)
                wait_ms = max(1, dt_ms - decode_ms)
            else:
                wait_ms = 50  # poll while paused

            key = cv2.waitKey(wait_ms) & 0xFF
            if key == ord("q"):
                next_ep = 0
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("n"):
                next_ep = 1
                break
            elif key == ord("p"):
                next_ep = -1
                break
            elif key == ord("c"):
                cam_idx = (cam_idx + 1) % len(cam_names)
                camera = cam_names[cam_idx]
                requested_cam = camera
                key_path, mode = cameras[camera]
                data = z[key_path]
                n_frames = data.shape[0]
                frame_idx = min(frame_idx, n_frames - 1)
                print(f"  Switched to camera: {camera}")
            elif key == ord("+") or key == ord("="):
                target_fps = min(target_fps * 1.5, 120.0)
                print(f"  speed x{target_fps/30:.1f}")
            elif key == ord("-"):
                target_fps = max(target_fps / 1.5, 1.0)
                print(f"  speed x{target_fps/30:.1f}")

        if next_ep == 0:
            break
        elif next_ep == 1:
            ep_idx += 1
        elif next_ep == -1:
            ep_idx = max(0, ep_idx - 1)
        else:
            # finished episode naturally — auto-advance
            ep_idx += 1

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Play back episode camera recordings")
    parser.add_argument(
        "recording_dir",
        help="Path to recording session directory (e.g. recordings/2026-05-05_1050)",
    )
    parser.add_argument("--episode", type=int, default=0, help="Starting episode index")
    parser.add_argument(
        "--camera",
        default=None,
        help="Camera stream to display (default: first discovered)",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Target playback fps")
    args = parser.parse_args()

    rec_dir = Path(args.recording_dir)
    episode_dirs = sorted(rec_dir.glob("episode_*"))
    if not episode_dirs:
        raise FileNotFoundError(f"No episodes found in {rec_dir}")

    out_dir = rec_dir.parent / f"{rec_dir.name}_visual"
    out_dir.mkdir(exist_ok=True)

    play(episode_dirs, args.episode, args.camera, args.fps, out_dir)


if __name__ == "__main__":
    main()
