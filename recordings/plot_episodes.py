"""
Plot per-episode robot statistics across all episodes.
Usage:
    python plot_episodes.py [recording_dir]
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import zarr

JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]


def load_episode_stats(episode_path: Path) -> dict:
    z = zarr.open(str(episode_path), mode="r")

    ts = z["steps/timestamp_ns"][:]
    duration = (ts[-1] - ts[0]) / 1e9

    position = z["topics/xarm__joint_states/position"][:]   # (T, 7)
    velocity = z["topics/xarm__joint_states/velocity"][:]
    effort = z["topics/xarm__joint_states/effort"][:]
    gripper = np.array([json.loads(g)["data"][0] for g in z["topics/xgym__gripper/json"][:]])

    return dict(
        duration=duration,
        pos_mean=position.mean(axis=0),
        pos_std=position.std(axis=0),
        pos_range=position.max(axis=0) - position.min(axis=0),
        vel_max=np.abs(velocity).max(axis=0),
        effort_max=np.abs(effort).max(axis=0),
        gripper_min=gripper.min(),
        gripper_max=gripper.max(),
        gripper_mean=gripper.mean(),
    )


def main():
    parser = argparse.ArgumentParser(description="Plot per-episode robot statistics")
    parser.add_argument(
        "recording_dir",
        help="Path to recording session directory (e.g. recordings/2026-05-05_1050)",
    )
    args = parser.parse_args()

    rec_dir = Path(args.recording_dir)
    episode_dirs = sorted(rec_dir.glob("episode_*"))
    if not episode_dirs:
        raise FileNotFoundError(f"No episodes found in {rec_dir}")

    stats = [load_episode_stats(ep) for ep in episode_dirs]
    episodes = np.arange(len(stats))
    ep_labels = [ep.name.replace("episode_0*", "") for ep in episode_dirs]
    ep_labels = [str(i) for i in range(len(episode_dirs))]

    colors = plt.cm.tab10(np.linspace(0, 1, 7))

    fig, axes = plt.subplots(4, 1, figsize=(12, 14))
    fig.suptitle(f"Per-Episode Statistics — {rec_dir.name}", fontsize=13)

    # --- Joint position range ---
    ax = axes[0]
    pos_range = np.array([s["pos_range"] for s in stats])   # (N_ep, 7)
    for i, name in enumerate(JOINT_NAMES):
        ax.plot(episodes, pos_range[:, i], marker="o", color=colors[i], label=name)
    ax.set_title("Joint Position Range per Episode (rad)")
    ax.set_ylabel("Range (rad)")
    ax.legend(ncol=7, fontsize=8, loc="upper right")
    ax.set_xticks(episodes)
    ax.set_xticklabels(ep_labels)
    ax.grid(True, alpha=0.3)

    # --- Peak joint velocity ---
    ax = axes[1]
    vel_max = np.array([s["vel_max"] for s in stats])        # (N_ep, 7)
    for i, name in enumerate(JOINT_NAMES):
        ax.plot(episodes, vel_max[:, i], marker="o", color=colors[i], label=name)
    ax.set_title("Peak Joint Velocity per Episode (rad/s)")
    ax.set_ylabel("|vel| max (rad/s)")
    ax.set_xticks(episodes)
    ax.set_xticklabels(ep_labels)
    ax.grid(True, alpha=0.3)

    # --- Gripper range ---
    ax = axes[2]
    grip_min = np.array([s["gripper_min"] for s in stats])
    grip_max = np.array([s["gripper_max"] for s in stats])
    grip_mean = np.array([s["gripper_mean"] for s in stats])
    ax.fill_between(episodes, grip_min, grip_max, alpha=0.25, color="steelblue", label="min/max")
    ax.plot(episodes, grip_mean, marker="o", color="steelblue", label="mean")
    ax.set_title("Gripper Position per Episode")
    ax.set_ylabel("Gripper (0=closed, 1=open)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_xticks(episodes)
    ax.set_xticklabels(ep_labels)
    ax.grid(True, alpha=0.3)

    # --- Episode duration ---
    ax = axes[3]
    durations = np.array([s["duration"] for s in stats])
    ax.bar(episodes, durations, color="slategray", alpha=0.7)
    ax.set_title("Episode Duration (s)")
    ax.set_ylabel("Duration (s)")
    ax.set_xlabel("Episode")
    ax.set_xticks(episodes)
    ax.set_xticklabels(ep_labels)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_dir = rec_dir.parent / f"{rec_dir.name}_visual"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "episodes_plot.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
