"""Minimal parser for LeRobot v2.x format datasets stored locally.

Example dataset layout (already present under `data/agibot_2026`):

    data/agibot_2026/
    ├── meta/
    │   ├── info.json              # dataset metadata + feature schema
    │   ├── episodes.jsonl         # one line per episode
    │   ├── tasks.jsonl            # one line per task
    │   └── episodes_stats.jsonl   # per-episode statistics
    ├── data/
    │   └── chunk-000/
    │       ├── episode_000000.parquet
    │       ├── episode_000001.parquet
    │       └── ...
    └── videos/
        └── chunk-000/
            ├── observation.images.head_right_fisheye/
            │   ├── episode_000000.mp4
            │   └── ...
            └── ... (one sub-dir per video feature)

The parquet files contain non-image features such as `observation.state`,
`action`, `episode_index`, `frame_index`, `index`, `task_index`, `timestamp`.
Images are stored as separate MP4 videos under `videos/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd


class LeRobotDataset:
    """Small stand-alone parser for a local LeRobot dataset.

    It does not depend on the `lerobot` package, only on pandas, numpy and
    PyAV (which wraps the system FFmpeg) for video decoding.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta_dir = self.root / "meta"

        with open(self.meta_dir / "info.json") as f:
            self.info: dict[str, Any] = json.load(f)

        self.episodes = pd.read_json(self.meta_dir / "episodes.jsonl", lines=True)
        self.tasks = pd.read_json(self.meta_dir / "tasks.jsonl", lines=True)

        stats_path = self.meta_dir / "episodes_stats.jsonl"
        self.episodes_stats = (
            pd.read_json(stats_path, lines=True) if stats_path.exists() else None
        )

        self.features = self.info["features"]
        self.video_keys = [
            name for name, feat in self.features.items() if feat["dtype"] == "video"
        ]
        self.fps = self.info.get("fps", 30)

    def __len__(self) -> int:
        return len(self.episodes)

    def episode_parquet_path(self, episode_index: int) -> Path:
        chunk = episode_index // self.info["chunks_size"]
        return (
            self.root
            / "data"
            / f"chunk-{chunk:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )

    def episode_video_path(self, episode_index: int, video_key: str) -> Path:
        chunk = episode_index // self.info["chunks_size"]
        return (
            self.root
            / "videos"
            / f"chunk-{chunk:03d}"
            / video_key
            / f"episode_{episode_index:06d}.mp4"
        )

    def load_episode(self, episode_index: int) -> pd.DataFrame:
        """Load the parquet data for one episode.

        Returns a DataFrame where array columns (`observation.state`, `action`)
        store 1-D numpy arrays per row.
        """
        return pd.read_parquet(self.episode_parquet_path(episode_index))

    def read_video_frames(
        self,
        episode_index: int,
        video_key: str,
        frame_indices: list[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Decode video frames for a given episode and camera.

        Parameters
        ----------
        episode_index:
            Which episode to load.
        video_key:
            Feature name, e.g. ``"observation.images.top_head"``.
        frame_indices:
            Optional list of frame indices to return. If ``None``, all frames
            are returned.

        Returns
        -------
        frames:
            Array of shape ``(N, H, W, C)`` with dtype ``uint8``.
        """
        path = str(self.episode_video_path(episode_index, video_key))

        container = av.open(path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        frames: list[np.ndarray] = []
        if frame_indices is None:
            for packet in container.demux(stream):
                for frame in packet.decode():
                    frames.append(frame.to_ndarray(format="rgb24"))
        else:
            # Seek to the nearest keyframe before the first requested frame,
            # then decode until we have collected every requested frame.
            sorted_indices = sorted(frame_indices)
            target_set = set(frame_indices)
            collected: dict[int, np.ndarray] = {}

            first_idx = sorted_indices[0]
            time_base = stream.time_base
            fps = stream.average_rate
            if fps is None:
                fps = self.fps
            # Seek timestamp in stream time_base units.
            seek_pts = max(0, int(first_idx / float(fps) / time_base))
            container.seek(seek_pts, stream=stream)

            current_idx = first_idx
            for packet in container.demux(stream):
                for frame in packet.decode():
                    if current_idx in target_set:
                        collected[current_idx] = frame.to_ndarray(format="rgb24")
                    current_idx += 1
                    if len(collected) == len(target_set):
                        container.close()
                        return np.stack([collected[i] for i in frame_indices])

        container.close()
        return np.stack(frames)

    def get_state_slice(
        self, episode_index: int, field: str
    ) -> tuple[np.ndarray, list[str]]:
        """Return a specific slice of ``observation.state`` across the episode.

        Parameters
        ----------
        episode_index:
            Episode to load.
        field:
            Field description key, e.g. ``"state/joint/position"``.

        Returns
        -------
        values:
            Array of shape ``(episode_length, dim)``.
        names:
            List of dimension names if available, otherwise empty strings.
        """
        df = self.load_episode(episode_index)
        desc = self.features["observation.state"]["field_descriptions"][field]
        indices = desc["indices"]
        dims = desc["dimensions"]

        state = np.stack(df["observation.state"].values)  # (T, 193)
        values = state[:, indices]

        # LeRobot schema does not always provide per-dimension names.
        names = [f"{field}_{i}" for i in range(dims)]
        return values, names


def main() -> None:
    root = Path(__file__).parent / "data" / "agibot_2026"
    ds = LeRobotDataset(root)

    print("Dataset:", root)
    print("Robot type:", ds.info["robot_type"])
    print("Episodes:", len(ds))
    print("Total frames:", ds.info["total_frames"])
    print("FPS:", ds.fps)
    print("Video keys:", ds.video_keys)
    print()

    # 1. Load parquet data for episode 0.
    ep_idx = 0
    df = ds.load_episode(ep_idx)
    print(f"Episode {ep_idx} parquet shape: {df.shape}")
    print("Columns:", df.columns.tolist())
    print("First timestamp:", df["timestamp"].iloc[0])
    print("Last timestamp:", df["timestamp"].iloc[-1])
    print()

    # 2. Extract a specific state field.
    joint_pos, _ = ds.get_state_slice(ep_idx, "state/joint/position")
    print(f"state/joint/position shape: {joint_pos.shape}")
    print("First frame joint positions:", joint_pos[0])
    print()

    # 3. Read video frames for a camera.
    video_key = "observation.images.top_head"
    frames = ds.read_video_frames(ep_idx, video_key, frame_indices=[0, 100, 200])
    print(f"{video_key} frames shape: {frames.shape}, dtype: {frames.dtype}")


if __name__ == "__main__":
    main()
