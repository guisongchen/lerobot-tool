"""Convert MCAP recordings to a LeRobot v3.0 dataset.

Example:
    python convert_mcap_to_lerobot.py data/gen_robot --output-dir data/gen_robot_lerobot
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
from datasets import Dataset as HFDataset
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError as ProtobufDecodeError
from mcap.reader import SeekingReader
from mcap.records import Channel, Schema

from lerobot.datasets.io_utils import write_episodes, write_info, write_stats, write_tasks


STATE_DIM = 21
ACTION_DIM = 7
VIDEO_FPS = 30
CHUNK_SIZE = 1000  # frames per chunk; kept large for these small recordings
DATA_FILE_SIZE_MB = 100
VIDEO_FILE_SIZE_MB = 200


def _protobuf_decoder(schema: Schema):
    """Build a dynamic protobuf decoder from a schema record."""
    pool = descriptor_pool.DescriptorPool()

    file_set = descriptor_pb2.FileDescriptorSet()
    single_file = descriptor_pb2.FileDescriptorProto()

    try:
        file_set.ParseFromString(schema.data)
        files = list(file_set.file)
    except Exception:  # noqa: BLE001
        files = []

    if not files:
        try:
            single_file.ParseFromString(schema.data)
            files = [single_file]
        except Exception:  # noqa: BLE001
            files = []

    if not files:
        return None

    for file_desc in files:
        pool.Add(file_desc)

    descriptor = pool.FindMessageTypeByName(schema.name)
    return message_factory.GetMessageClass(descriptor)


class McapEpisodeExtractor:
    """Extract synchronized data for one robot from one MCAP file."""

    def __init__(self, mcap_path: Path):
        self.mcap_path = mcap_path
        self.schemas: dict[int, Schema] = {}
        self.channels: dict[int, Channel] = {}
        self.decoders: dict[int, Any] = {}
        self._load_schemas_and_channels()

    def _load_schemas_and_channels(self) -> None:
        with self.mcap_path.open("rb") as f:
            reader = SeekingReader(f)
            summary = reader.get_summary()
            self.schemas = dict(summary.schemas)
            self.channels = dict(summary.channels)

        for sid, schema in self.schemas.items():
            if schema.encoding == "protobuf":
                self.decoders[sid] = _protobuf_decoder(schema)

    def _decode(self, channel_id: int, data: bytes) -> Any:
        schema = self.schemas.get(self.channels[channel_id].schema_id)
        decoder = self.decoders.get(self.channels[channel_id].schema_id)
        if decoder is None:
            return None
        msg = decoder()
        msg.ParseFromString(data)
        return msg

    def _topic_channel(self, topic: str) -> int | None:
        for cid, channel in self.channels.items():
            if channel.topic == topic:
                return cid
        return None

    def extract_robot_episode(self, robot_id: str) -> dict[str, Any]:
        """Return metadata and sensor arrays for one robot episode."""
        topic_prefix = f"/robot{robot_id}"
        topics = {
            "eef_pose": f"{topic_prefix}/vio/eef_pose",
            "robot_info": f"{topic_prefix}/sim/robot_info",
            "encoder": f"{topic_prefix}/sensor/magnetic_encoder",
            "imu": f"{topic_prefix}/sensor/imu",
            "camera": f"{topic_prefix}/sensor/camera0/compressed",
        }

        topic_to_cid = {name: self._topic_channel(topic) for name, topic in topics.items()}
        missing = [name for name, cid in topic_to_cid.items() if cid is None]
        if missing:
            raise ValueError(f"Missing topics for robot{robot_id}: {missing}")

        data: dict[str, list] = {
            "eef_pose": [],
            "robot_info": [],
            "encoder": [],
            "imu": [],
            "camera": [],
        }

        with self.mcap_path.open("rb") as f:
            reader = SeekingReader(f)
            for schema, channel, msg in reader.iter_messages(
                topics=list(topics.values()), log_time_order=True
            ):
                for name, cid in topic_to_cid.items():
                    if channel.id == cid:
                        decoded = self._decode(channel.id, msg.data)
                        data[name].append((msg.log_time, decoded))
                        break

        for name in data:
            data[name].sort(key=lambda x: x[0])

        if not data["eef_pose"]:
            raise ValueError(f"No eef_pose messages found for robot{robot_id}")

        master_ts = np.array([t for t, _ in data["eef_pose"]], dtype=np.int64)
        master_dt = master_ts / 1e9

        eef_poses = np.array([_pose_to_array(d) for _, d in data["eef_pose"]], dtype=np.float64)
        base_link_poses = np.array(
            [_base_link_pose_to_array(d) for _, d in data["robot_info"]], dtype=np.float64
        )

        encoder_ts = np.array([t for t, _ in data["encoder"]], dtype=np.int64)
        encoder_vals = np.array([d.value for _, d in data["encoder"]])

        imu_ts = np.array([t for t, _ in data["imu"]], dtype=np.int64)
        imu_vals = np.array([_imu_to_array(d) for _, d in data["imu"]], dtype=np.float64)

        encoder_aligned = _nearest_align(master_ts, encoder_ts, encoder_vals)
        imu_aligned = _nearest_align(master_ts, imu_ts, imu_vals)

        states = np.concatenate(
            [
                eef_poses,
                encoder_aligned[:, None],
                base_link_poses,
                imu_aligned,
            ],
            axis=1,
        ).astype(np.float32)

        actions = np.roll(eef_poses, -1, axis=0)
        actions[-1] = eef_poses[-1]
        actions = actions.astype(np.float32)

        camera_ts = np.array([t for t, _ in data["camera"]], dtype=np.int64)
        selected_indices = _nearest_indices(master_ts, camera_ts)

        return {
            "robot_id": robot_id,
            "file": self.mcap_path.name,
            "mcap_path": self.mcap_path,
            "timestamps": master_ts,
            "seconds": (master_dt - master_dt[0]).astype(np.float32),
            "states": states,
            "actions": actions,
            "camera_topic": topics["camera"],
            "camera_timestamps": camera_ts,
            "selected_frame_indices": selected_indices,
        }


def _pose_to_array(msg: Any) -> np.ndarray:
    p = msg.pose.position
    q = msg.pose.orientation
    return np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float64)


def _base_link_pose_to_array(msg: Any) -> np.ndarray:
    base = msg.base_link
    if not base.ListFields():
        return np.zeros(7, dtype=np.float64)
    t = base.transform.position
    q = base.transform.orientation
    return np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w], dtype=np.float64)


def _imu_to_array(msg: Any) -> np.ndarray:
    a = msg.angular_velocity
    l = msg.linear_acceleration
    return np.array([a.x, a.y, a.z, l.x, l.y, l.z], dtype=np.float64)


def _nearest_align(master_ts: np.ndarray, sensor_ts: np.ndarray, sensor_vals: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(sensor_ts, master_ts)
    idx = np.clip(idx, 1, len(sensor_ts) - 1)
    left = sensor_ts[idx - 1]
    right = sensor_ts[idx]
    mask = master_ts - left <= right - master_ts
    chosen = idx - np.where(mask, 1, 0)
    return sensor_vals[chosen]


def _nearest_indices(master_ts: np.ndarray, frame_ts: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(frame_ts, master_ts)
    idx = np.clip(idx, 1, len(frame_ts) - 1)
    left = frame_ts[idx - 1]
    right = frame_ts[idx]
    mask = master_ts - left <= right - master_ts
    return idx - np.where(mask, 1, 0)


def _write_video_streaming(
    episodes: list[dict[str, Any]],
    output_path: Path,
    fps: float = VIDEO_FPS,
) -> tuple[int, int, int]:
    """Decode selected camera frames from each episode and stream them to one MP4."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Probe dimensions from the first selected frame.
    first_ep = episodes[0]
    first_idx = int(first_ep["selected_frame_indices"][0])
    probe_frame = _decode_single_frame(first_ep["mcap_path"], first_ep["camera_topic"], first_idx)
    height, width = probe_frame.shape[:2]

    container = av.open(str(output_path), mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    total_written = 0
    for ep in episodes:
        selected = set(int(i) for i in ep["selected_frame_indices"])
        logging.debug(
            "Streaming %d selected frames from %s robot%s",
            len(selected),
            ep["file"],
            ep["robot_id"],
        )
        for frame_arr in _decode_selected_frames(ep["mcap_path"], ep["camera_topic"], selected):
            frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
            total_written += 1

    for packet in stream.encode():
        container.mux(packet)
    container.close()

    return total_written, height, width


def _decode_single_frame(mcap_path: Path, topic: str, target_index: int) -> np.ndarray:
    """Decode one camera frame by index."""
    for frame_arr in _decode_selected_frames(mcap_path, topic, {target_index}):
        return frame_arr
    raise RuntimeError(f"Could not decode frame {target_index} from {topic}")


def _decode_selected_frames(mcap_path: Path, topic: str, selected_indices: set[int]):
    """Yield decoded RGB frames for the requested indices only."""
    raw_parts: list[bytes] = []
    with mcap_path.open("rb") as f:
        reader = SeekingReader(f)
        summary = reader.get_summary()
        schemas = dict(summary.schemas)
        channels = dict(summary.channels)
        cid = next(c.id for c in channels.values() if c.topic == topic)
        schema = schemas[channels[cid].schema_id]
        decoder = _protobuf_decoder(schema)

        for _, channel, msg in reader.iter_messages(topics=[topic], log_time_order=True):
            if channel.id != cid:
                continue
            m = decoder()
            m.ParseFromString(msg.data)
            raw_parts.append(m.data)

    raw = b"".join(raw_parts)
    container = av.open(BytesIO(raw), format="h264")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    frame_index = 0
    for packet in container.demux(stream):
        for frame in packet.decode():
            if frame_index in selected_indices:
                yield frame.to_ndarray(format="rgb24")
            frame_index += 1

    container.close()


def _build_info(
    total_episodes: int,
    total_frames: int,
    video_shape: tuple[int, int, int],
    task: str,
) -> dict[str, Any]:
    height, width, _ = video_shape
    state_fields = {
        "state/eef_pose/position": {"description": "End-effector position (x, y, z)", "dimensions": 3, "indices": [0, 1, 2]},
        "state/eef_pose/orientation": {"description": "End-effector orientation quaternion (x, y, z, w)", "dimensions": 4, "indices": [3, 4, 5, 6]},
        "state/magnetic_encoder": {"description": "Magnetic encoder value", "dimensions": 1, "indices": [7]},
        "state/base_link/position": {"description": "Base link position (x, y, z)", "dimensions": 3, "indices": [8, 9, 10]},
        "state/base_link/orientation": {"description": "Base link orientation quaternion (x, y, z, w)", "dimensions": 4, "indices": [11, 12, 13, 14]},
        "state/imu/angular_velocity": {"description": "IMU angular velocity (x, y, z)", "dimensions": 3, "indices": [15, 16, 17]},
        "state/imu/linear_acceleration": {"description": "IMU linear acceleration (x, y, z)", "dimensions": 3, "indices": [18, 19, 20]},
    }
    action_fields = {
        "action/eef_pose/position": {"description": "Target end-effector position (x, y, z)", "dimensions": 3, "indices": [0, 1, 2]},
        "action/eef_pose/orientation": {"description": "Target end-effector orientation quaternion (x, y, z, w)", "dimensions": 4, "indices": [3, 4, 5, 6]},
    }

    return {
        "codebase_version": "v3.0",
        "robot_type": "das_gripper",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": CHUNK_SIZE,
        "fps": VIDEO_FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.images.cam0": {
                "dtype": "video",
                "video_info": {
                    "video.is_depth_map": False,
                    "video.fps": float(VIDEO_FPS),
                    "video.codec": "libx264",
                    "video.pix_fmt": "yuv420p",
                    "has_audio": False,
                },
                "shape": [height, width, 3],
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [STATE_DIM],
                "field_descriptions": state_fields,
                "fps": VIDEO_FPS,
            },
            "action": {
                "dtype": "float32",
                "shape": [ACTION_DIM],
                "field_descriptions": action_fields,
                "fps": VIDEO_FPS,
            },
            "episode_index": {"dtype": "int64", "shape": [1], "names": None, "fps": VIDEO_FPS},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None, "fps": VIDEO_FPS},
            "index": {"dtype": "int64", "shape": [1], "names": None, "fps": VIDEO_FPS},
            "task_index": {"dtype": "int64", "shape": [1], "names": None, "fps": VIDEO_FPS},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None, "fps": VIDEO_FPS},
        },
        "data_version": "v0.1.5",
        "data_files_size_in_mb": DATA_FILE_SIZE_MB,
        "video_files_size_in_mb": VIDEO_FILE_SIZE_MB,
    }


def _compute_stats(df: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for col in df.columns:
        if col in ("episode_index", "frame_index", "index", "task_index"):
            stats[col] = {
                "min": [int(df[col].min())],
                "max": [int(df[col].max())],
                "mean": [float(df[col].mean())],
                "std": [float(df[col].std())],
                "count": [int(df[col].count())],
            }
        elif col == "timestamp":
            stats[col] = {
                "min": [float(df[col].min())],
                "max": [float(df[col].max())],
                "mean": [float(df[col].mean())],
                "std": [float(df[col].std())],
                "count": [int(df[col].count())],
            }
        elif col in ("observation.state", "action"):
            arr = np.stack(df[col].values)
            stats[col] = {
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "count": [int(len(arr))],
            }
        elif info["features"][col]["dtype"] == "video":
            stats[col] = {
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[0.0]], [[0.0]], [[0.0]]],
                "mean": [[[float("nan")]], [[float("nan")]], [[float("nan")]]],
                "std": [[[float("nan")]], [[float("nan")]], [[float("nan")]]],
                "count": [0],
            }
    return stats


def convert_mcap_to_lerobot(
    input_dir: Path,
    output_dir: Path,
    task: str = "Perform the recorded manipulation task.",
    overwrite: bool = False,
) -> None:
    """Convert all MCAP files in ``input_dir`` to a LeRobot v3.0 dataset."""
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite.")
        shutil.rmtree(output_dir)

    mcap_files = sorted(input_dir.glob("*.mcap"))
    if not mcap_files:
        raise ValueError(f"No .mcap files found in {input_dir}")

    logging.info("Found %d MCAP files in %s", len(mcap_files), input_dir)

    episodes: list[dict[str, Any]] = []
    for mcap_file in mcap_files:
        extractor = McapEpisodeExtractor(mcap_file)
        for robot_id in ("0", "1"):
            logging.info("Extracting robot%s from %s", robot_id, mcap_file.name)
            episodes.append(extractor.extract_robot_episode(robot_id))

    total_episodes = len(episodes)
    total_frames = sum(len(ep["timestamps"]) for ep in episodes)

    # Build data rows.
    data_rows: list[dict[str, Any]] = []
    episode_meta_rows: list[dict[str, Any]] = []
    video_key = "observation.images.cam0"

    global_frame_index = 0
    for episode_index, ep in enumerate(episodes):
        n_frames = len(ep["timestamps"])

        for i in range(n_frames):
            data_rows.append(
                {
                    "observation.state": ep["states"][i],
                    "action": ep["actions"][i],
                    "episode_index": np.int64(episode_index),
                    "frame_index": np.int64(i),
                    "index": np.int64(global_frame_index + i),
                    "task_index": np.int64(0),
                    "timestamp": ep["seconds"][i],
                }
            )

        episode_meta_rows.append(
            {
                "episode_index": np.int64(episode_index),
                "data/chunk_index": np.int64(0),
                "data/file_index": np.int64(0),
                "dataset_from_index": np.int64(global_frame_index),
                "dataset_to_index": np.int64(global_frame_index + n_frames - 1),
                f"videos/{video_key}/chunk_index": np.int64(0),
                f"videos/{video_key}/file_index": np.int64(0),
                f"videos/{video_key}/from_timestamp": float(ep["seconds"][0]),
                f"videos/{video_key}/to_timestamp": float(ep["seconds"][-1]),
            }
        )

        global_frame_index += n_frames

    data_df = pd.DataFrame(data_rows)
    data_path = output_dir / "data" / "chunk-000" / "file-000.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_df.to_parquet(data_path, engine="pyarrow")

    # Write video by streaming selected frames from each episode.
    video_path = output_dir / "videos" / video_key / "chunk-000" / "file-000.mp4"
    total_video_frames, height, width = _write_video_streaming(episodes, video_path)
    logging.info("Wrote %d video frames to %s", total_video_frames, video_path)

    if total_video_frames != total_frames:
        logging.warning(
            "Mismatch: %d data frames but %d video frames written",
            total_frames,
            total_video_frames,
        )

    # Tasks.
    tasks_df = pd.DataFrame({"task_index": [np.int64(0)], "task": [task]})
    write_tasks(tasks_df, output_dir)

    # Episodes metadata.
    episodes_df = pd.DataFrame(episode_meta_rows)
    episodes_df["meta/episodes/chunk_index"] = np.int64(0)
    episodes_df["meta/episodes/file_index"] = np.int64(0)
    episodes_hf = HFDataset.from_pandas(episodes_df)
    write_episodes(episodes_hf, output_dir)

    # Info.
    info = _build_info(total_episodes, total_frames, (height, width, 3), task)
    write_info(info, output_dir)

    # Stats.
    stats = _compute_stats(data_df, info)
    write_stats(stats, output_dir)

    logging.info(
        "Conversion complete: %d episodes, %d frames -> %s",
        total_episodes,
        total_frames,
        output_dir,
    )


def _get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert MCAP files to a LeRobot v3.0 dataset.")
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing .mcap files.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Output directory. Defaults to INPUT-DIR_lerobot.",
    )
    parser.add_argument(
        "--task",
        "-t",
        type=str,
        default="Perform the recorded manipulation task.",
        help="Task description to store in the dataset.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _get_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    input_dir = args.input_dir.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir else input_dir.parent / f"{input_dir.name}_lerobot"
    )

    try:
        convert_mcap_to_lerobot(
            input_dir=input_dir,
            output_dir=output_dir,
            task=args.task,
            overwrite=args.overwrite,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        logging.error("Conversion failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
