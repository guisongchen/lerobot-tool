# lerobot-tool

Small utilities for working with [LeRobot](https://github.com/huggingface/lerobot) datasets locally.

## Setup

Make sure you have a Python environment with `lerobot` installed **before** running any tool. The conversion tool depends on the official LeRobot package (≥ 0.4.4) and its transitive dependencies (pandas, pyarrow, ffmpeg bindings, etc.).

Example with conda:

```bash
conda activate lerobot        # or any env where `lerobot` is installed
python -c "import lerobot; print(lerobot.__version__)"
```

Example with a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Tools

- `parse_lerobot.py` – minimal, stand-alone reader for LeRobot **v2.x** datasets.
- `convert_lerobot.py` – convert a local LeRobot dataset from **v2.1** to **v3.0**, the format expected by current versions of the `lerobot` package.
- `parse_mcap.py` – inspect MCAP recordings (schemas, channels, message counts, sample decodes).
- `convert_mcap_to_lerobot.py` – convert MCAP recordings to a LeRobot **v3.0** dataset.

## Convert a v2.1 dataset to v3.0

The current `lerobot` release (≥ 0.5.1) expects datasets in the v3.0 format. Loading a v2.1 dataset raises a `BackwardCompatibilityError`.

`convert_lerobot.py` wraps the official LeRobot conversion script but exposes a local-first CLI that leaves the original dataset untouched.

### Usage

```bash
# Basic conversion: writes a new directory next to the input.
python convert_lerobot.py --input-dir data/agibot_2026

# Explicit output directory.
python convert_lerobot.py \
    --input-dir data/agibot_2026 \
    --output-dir data/agibot_2026_v30

# Overwrite a previous conversion attempt.
python convert_lerobot.py \
    --input-dir data/agibot_2026 \
    --output-dir data/agibot_2026_v30 \
    --overwrite

# After installation, the tool is also available as a console script.
convert-lerobot --input-dir data/agibot_2026
```

### Options

| Option | Description |
|--------|-------------|
| `--input-dir`, `-i` | Path to the v2.1 dataset directory (required). |
| `--output-dir`, `-o` | Path for the converted v3.0 dataset. Defaults to `INPUT-DIR_v30`. |
| `--data-file-size-in-mb` | Target size for each output parquet chunk. |
| `--video-file-size-in-mb` | Target size for each output video chunk. |
| `--push-to-hub` | Push the converted dataset to the Hugging Face Hub. |
| `--repo-id` | Hub repo id; required when `--push-to-hub` is set. |
| `--force` | Force conversion even if a v3.0 version already exists on the Hub. |
| `--overwrite` | Replace the output directory if it already exists. |
| `--keep-old` | Keep the temporary `*_old` directory created during conversion. |
| `--verbose`, `-v` | Enable debug logging. |

### What changes between v2.1 and v3.0?

| v2.1 (old) | v3.0 (new) |
|------------|------------|
| `data/chunk-000/episode_000000.parquet` | `data/chunk-000/file_000.parquet` |
| `videos/chunk-000/CAMERA/episode_000000.mp4` | `videos/CAMERA/chunk-000/file_000.mp4` |
| `meta/episodes.jsonl` | `meta/episodes/chunk-000/file_000.parquet` |
| `meta/tasks.jsonl` | `meta/tasks.parquet` |
| `meta/episodes_stats.jsonl` | embedded in `meta/episodes/*.parquet` |
| `total_chunks`, `total_videos` in `info.json` | removed; `data_files_size_in_mb`, `video_files_size_in_mb` added |
| `codebase_version: "v2.1"` | `codebase_version: "v3.0"` |

## Read a v2.x dataset

`parse_lerobot.py` is a lightweight reader that only depends on `pandas`, `numpy`, and `PyAV`.

```bash
python parse_lerobot.py
```

## Inspect MCAP recordings

`parse_mcap.py` prints a summary of one or more MCAP files, including channels, schemas, message counts, and decoded sample messages.

```bash
python parse_mcap.py data/gen_robot/*.mcap
```

## Convert MCAP recordings to LeRobot v3.0

`convert_mcap_to_lerobot.py` turns a directory of `.mcap` files into a LeRobot **v3.0** dataset. Each robot in each file becomes one episode.

```bash
python convert_mcap_to_lerobot.py data/gen_robot --output-dir data/gen_robot_lerobot
```

By default it uses:

- `observation.state`: 21D (eef_pose 7D + magnetic_encoder 1D + base_link pose 7D + downsampled IMU 6D)
- `action`: 7D (next-timestep eef_pose)
- `observation.images.cam0`: RGB video decoded from the h264 camera stream

You can override the task string:

```bash
python convert_mcap_to_lerobot.py data/gen_robot -t "Pick and place the object."
```

After installing the package, the tool is also available as a console script:

```bash
convert-mcap-to-lerobot data/gen_robot --output-dir data/gen_robot_lerobot
```

## Development

Install the package in editable mode in your already-activated environment:

```bash
pip install -e .
convert-lerobot --input-dir data/agibot_2026
```
