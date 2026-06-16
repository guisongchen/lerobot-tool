"""Local-first CLI to convert a LeRobot dataset from v2.1 to v3.0.

This tool is a thin wrapper around the official LeRobot conversion script
(``lerobot.scripts.convert_dataset_v21_to_v30``). The official script is
optimized for Hugging Face Hub workflows; this wrapper exposes a safer,
local-only interface that leaves the original dataset untouched.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from lerobot.datasets.io_utils import load_info
from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

V21 = "v2.1"
V30 = "v3.0"


def _get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a local LeRobot dataset from v2.1 to v3.0."
    )
    parser.add_argument(
        "--input-dir",
        "-i",
        type=Path,
        required=True,
        help="Path to the v2.1 dataset directory (contains meta/, data/, videos/).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Path for the converted v3.0 dataset. Defaults to INPUT-DIR_v30.",
    )
    parser.add_argument(
        "--data-file-size-in-mb",
        type=int,
        default=None,
        help="Target size in MB for each output parquet file. Defaults to LeRobot's default.",
    )
    parser.add_argument(
        "--video-file-size-in-mb",
        type=int,
        default=None,
        help="Target size in MB for each output video file. Defaults to LeRobot's default.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Hub repo id. Only used when --push-to-hub is set.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push the converted dataset to the Hugging Face Hub.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force conversion even if the dataset already has a v3.0 version on the Hub.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="Keep the temporary OUTPUT-DIR_old directory created by the conversion script.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser


def validate_input(input_dir: Path) -> dict[str, Any]:
    """Check that ``input_dir`` looks like a LeRobot v2.1 dataset."""
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    info_path = input_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise ValueError(f"Missing meta/info.json in input directory: {input_dir}")

    info = load_info(input_dir)
    version = info.get("codebase_version", "unknown")
    if version != V21:
        raise ValueError(
            f"Input dataset has codebase version '{version}', expected '{V21}'. "
            "This tool only converts v2.1 datasets to v3.0."
        )

    required_legacy = [
        input_dir / "meta" / "episodes.jsonl",
        input_dir / "meta" / "tasks.jsonl",
        input_dir / "meta" / "episodes_stats.jsonl",
    ]
    missing = [p for p in required_legacy if not p.exists()]
    if missing:
        raise ValueError(
            f"Input dataset is missing required v2.1 metadata files: {missing}"
        )

    return info


def prepare_output(input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    """Copy the input dataset to the output location for in-place conversion."""
    if output_dir.exists():
        if not overwrite:
            raise ValueError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite to replace it."
            )
        if output_dir.is_dir():
            shutil.rmtree(output_dir)
        else:
            output_dir.unlink()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(input_dir, output_dir)


def convert_local(
    input_dir: Path,
    output_dir: Path,
    data_file_size_in_mb: int | None = None,
    video_file_size_in_mb: int | None = None,
    repo_id: str | None = None,
    push_to_hub: bool = False,
    force: bool = False,
    keep_old: bool = False,
) -> None:
    """Run the official LeRobot conversion on a local copy."""
    # The official script needs a repo-id string even for local-only runs.
    repo_id = repo_id or output_dir.name

    # The conversion script always creates a sibling *_old directory. Remove a
    # stale one so it does not confuse a rerun.
    old_root = output_dir.parent / f"{output_dir.name}_old"
    if old_root.is_dir():
        shutil.rmtree(old_root)

    convert_dataset(
        repo_id=repo_id,
        data_file_size_in_mb=data_file_size_in_mb,
        video_file_size_in_mb=video_file_size_in_mb,
        root=output_dir,
        push_to_hub=push_to_hub,
        force_conversion=force,
    )

    # The official script leaves a temporary *_old copy of the v2.1 data.
    if not keep_old and old_root.is_dir():
        shutil.rmtree(old_root)


def main(argv: list[str] | None = None) -> int:
    parser = _get_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = (
        args.output_dir.resolve()
        if args.output_dir
        else input_dir.parent / f"{input_dir.name}_v30"
    )

    try:
        info = validate_input(input_dir)
        logging.info(
            "Converting '%s' (v2.1, %d episodes, %d frames) -> '%s'",
            input_dir,
            info.get("total_episodes", -1),
            info.get("total_frames", -1),
            output_dir,
        )

        prepare_output(input_dir, output_dir, overwrite=args.overwrite)
        convert_local(
            input_dir=input_dir,
            output_dir=output_dir,
            data_file_size_in_mb=args.data_file_size_in_mb,
            video_file_size_in_mb=args.video_file_size_in_mb,
            repo_id=args.repo_id,
            push_to_hub=args.push_to_hub,
            force=args.force,
            keep_old=args.keep_old,
        )

        # Sanity-check the result.
        output_info = load_info(output_dir)
        if output_info.get("codebase_version") != V30:
            raise RuntimeError(
                f"Conversion finished but output version is {output_info.get('codebase_version')!r}"
            )

        logging.info("Conversion complete: '%s' is now v3.0.", output_dir)
        return 0

    except Exception as exc:  # noqa: BLE001
        logging.error("Conversion failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
