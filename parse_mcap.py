"""Minimal parser for MCAP files.

This script inspects one or more MCAP recordings and prints a concise summary:
channels/topics, schemas, message counts, time span, and a decoded sample from
each topic.

It supports:
- protobuf-encoded messages (via the schema embedded in the MCAP)
- ros2msg-encoded messages (via ``mcap_ros2``)
- json-encoded messages
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError as ProtobufDecodeError
from mcap.reader import SeekingReader
from mcap.records import Channel, Schema
from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory


def _format_time(nsec: int) -> str:
    """Convert nanoseconds since epoch to an ISO-8601 UTC string."""
    dt = datetime.fromtimestamp(nsec / 1e9, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds")


def _protobuf_decoder(schema: Schema):
    """Build a dynamic protobuf decoder from a schema record.

    The schema data is expected to be a serialized
    ``google.protobuf.FileDescriptorSet`` (or a single ``FileDescriptorProto``).
    """
    pool = descriptor_pool.DescriptorPool()

    # Some writers emit a full FileDescriptorSet; others emit a single
    # FileDescriptorProto. Try both.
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

    # The schema name is a fully-qualified protobuf message type.
    descriptor = pool.FindMessageTypeByName(schema.name)
    return message_factory.GetMessageClass(descriptor)


def _decode_protobuf(cls: Any, data: bytes) -> dict[str, Any]:
    """Decode protobuf bytes into a JSON-serializable dict."""
    msg = cls()
    msg.ParseFromString(data)

    def convert(value: Any) -> Any:
        if isinstance(value, bytes):
            return f"<bytes len={len(value)}>"
        if hasattr(value, "ListFields"):
            return {field.name: convert(getattr(value, field.name)) for field, _ in value.ListFields()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        return value

    return convert(msg)


def _ros_msg_to_dict(msg: Any) -> Any:
    """Best-effort conversion of a ROS 2 message to a JSON-serializable dict."""
    if hasattr(msg, "get_fields_and_field_types"):
        return {
            field: _ros_msg_to_dict(getattr(msg, field))
            for field in msg.get_fields_and_field_types().keys()
        }
    if isinstance(msg, (list, tuple)):
        return [_ros_msg_to_dict(v) for v in msg]
    if isinstance(msg, bytes):
        return f"<bytes len={len(msg)}>"
    return msg


def _summarize_file(path: Path, decode_samples: bool = True) -> dict[str, Any]:
    """Return a structured summary of an MCAP file."""
    summary = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "schemas": {},
        "channels": {},
        "messages": 0,
        "first_log_time": None,
        "last_log_time": None,
        "samples": {},
    }

    ros2_decoder_factory = Ros2DecoderFactory()

    with path.open("rb") as f:
        reader = SeekingReader(f)

        header = reader.get_header()
        summary["profile"] = header.profile
        summary["library"] = header.library

        file_summary = reader.get_summary()
        schemas: dict[int, Schema] = dict(file_summary.schemas)
        channels: dict[int, Channel] = dict(file_summary.channels)

        for sid, schema in schemas.items():
            summary["schemas"][sid] = {
                "id": schema.id,
                "name": schema.name,
                "encoding": schema.encoding,
                "data_size": len(schema.data),
            }

        for cid, channel in channels.items():
            summary["channels"][cid] = {
                "id": channel.id,
                "topic": channel.topic,
                "message_encoding": channel.message_encoding,
                "schema_id": channel.schema_id,
                "schema_name": schemas.get(channel.schema_id, Schema(0, "", "", b"")).name,
                "metadata": channel.metadata,
            }

        first_ts: int | None = None
        last_ts: int | None = None
        counts: dict[int, int] = {cid: 0 for cid in channels}

        # First pass: statistics and collect one sample message per channel.
        samples: dict[int, bytes] = {}
        for schema, channel, msg in reader.iter_messages():
            counts[msg.channel_id] = counts.get(msg.channel_id, 0) + 1
            if first_ts is None or msg.log_time < first_ts:
                first_ts = msg.log_time
            if last_ts is None or msg.log_time > last_ts:
                last_ts = msg.log_time
            if msg.channel_id not in samples:
                samples[msg.channel_id] = msg.data

        summary["messages"] = sum(counts.values())
        summary["first_log_time"] = _format_time(first_ts) if first_ts is not None else None
        summary["last_log_time"] = _format_time(last_ts) if last_ts is not None else None
        for cid, count in counts.items():
            summary["channels"][cid]["message_count"] = count

        if not decode_samples:
            return summary

        # Second pass: decode one sample per channel.
        for cid, data in samples.items():
            channel = channels[cid]
            schema = schemas.get(channel.schema_id)
            decoded: dict[str, Any] | str = {"error": "No decoder attempted"}

            try:
                if channel.message_encoding == "protobuf" and schema is not None:
                    cls = _protobuf_decoder(schema)
                    if cls is not None:
                        decoded = _decode_protobuf(cls, data)
                    else:
                        decoded = {"error": "Could not build protobuf decoder", "schema": schema.name}
                elif channel.message_encoding == "ros2msg" and schema is not None:
                    decoder = ros2_decoder_factory.decoder_for("", schema)
                    if decoder is not None:
                        decoded = _ros_msg_to_dict(decoder.decode(data))
                    else:
                        decoded = {"error": "No ROS 2 decoder available for schema", "schema": schema.name}
                elif channel.message_encoding == "json":
                    decoded = json.loads(data.decode("utf-8"))
                else:
                    decoded = {
                        "encoding": channel.message_encoding,
                        "size_bytes": len(data),
                        "preview_bytes": data[:128].hex(" "),
                    }
            except (ProtobufDecodeError, Exception) as exc:  # noqa: BLE001
                decoded = {"error": str(exc), "size_bytes": len(data)}

            summary["samples"][channel.topic] = decoded

    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 70)
    print(f"File: {summary['path']}")
    print(f"Size: {summary['size_bytes'] / (1024 * 1024):.2f} MB")
    print(f"Profile: {summary.get('profile', '')!r}")
    print(f"Library: {summary.get('library', '')!r}")
    print(f"Total messages: {summary['messages']}")
    if summary["first_log_time"]:
        print(f"Time span: {summary['first_log_time']} -> {summary['last_log_time']}")

    print("\nSchemas:")
    for sid, schema in summary["schemas"].items():
        print(f"  [{sid}] {schema['name']} ({schema['encoding']}, {schema['data_size']} bytes)")

    print("\nChannels:")
    for cid, channel in summary["channels"].items():
        print(
            f"  [{cid}] {channel['topic']} | "
            f"encoding={channel['message_encoding']} | "
            f"schema={channel['schema_name']} | "
            f"messages={channel.get('message_count', '?')}"
        )
        if channel["metadata"]:
            print(f"        metadata: {channel['metadata']}")

    if summary["samples"]:
        print("\nSample messages (first message on each topic):")
        for topic, sample in summary["samples"].items():
            print(f"  --- {topic} ---")
            print(json.dumps(sample, indent=4, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect MCAP files.")
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="One or more MCAP files to parse.",
    )
    parser.add_argument(
        "--no-decode",
        action="store_true",
        help="Skip decoding sample messages; only print metadata.",
    )
    args = parser.parse_args(argv)

    for path in args.paths:
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr)
            return 1
        summary = _summarize_file(path, decode_samples=not args.no_decode)
        _print_summary(summary)

    return 0


if __name__ == "__main__":
    sys.exit(main())
