"""Report quality metrics for a R3LIVE-recorded trajectory bag.

Reads /aft_mapped_to_init (world_from_lidar) and prints: message count, time
span, accumulated path length, and start-end (return-to-origin) distance.

Usage:
    python tools/verify_r3live_traj.py /path/to/traj.bag [--official-len 247.3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--official-len", type=float, default=None, help="official trajectory length to compare")
    args = parser.parse_args(argv)

    typestore = get_typestore(Stores.ROS1_NOETIC)
    stamps: list[int] = []
    positions: list[np.ndarray] = []
    with Reader(args.bag) as reader:
        connections = [c for c in reader.connections if c.topic == "/aft_mapped_to_init"]
        for connection, _timestamp_ns, raw in reader.messages(connections=connections):
            m = typestore.deserialize_ros1(raw, connection.msgtype)
            stamps.append(int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec))
            positions.append(np.asarray([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z]))
    if len(positions) < 2:
        print(f"ERROR: only {len(positions)} odometry messages in {args.bag}")
        return 1

    stamps = np.asarray(stamps, dtype=np.int64)
    pos = np.asarray(positions)
    order = np.argsort(stamps)
    stamps, pos = stamps[order], pos[order]
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    length = float(steps.sum())
    print(f"{args.bag.name}: {len(pos)} odometry msgs, span {float(stamps[-1]-stamps[0])/1e9:.1f}s")
    print(f"  accumulated length: {length:.1f} m")
    print(f"  start->end distance: {float(np.linalg.norm(pos[-1]-pos[0])):.3f} m (return-to-origin)")
    if args.official_len:
        print(f"  vs official {args.official_len} m: {(length/args.official_len-1)*100:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
