"""Report length/closure metrics for a FAST-LIO2 trajectory bag (/Odometry).

For cross-checking R3LIVE vs FAST-LIO2 trajectory lengths on the same bag.

Usage:
    python tools/verify_fastlio_traj.py /path/to/traj.bag [--official-len 247.3]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--official-len", type=float, default=None)
    args = parser.parse_args(argv)

    typestore = get_typestore(Stores.ROS1_NOETIC)
    pos: list[np.ndarray] = []
    with Reader(args.bag) as reader:
        for topic in ("/Odometry", "/aft_mapped_to_init"):
            conns = [c for c in reader.connections if c.topic == topic]
            if conns:
                break
        for connection, _t, raw in reader.messages(connections=conns):
            m = typestore.deserialize_ros1(raw, connection.msgtype)
            pos.append(np.asarray([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z]))
    if len(pos) < 2:
        print(f"ERROR: only {len(pos)} odometry messages in {args.bag}")
        return 1
    p = np.asarray(pos)
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    print(f"{args.bag.name}: {len(p)} odometry msgs")
    print(f"  accumulated length: {length:.1f} m")
    print(f"  start->end distance: {float(np.linalg.norm(p[-1]-p[0])):.3f} m (return-to-origin)")
    if args.official_len:
        print(f"  vs official {args.official_len} m: {(length/args.official_len-1)*100:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
