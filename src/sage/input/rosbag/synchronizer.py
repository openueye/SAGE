"""One-candidate frame association shared by the online ROSBAG adapter."""

from __future__ import annotations

from dataclasses import dataclass

import bisect
import numpy as np

from .reader import MessageLocator


@dataclass(frozen=True, eq=False)
class AssociatedFrame:
    """One candidate image with everything resolved except pixels and points."""

    candidate_index: int
    timestamp_ns: int
    image: MessageLocator
    lidar: MessageLocator
    reference_from_camera: np.ndarray
    reference_from_lidar: np.ndarray | None
    lidar_skew_ns: int
    pose_bracket_ns: tuple[int, int]


def _associate_lidar(
    events: tuple[MessageLocator, ...],
    timestamps: list[int],
    anchor_ns: int,
    *,
    policy: str,
    max_skew_ns: int,
) -> MessageLocator | None:
    index = bisect.bisect_right(timestamps, anchor_ns)
    if policy == "latest_not_after_anchor":
        candidate = events[index - 1] if index else None
    else:
        options = [events[position] for position in (index - 1, index) if 0 <= position < len(events)]
        candidate = min(
            options,
            key=lambda event: (abs(event.effective_timestamp_ns - anchor_ns), event.shard_index, event.row_id),
        ) if options else None
    if candidate is None:
        return None
    if abs(candidate.effective_timestamp_ns - anchor_ns) > max_skew_ns:
        return None
    return candidate


__all__ = ["AssociatedFrame"]
