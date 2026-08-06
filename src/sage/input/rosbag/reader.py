"""Bag access: shard discovery, one indexing pass, on-demand payload fetch.

The index keeps only event metadata (effective timestamp and row locator) plus
the fully parsed odometry track, which is small. Cloud and image payloads stay
on disk until a frame actually needs them, so a multi-gigabyte bag never has to
fit in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from collections import OrderedDict
from collections.abc import Iterator

from .decoder import (
    SUPPORTED_IMAGE_TYPES,
    SUPPORTED_LIDAR_TYPES,
    SUPPORTED_ODOMETRY_TYPES,
    header_timestamp_ns,
    parse_header,
    parse_odometry,
    parse_pointcloud2_prefix,
    pointcloud_layout,
)


# Enough for a PointCloud2 header plus a generous field table; a cloud with a
# field list longer than this is not something we should silently accept.
_CLOUD_PREFIX_BYTES = 2048
_IMAGE_PREFIX_BYTES = 512

SUPPORTED_TYPES_BY_ROLE = {
    "lidar": SUPPORTED_LIDAR_TYPES,
    "image": SUPPORTED_IMAGE_TYPES,
    "odometry": SUPPORTED_ODOMETRY_TYPES,
}


@dataclass(frozen=True)
class MessageLocator:
    """Where a message lives and when it happened, without its payload."""

    effective_timestamp_ns: int
    header_timestamp_ns: int
    shard_index: int
    topic_id: int
    row_id: int

    @property
    def message_id(self) -> str:
        return f"{self.shard_index:03d}-{self.row_id:09d}"


@dataclass(frozen=True)
class OnlineMessage:
    """One declared-topic record in effective header-time order."""

    role: str
    locator: MessageLocator
    payload: bytes
    header: dict[str, object]


def bag_shards(root: Path) -> tuple[Path, ...]:
    """Shards in metadata-declared order; declaration order is the bag's truth."""
    metadata = root / "metadata.yaml"
    if not metadata.is_file():
        raise ValueError(f"ROS 2 bag folder must contain metadata.yaml: {root}")
    declared = tuple(
        match.group(1)
        for match in re.finditer(
            r"^\s*-\s*['\"]?([^'\"\s]+\.db3)['\"]?\s*$",
            metadata.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )
    if declared:
        shards = tuple((root / name).resolve() for name in declared)
        if len(set(shards)) != len(shards) or any(
            shard.parent != root or not shard.is_file() for shard in shards
        ):
            raise ValueError("metadata.yaml declares invalid ROSBAG shard paths")
        return shards
    shards = tuple(sorted(root.glob("*.db3")))
    if not shards:
        raise ValueError(f"ROS 2 bag folder must contain at least one .db3 shard: {root}")
    return shards


class OnlineRosbagReader:
    """Metadata-indexed ROSBAG reader for an effective-time-ordered stream.

    Construction records only message headers and row locators, then sorts that
    metadata by effective header timestamp.  ``events()`` performs the one
    permitted sequential message pass and fetches payloads on demand.  This is
    the same streaming boundary used by the Licmapping adapter: ordering is
    resolved from compact metadata, while image and cloud payloads remain on
    disk until an event is consumed.
    """

    def __init__(
        self,
        rosbag_path: Path,
        *,
        topics: dict[str, str],
        time_offsets_ns: dict[str, int],
        payload_cache_messages: int = 12,
    ) -> None:
        root = Path(rosbag_path).resolve()
        if not root.is_dir():
            raise ValueError(f"ROS 2 bag folder does not exist: {root}")
        if type(payload_cache_messages) is not int or payload_cache_messages < 1:
            raise ValueError("payload_cache_messages must be a positive integer")
        self.root = root
        self.shards = bag_shards(root)
        self.input_files = {
            "metadata.yaml": root / "metadata.yaml",
            **{f"rosbag/{path.name}": path for path in self.shards},
        }
        self._topics = dict(topics)
        self._offsets = {
            "image": 0,
            **{
                name: int(time_offsets_ns.get(name, 0))
                for name in ("lidar", "odometry")
            },
        }
        self._connections: dict[int, sqlite3.Connection] = {}
        self._topic_ids_by_shard: dict[int, dict[int, str]] = {}
        self.message_types: dict[str, str] = {}
        self.topic_identities: dict[str, dict[str, object]] = {}
        self._event_index: tuple[tuple[str, MessageLocator], ...] = ()
        self._event_headers: dict[MessageLocator, dict[str, object]] = {}
        self._payload_cache_messages = payload_cache_messages
        self._payload_cache: OrderedDict[MessageLocator, bytes] = OrderedDict()
        self._events_started = False
        try:
            self._inspect_topics()
        except BaseException:
            self.close()
            raise

    def _connection(self, shard_index: int) -> sqlite3.Connection:
        connection = self._connections.get(shard_index)
        if connection is None:
            # The reader is constructed on the preflight thread but its single
            # event pass runs on the producer thread; accesses never overlap.
            connection = sqlite3.connect(
                str(self.shards[shard_index]), check_same_thread=False,
            )
            self._connections[shard_index] = connection
        return connection

    def _inspect_topics(self) -> None:
        for shard_index in range(len(self.shards)):
            connection = self._connection(shard_index)
            available = {
                str(name): (int(topic_id), str(message_type), str(serialization))
                for topic_id, name, message_type, serialization in connection.execute(
                    "SELECT id, name, type, serialization_format FROM topics"
                )
            }
            roles: dict[int, str] = {}
            for role, topic in self._topics.items():
                entry = available.get(topic)
                if entry is None:
                    continue
                topic_id, message_type, serialization = entry
                self._record_topic_identity(role, topic, message_type, serialization)
                roles[topic_id] = role
            self._topic_ids_by_shard[shard_index] = roles
        for role, topic in self._topics.items():
            if role not in self.topic_identities:
                raise ValueError(f"Bag does not contain the declared {role} topic: {topic}")
        self._index_event_metadata()

    def _record_topic_identity(
        self, role: str, topic: str, message_type: str, serialization: str,
    ) -> None:
        supported = SUPPORTED_TYPES_BY_ROLE[role]
        if message_type not in supported:
            raise ValueError(
                f"Unsupported {role} message type {message_type!r} on {topic}; supported: {supported}"
            )
        if serialization != "cdr":
            raise ValueError(f"Unsupported serialization {serialization!r} on {topic}")
        observed = {"name": topic, "type": message_type, "serialization": serialization}
        existing = self.topic_identities.get(role)
        if existing is not None and {
            key: existing[key] for key in ("name", "type", "serialization")
        } != observed:
            raise ValueError(f"Topic identity changes across bag shards: {topic}")
        self.topic_identities[role] = {**(existing or {}), **observed}
        self.message_types[role] = message_type

    def _index_event_metadata(self) -> None:
        indexed: list[tuple[str, MessageLocator]] = []
        counts = {role: 0 for role in self._topics}
        ranges: dict[str, list[int]] = {}
        for shard_index, roles in self._topic_ids_by_shard.items():
            connection = self._connection(shard_index)
            for topic_id, role in roles.items():
                if role == "odometry":
                    rows = connection.execute(
                        "SELECT rowid, data FROM messages WHERE topic_id = ? ORDER BY rowid",
                        (topic_id,),
                    )
                else:
                    prefix = _CLOUD_PREFIX_BYTES if role == "lidar" else _IMAGE_PREFIX_BYTES
                    rows = connection.execute(
                        "SELECT rowid, substr(data, 1, ?) FROM messages "
                        "WHERE topic_id = ? ORDER BY rowid",
                        (prefix, topic_id),
                    )
                for row_id, blob in rows:
                    header = self._header(role, bytes(blob))
                    stamp = header_timestamp_ns(header)
                    locator = MessageLocator(
                        stamp + self._offsets[role], stamp,
                        shard_index, int(topic_id), int(row_id),
                    )
                    indexed.append((role, locator))
                    self._event_headers[locator] = header
                    counts[role] += 1
                    ranges.setdefault(role, []).append(locator.effective_timestamp_ns)

        self._event_index = tuple(sorted(
            indexed,
            key=lambda item: (
                item[1].effective_timestamp_ns, item[1].shard_index, item[1].row_id,
            ),
        ))
        for role, count in counts.items():
            identity = self.topic_identities[role]
            identity["message_count"] = count
            if count:
                timestamps = ranges[role]
                identity["effective_timestamp_range_ns"] = [min(timestamps), max(timestamps)]

    def events(self) -> Iterator[OnlineMessage]:
        """Yield all declared-topic events in one effective-time-ordered pass."""
        if self._events_started:
            raise RuntimeError("Online ROSBAG reader supports exactly one event pass")
        self._events_started = True
        try:
            for role, locator in self._event_index:
                yield OnlineMessage(
                    role, locator, self.payload(locator), self._event_headers[locator],
                )
        finally:
            self.close()

    def _header(self, role: str, payload: bytes) -> dict[str, object]:
        if role == "odometry":
            return parse_odometry(payload)
        if role == "lidar":
            return parse_pointcloud2_prefix(payload[:_CLOUD_PREFIX_BYTES])
        return parse_header(payload[:_IMAGE_PREFIX_BYTES])

    def _cache_payload(self, locator: MessageLocator, payload: bytes) -> None:
        self._payload_cache[locator] = payload
        self._payload_cache.move_to_end(locator)
        while len(self._payload_cache) > self._payload_cache_messages:
            self._payload_cache.popitem(last=False)

    def payload(self, locator: MessageLocator) -> bytes:
        cached = self._payload_cache.get(locator)
        if cached is not None:
            self._payload_cache.move_to_end(locator)
            return cached
        row = self._connection(locator.shard_index).execute(
            "SELECT data FROM messages WHERE topic_id = ? AND rowid = ?",
            (locator.topic_id, locator.row_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"ROSBAG row disappeared: {locator.message_id}")
        payload = bytes(row[0])
        self._cache_payload(locator, payload)
        return payload

    def close(self) -> None:
        for connection in self._connections.values():
            connection.close()
        self._connections.clear()
        self._event_headers.clear()
        self._event_index = ()
        self._payload_cache.clear()

    def __enter__(self) -> "OnlineRosbagReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["MessageLocator", "OnlineMessage", "OnlineRosbagReader", "bag_shards"]
