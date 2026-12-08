"""A foreground WSL lifetime holder; AiiDA remains the scientific executor."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from filelock import FileLock, Timeout


def active_workflow_count(orm, storage) -> int:
    """End each read snapshot so later SQLite commits become visible.

    This follows AiiDA 2.9's process-control transaction boundary. The holder
    performs no writes and must not retain an old profile-storage snapshot.
    """
    count = orm.QueryBuilder().append(orm.WorkChainNode, filters={
        "attributes.process_label": "LocalStudyWorkChain",
        "attributes.process_state": {"in": ["created", "running", "waiting"]},
    }).count()
    if hasattr(storage, "get_session"):
        storage.get_session().commit()
    return count


def heartbeat_is_fresh(path: str | Path | None, profile: str, now: float | None = None,
                       maximum_age: float = 30) -> bool:
    """Accept only a recent bounded heartbeat for this exact AiiDA profile."""
    if path is None:
        return False
    try:
        source = Path(path)
        if source.stat().st_size > 4096:
            return False
        record = json.loads(source.read_text(encoding="utf-8"))
        updated = record.get("updated_at")
        if (record.get("schema_version") != "1.0" or record.get("profile") != profile
                or not isinstance(updated, (int, float)) or isinstance(updated, bool)):
            return False
        age = (time.time() if now is None else now) - updated
        return -5 <= age <= maximum_age
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def lifetime_still_needed(active: int, fresh_heartbeat: bool, idle_since: float,
                          now: float, idle_seconds: float = 90) -> tuple[bool, float]:
    """Both backend presence and scientific activity extend the lifetime."""
    if active or fresh_heartbeat:
        return True, now
    return now - idle_since < idle_seconds, idle_since


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="matwork")
    parser.add_argument("--heartbeat", type=Path)
    args = parser.parse_args(argv)
    from aiida import load_profile, orm
    from aiida.manage import get_manager

    load_profile(args.profile)
    storage = get_manager().get_profile_storage()
    root = Path.home() / "matwork" / "locks"
    root.mkdir(parents=True, exist_ok=True)
    # Multiple independent Windows data catalogs can use one profile. Each
    # heartbeat gets its own holder; none can let another backend's VM expire.
    import hashlib
    identity = hashlib.sha256(str(args.heartbeat or "legacy").encode()).hexdigest()[:20]
    lock = FileLock(root / f"{args.profile}-{identity}-keepalive.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return 0
    idle_since = time.monotonic()
    try:
        while True:
            active = active_workflow_count(orm, storage)
            needed, idle_since = lifetime_still_needed(
                active, heartbeat_is_fresh(args.heartbeat, args.profile), idle_since, time.monotonic())
            if not needed:
                break
            time.sleep(5)
    finally:
        lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
