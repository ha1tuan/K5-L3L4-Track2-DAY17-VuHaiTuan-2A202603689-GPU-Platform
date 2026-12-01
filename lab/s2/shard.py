"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    # Bug 1 (skew): keying by depot sends ~45 % of parcels (HCM) to one worker.
    # The full id is unique per parcel, so it spreads evenly.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Bug 2 (lost/duplicated parcels): built-in hash() of str is salted per process
    # (PYTHONHASHSEED), so spawned workers disagree. crc32 is the same in every process.
    return zlib.crc32(key.encode()) % n
