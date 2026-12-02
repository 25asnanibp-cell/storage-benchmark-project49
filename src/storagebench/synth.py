"""Synthetic structured-record generation."""
import numpy as np

# Packed (unaligned) layout: 33 bytes per record -> 50M records = 1.65 GB
RECORD_DTYPE = np.dtype([
    ("id", "<i8"),
    ("ts", "<i8"),
    ("category", "<i4"),
    ("value", "<f8"),    # uniform [0,1): (value < s) selects about a fraction s of rows
    ("score", "<f4"),
    ("flag", "u1"),
])
FIELD_NAMES = list(RECORD_DTYPE.names)
BASE_TS = 1_700_000_000


def generate_records(n, seed=0, start=0):
    """Return n reproducible records whose ids run from `start`."""
    rng = np.random.default_rng([seed, start])
    out = np.empty(n, dtype=RECORD_DTYPE)
    out["id"] = np.arange(start, start + n, dtype=np.int64)
    out["ts"] = BASE_TS + out["id"] * 10 + rng.integers(0, 10, n)
    out["category"] = rng.integers(0, 64, n, dtype=np.int32)
    out["value"] = rng.random(n)
    out["score"] = rng.standard_normal(n, dtype=np.float32)
    out["flag"] = rng.integers(0, 2, n, dtype=np.uint8)
    return out


def generate_to_memmap(path, n, chunk_rows=2_000_000, seed=0):
    """Stream n records to a raw binary file without holding them all in RAM.
    This is how you reach the full 50M-record run (1.65 GB on disk)."""
    mm = np.memmap(path, dtype=RECORD_DTYPE, mode="w+", shape=(n,))
    for i in range(0, n, chunk_rows):
        m = min(chunk_rows, n - i)
        mm[i:i + m] = generate_records(m, seed=seed, start=i)
    mm.flush()
    del mm
    return path