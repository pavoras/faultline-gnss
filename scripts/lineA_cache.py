"""Content-addressed records for the global census, with no executable serialization."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

import numpy as np
import scipy


BASE = Path("D:/Faultline/derived/cache/T021")
SCRIPTS = Path(__file__).resolve().parent
VERIFY_PERCENT = 1.0
VERIFY_SEED = 2101


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            part = np.ascontiguousarray(part)
            h.update(str((part.dtype.str, part.shape)).encode())
            part = memoryview(part).cast("B") if part.size else b""
        elif not isinstance(part, bytes):
            part = json.dumps(part, sort_keys=True, allow_nan=False).encode()
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


def implementation():
    """Files executing P, its orchestration, the comparison gate and the cache."""
    paths = [*SCRIPTS.glob("lineA_tile_*.py"), Path(__file__),
             SCRIPTS / "lineA_global.py", SCRIPTS / "lineA_stageB.py", SCRIPTS / "lineA_equivalence.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def version(*modules):
    return digest(sys.version, np.__version__, scipy.__version__, zlib.ZLIB_RUNTIME_VERSION,
                  *(Path(m.__file__).read_bytes() for m in modules))


def cache_root():
    # Include the frozen dependencies too, including transitive imports in src.
    deps = [*SCRIPTS.parent.joinpath("src").rglob("*.py"),
            *(SCRIPTS / ("lineA_" + name + ".py") for name in
              ("station_stage", "network_stage", "tier2", "inject_rank", "T019", "T020"))]
    return BASE / digest(implementation(), version(), *(p.read_bytes() for p in sorted(deps)))


ROOT = cache_root()


def percent(value):
    result = float(value)
    if not 0 <= result <= 100:
        raise argparse.ArgumentTypeError("verification percentage must be in [0, 100]")
    return result


def add_options(parser):
    parser.add_argument("--verify", type=percent, default=VERIFY_PERCENT,
                        help="percent of hits to recompute (default 1, use 100 for all)")
    parser.add_argument("--verify-seed", type=int, default=VERIFY_SEED)


class Audit:
    """Seeded sampling by record and run, independent of worker scheduling."""

    def __init__(self, rate=VERIFY_PERCENT, seed=VERIFY_SEED, scope=""):
        self.rate, self.seed, self.scope = percent(rate), seed, scope
        self.hits = self.misses = self.verified = 0

    def selected(self, namespace, key):
        sample = digest(self.seed, self.scope, namespace, key)
        return int(sample[:16], 16) < self.rate / 100 * 2**64

    def merge(self, other):
        self.hits += other.hits
        self.misses += other.misses
        self.verified += other.verified

    def summary(self):
        return dict(root=str(ROOT), verify_percent=self.rate, seed=self.seed, scope=self.scope,
                    hits=self.hits, misses=self.misses, verified=self.verified)


def _encode(obj):
    chunks = []

    def encode(a):
        if isinstance(a, dict):
            return {k: encode(v) for k, v in a.items()}
        if isinstance(a, (list, tuple)):
            return [encode(v) for v in a]
        if isinstance(a, np.generic):
            a = a.item()
        if isinstance(a, float) and not math.isfinite(a):
            return {"_float": struct.pack(">d", a).hex()}
        if not isinstance(a, np.ndarray):
            return a
        if a.dtype.hasobject or a.dtype.fields:
            raise TypeError("expected a numeric array")
        chunks.append(a.tobytes())
        return {"_array": [a.dtype.str, a.shape]}

    header = json.dumps(encode(obj), allow_nan=False).encode()
    return zlib.compress(b"\n".join((header, b"".join(chunks))), 1)


def _decode(payload):
    header, data = zlib.decompress(payload).split(b"\n", 1)
    pos = 0

    def array(obj):
        nonlocal pos
        if "_float" in obj:
            return struct.unpack(">d", bytes.fromhex(obj["_float"]))[0]
        if "_array" not in obj:
            return obj
        dtype, shape = obj["_array"]
        a = np.frombuffer(data, dtype=dtype, count=int(np.prod(shape)), offset=pos).reshape(shape)
        pos += a.nbytes
        return a

    result = json.loads(header, object_hook=array)
    if pos != len(data):
        raise ValueError("unexpected record length")
    return result


def record(namespace, key, build, root=None, publish=True, audit=None):
    """Return (value, hit). Concurrent writers publish only complete, immutable records."""
    directory = (root or ROOT) / namespace / key[:2]
    path = directory / key
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        if audit is not None:
            audit.misses += 1
        value = build()
        if not publish:
            return value, False
        payload = _encode(value)
        data = bytes.fromhex(digest(key, payload)) + payload
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            name = tmp.name
        try:
            with open(name, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(name, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise RuntimeError("conflicting cache records: %s" % path)
        finally:
            os.unlink(name)
        return value, False
    payload = data[32:]
    if data[:32].hex() != digest(key, payload):
        raise RuntimeError("cache checksum mismatch: %s" % path)
    if audit is not None:
        audit.hits += 1
        if audit.selected(namespace, key):
            if _encode(build()) != payload:
                raise RuntimeError("cache verification mismatch: %s" % path)
            audit.verified += 1
    return _decode(payload), True
