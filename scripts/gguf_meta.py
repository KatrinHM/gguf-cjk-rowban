"""Minimal dependency-free GGUF header reader: returns the metadata KV dict.

Parses only the KV section (stops before tensor info), so it is cheap even on
hundreds of gigabytes of model files.
"""
import struct

_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


def _rstr(f):
    n, = struct.unpack("<Q", f.read(8))
    assert n < 400_000_000
    return f.read(n).decode("utf-8", "replace")


def _rval(f, t):
    if t == 8:
        return _rstr(f)
    if t == 9:
        et, = struct.unpack("<I", f.read(4))
        n, = struct.unpack("<Q", f.read(8))
        if et == 8:  # fast path: string array (tokenizer vocab)
            return [_rstr(f) for _ in range(n)]
        return [_rval(f, et) for _ in range(n)]
    fmt, size = _SCALAR[t]
    return struct.unpack(fmt, f.read(size))[0]


def read_metadata(path):
    meta = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver, = struct.unpack("<I", f.read(4))
        assert ver >= 2, f"GGUF v{ver} not supported"
        f.read(8)  # n_tensors
        n_kv, = struct.unpack("<Q", f.read(8))
        for _ in range(n_kv):
            k = _rstr(f)
            t, = struct.unpack("<I", f.read(4))
            meta[k] = _rval(f, t)
    return meta
