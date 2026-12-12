#!/usr/bin/env python3
"""Row ban for a packed GGUF output.weight: replace banned vocab rows with a
byte copy of an unused donor row. Nothing else in the file is touched.

Method: see README ("Why this works") and the upstream references. The edit
copies the raw bytes of one unused vocab row (a [PAD] slot the tokenizer never
emits) over every banned row, in place, at the row stride of the tensor's
quantization block. For Q6_K a row of 2560 elements is 10 blocks x 210 B.

The file MUST be edited while the server that maps it is stopped; use
staged_swap.sh (health gate + automatic rollback) rather than running --apply
by hand against a live server.

Modes:
  --scan      print the layout and sample rows, change nothing
  --apply     back up every banned row, write donor bytes, fsync, inline verify
  --verify    re-read all banned rows, assert == donor; assert donor unchanged
  --rollback  restore original bytes from the backup file

Evidence files (in --dir):
  backup.bin  concatenated original bytes of the banned rows (id order)
  meta.json   layout, counts, sha256 of donor and backup
"""
import argparse
import hashlib
import json
import os
import struct
import sys

TSZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def data_start(path, want_name):
    """Offset of the first tensor's data for the shard that holds `want_name`.

    Returns (offset, tensor_type, n_dims, dims). The tensor must sit at
    offset 0 of the data region (true for the shard that carries it when
    llama.cpp split the model).
    """
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", magic
    ver, = struct.unpack("<I", f.read(4))
    nt, nkv = struct.unpack("<QQ", f.read(16))

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        assert n < 200_000_000
        return f.read(n).decode("utf8", "replace")

    def skip(t):
        if t == 8:
            rstr()
        elif t == 9:
            et, = struct.unpack("<I", f.read(4))
            n, = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                skip(et)
        else:
            f.seek(TSZ[t], 1)

    for _ in range(nkv):
        rstr()
        t, = struct.unpack("<I", f.read(4))
        skip(t)
    base_off = None
    for _ in range(nt):
        nm = rstr()
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        dt, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        if nm == want_name:
            base_off = (off, dt, nd, dims)
    info_end = f.tell()
    f.close()
    assert base_off is not None, f"{want_name} not found in {path}"
    off, dt, nd, dims = base_off
    assert off == 0, (f"{want_name} is not the first tensor of this shard "
                      f"(offset {off}); edit the shard that holds it")
    align = 32
    ds = (info_end + align - 1) // align * align
    return ds, dt, nd, dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True,
                    help="the shard whose data region holds output.weight")
    ap.add_argument("--dir", default="leak-fix",
                    help="directory for backup.bin and meta.json")
    ap.add_argument("--ids", default=None,
                    help="banned token ids, one per line (default: <dir>/banned_ids.txt)")
    ap.add_argument("--stride", type=int, default=2100,
                    help="bytes per row of output.weight (Q6_K 2560: 2100)")
    ap.add_argument("--rows", type=int, default=248320,
                    help="vocab rows in output.weight")
    ap.add_argument("--donor", type=int, default=248077,
                    help="id of the unused row copied over banned rows")
    ap.add_argument("--dtype", type=int, default=14,
                    help="expected ggml type of output.weight (14 = Q6_K)")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    a = ap.parse_args()

    ids_p = a.ids or os.path.join(a.dir, "banned_ids.txt")
    ids = sorted(int(x) for x in open(ids_p) if x.strip())
    assert all(0 <= i < a.rows for i in ids), "id out of range"
    assert a.donor not in ids, "donor must not be banned"
    assert len(set(ids)) == len(ids), "duplicate ids"
    ds, dt, nd, dims = data_start(a.gguf, "output.weight")
    assert dt == a.dtype, f"output.weight type {dt} != --dtype {a.dtype}"
    bk = os.path.join(a.dir, "backup.bin")
    meta_p = os.path.join(a.dir, "meta.json")
    if not os.path.isdir(a.dir) and (a.apply or a.rollback):
        os.makedirs(a.dir, exist_ok=True)
    print("target", a.gguf, "data_start", ds, "type", dt, "dims", dims,
          "banned", len(ids), "donor", a.donor)

    if a.scan:
        f = open(a.gguf, "rb")
        f.seek(ds + a.donor * a.stride)
        d = f.read(a.stride)
        print("donor sha256", hashlib.sha256(d).hexdigest(),
              "nonzero", sum(1 for x in d if x))
        for rid in ids[:3] + ids[-2:]:
            f.seek(ds + rid * a.stride)
            print("row", rid, f.read(16).hex())
        f.close()
        return

    if a.rollback:
        meta = json.load(open(meta_p))
        assert meta["gguf"] == a.gguf and meta["data_start"] == ds, "layout mismatch"
        assert meta["stride"] == a.stride
        ids_r = meta["ids"]
        blob = open(bk, "rb").read()
        assert len(blob) == len(ids_r) * a.stride, "backup size mismatch"
        assert hashlib.sha256(blob).hexdigest() == meta["backup_sha256"]
        f = open(a.gguf, "r+b")
        for i, rid in enumerate(ids_r):
            f.seek(ds + rid * a.stride)
            f.write(blob[i * a.stride:(i + 1) * a.stride])
        f.flush()
        os.fsync(f.fileno())
        f.close()
        print("ROLLBACK OK rows", len(ids_r))
        return

    if a.apply:
        f = open(a.gguf, "r+b")
        f.seek(ds + a.donor * a.stride)
        donor = f.read(a.stride)
        if not os.path.exists(bk):
            with open(bk, "wb") as bo:
                for rid in ids:
                    f.seek(ds + rid * a.stride)
                    orig = f.read(a.stride)
                    assert len(orig) == a.stride
                    bo.write(orig)
                bo.flush()
                os.fsync(bo.fileno())
            blob = open(bk, "rb").read()
            meta = {"gguf": a.gguf, "data_start": ds, "stride": a.stride,
                    "donor": a.donor,
                    "donor_sha256": hashlib.sha256(donor).hexdigest(),
                    "backup_sha256": hashlib.sha256(blob).hexdigest(),
                    "rows": len(ids), "ids": ids}
            with open(meta_p, "w") as mf:
                json.dump(meta, mf)
                mf.flush()
                os.fsync(mf.fileno())
            print("backup written", len(blob), "bytes, meta ok")
        else:
            print("backup exists, applying only")
        for rid in ids:
            f.seek(ds + rid * a.stride)
            f.write(donor)
        f.flush()
        os.fsync(f.fileno())
        f.seek(ds + a.donor * a.stride)
        assert f.read(a.stride) == donor, "donor row changed!"
        bad = 0
        for rid in ids:
            f.seek(ds + rid * a.stride)
            if f.read(a.stride) != donor:
                bad += 1
        f.close()
        print("APPLY done, verify mismatched rows:", bad)
        sys.exit(0 if bad == 0 else 1)

    if a.verify:
        f = open(a.gguf, "rb")
        f.seek(ds + a.donor * a.stride)
        donor = f.read(a.stride)
        bad = 0
        for rid in ids:
            f.seek(ds + rid * a.stride)
            if f.read(a.stride) != donor:
                bad += 1
        print("VERIFY rows", len(ids), "mismatched", bad)
        sys.exit(0 if bad == 0 else 1)

    print("no mode given")


if __name__ == "__main__":
    main()
