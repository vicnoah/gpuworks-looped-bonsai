#!/usr/bin/env python3
"""Turn a plain qwen35 GGUF into a *looped* (recurrent-depth) GGUF.

Blocks in the logical range [--start, --end) are replayed ``--passes - 1``
extra times in the logical layer order.  The replay copies hold byte-identical
copies of the core block weights, because llama.cpp's GGUF reader requires
tensor offsets to be strictly sequential (it rejects aliased ranges), and the
runtime needs one KV / GDN-state slot per *logical* layer anyway.

The result is a drop-in replacement: stock llama-server executes the core block
T times per token, which is the recurrent-depth structure of looped
transformers (Ouro / Nanbeige / Dory style).  No engine patch required.

    python3 loopify_gguf.py in.gguf out.gguf --start 24 --end 40 --passes 2
"""

import argparse
import os
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
WIDTH = {"B": 1, "b": 1, "H": 2, "h": 2, "I": 4, "i": 4, "f": 4, "?": 1, "Q": 8, "q": 8, "d": 8}
STR = 8
ARR = 9


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def read_value(f, t):
    if t in SCALAR:
        c = SCALAR[t]
        return struct.unpack("<" + c, f.read(WIDTH[c]))[0]
    if t == STR:
        return read_str(f)
    if t == ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STR:
            return et, [read_str(f) for _ in range(n)]
        c = SCALAR[et]
        return et, list(struct.unpack("<%d%s" % (n, c), f.read(n * WIDTH[c])))
    raise ValueError("unsupported gguf type %d" % t)


def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_kv(name, t, payload):
    out = enc_str(name) + struct.pack("<I", t)
    if t == ARR:
        et, vals = payload
        out += struct.pack("<I", et) + struct.pack("<Q", len(vals))
        if et == STR:
            out += b"".join(enc_str(s) for s in vals)
        else:
            out += struct.pack("<%d%s" % (len(vals), SCALAR[et]), *vals)
    elif t == STR:
        out += enc_str(payload)
    else:
        out += struct.pack("<" + SCALAR[t], payload)
    return out


def align_up(n, a):
    return (n + a - 1) // a * a


def block_index(name):
    if not name.startswith("blk."):
        return None
    rest = name.split(".", 1)[1]
    idx, _, tail = rest.partition(".")
    if not idx.isdigit():
        return None
    return int(idx), tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--start", type=int, default=24)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--skip-name", action="store_true")
    a = ap.parse_args()

    extra = a.passes - 1
    span = a.end - a.start
    if extra < 1:
        sys.exit("--passes must be >= 2")

    f = open(a.src, "rb")
    if f.read(4) != b"GGUF":
        sys.exit("not a gguf file")
    version = struct.unpack("<I", f.read(4))[0]
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    # keep raw byte ranges so untouched keys are copied verbatim (tokenizer
    # tables are hundreds of thousands of entries; re-encoding them is slow)
    kvs = []
    for _ in range(n_kv):
        start = f.tell()
        name = read_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        val = read_value(f, t)
        kvs.append([name, t, val, start, f.tell()])

    infos = []
    for _ in range(n_tensors):
        name = read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        gtype = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos.append([name, dims, gtype, off])

    kvmap = {k[0]: k for k in kvs}
    alignment = 32
    if "general.alignment" in kvmap:
        alignment = int(kvmap["general.alignment"][2])
    data_start = align_up(f.tell(), alignment)
    file_end = os.path.getsize(a.src)

    # tensor byte size implied by the next tensor offset; `off` is relative to
    # data_start, so the last tensor ends at file_end - data_start, not file_end
    offs = sorted({i[3] for i in infos})
    nxt = {o: (offs[k + 1] if k + 1 < len(offs) else file_end - data_start)
           for k, o in enumerate(offs)}
    for info in infos:
        info.append(nxt[info[3]] - info[3])

    old_count = int(kvmap["qwen35.block_count"][2])
    new_count = old_count + extra * span

    def base_new(i):
        return i if i < a.end else i + extra * span

    def copy_new(i, c):
        return a.end + (c - 1) * span + (i - a.start)

    def nm(i, tail):
        return "blk.%d.%s" % (i, tail)

    # output tensors, in the order their data will be written
    out = []

    def emit(info, new_name):
        out.append((new_name, info[1], info[2], info[3], info[4]))

    core = {}
    for info in infos:
        parsed = block_index(info[0])
        if parsed is None:
            emit(info, info[0])
            continue
        i, tail = parsed
        if i < a.start:
            emit(info, info[0])
        elif i < a.end:
            core.setdefault(i, []).append((info, tail))
        else:
            emit(info, nm(base_new(i), tail))

    for i in range(a.start, a.end):
        for info, tail in core.get(i, []):
            emit(info, nm(i, tail))
        for c in range(1, extra + 1):
            for info, tail in core.get(i, []):
                emit(info, nm(copy_new(i, c), tail))

    cursor = 0
    placed = []
    for name, dims, gtype, src_off, nbytes in out:
        cursor = align_up(cursor, alignment)
        placed.append((name, dims, gtype, cursor, src_off, nbytes))
        cursor += nbytes
    data_bytes = cursor

    new_infos = [(p[0], p[1], p[2], p[3]) for p in placed]

    # only these keys change; everything else is copied as raw bytes
    changed = {}
    changed["qwen35.block_count"] = ("scalar", new_count)
    if "general.name" in kvmap and not a.skip_name:
        changed["general.name"] = ("string", "%s-looped%d" % (kvmap["general.name"][2], a.passes))
    if "prism.hadamard.weight_names" in kvmap:
        et, names = kvmap["prism.hadamard.weight_names"][2]
        flat = []
        for n in names:
            p = block_index(n)
            if p is None:
                flat.append(n)
                continue
            i, tail = p
            if i < a.start:
                flat.append(n)
            elif i < a.end:
                flat.append(nm(i, tail))
                for c in range(1, extra + 1):
                    flat.append(nm(copy_new(i, c), tail))
            else:
                flat.append(nm(base_new(i), tail))
        changed["prism.hadamard.weight_names"] = ("array", (et, flat))

    tmp = a.dst + ".tmp"
    with open(tmp, "wb") as g:
        g.write(b"GGUF")
        g.write(struct.pack("<I", version))
        g.write(struct.pack("<Q", len(new_infos)))
        g.write(struct.pack("<Q", len(kvs)))
        for name, t, val, s, e in kvs:
            if name in changed:
                kind, payload = changed[name]
                g.write(enc_kv(name, t, payload))
            else:
                f.seek(s)
                left = e - s
                while left:
                    chunk = f.read(min(left, 1 << 20))
                    g.write(chunk)
                    left -= len(chunk)
        for name, dims, gtype, off in new_infos:
            g.write(enc_str(name))
            g.write(struct.pack("<I", len(dims)))
            g.write(struct.pack("<%dQ" % len(dims), *dims))
            g.write(struct.pack("<I", gtype))
            g.write(struct.pack("<Q", off))
        header_end = g.tell()
        g.write(b"\0" * (align_up(header_end, alignment) - header_end))
        base = g.tell()

        pos = 0
        for name, dims, gtype, new_off, src_off, nbytes in placed:
            if new_off < pos:
                raise SystemExit("offset regression on %s" % name)
            if new_off > pos:
                g.write(b"\0" * (new_off - pos))
                pos = new_off
            f.seek(data_start + src_off)
            left = nbytes
            while left:
                chunk = f.read(min(left, 64 << 20))
                if not chunk:
                    raise SystemExit("unexpected EOF copying %s" % name)
                g.write(chunk)
                left -= len(chunk)
            pos += nbytes

    os.replace(tmp, a.dst)
    print(
        "ok: blocks %d -> %d (core %d..%d x%d), tensors %d -> %d, data %.2f GiB, file %.2f GiB"
        % (old_count, new_count, a.start, a.end - 1, a.passes,
           len(infos), len(new_infos), data_bytes / 2**30, os.path.getsize(a.dst) / 2**30)
    )


if __name__ == "__main__":
    main()
