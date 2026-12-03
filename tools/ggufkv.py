"""Dump GGUF metadata keys only (no tensor data) with stdlib only."""
import struct, sys

GT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    sz = struct.calcsize("<" + fmt)
    v = struct.unpack("<" + fmt, f.read(sz))[0]
    return v


def rd_str(f):
    n = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def rd_val(f, t):
    if t in GT:
        return rd(f, GT[t])
    if t == 8:
        return rd_str(f)
    if t == 9:
        at = rd(f, "I")
        n = rd(f, "Q")
        return [rd_val(f, at) for _ in range(n)]
    raise ValueError("bad type %d" % t)


path = sys.argv[1]
with open(path, "rb") as f:
    magic = f.read(4)
    assert magic == b"GGUF", magic
    ver = rd(f, "I")
    n_tensors = rd(f, "Q")
    n_kv = rd(f, "Q")
    print("gguf v%d  tensors=%d  kv=%d" % (ver, n_tensors, n_kv))
    for _ in range(n_kv):
        k = rd_str(f)
        t = rd(f, "I")
        v = rd_val(f, t)
        if len(str(v)) > 120:
            v = str(v)[:120] + "..."
        print("%-46s %s" % (k, v))
