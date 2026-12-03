#!/usr/bin/env python3
"""Read the adapter tensors back out of a baked GGUF and compare them with the
values recomputed directly from the loopedqwen safetensors checkpoint.

    python3 verify_bake.py baked.gguf ckpt_200.safetensors --passes 3

This validates the encode path only (dims, dtype, byte layout, slot folding),
not the ggml graph.
"""
import argparse
import math
import struct

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
WIDTH = {"B": 1, "b": 1, "H": 2, "h": 2, "I": 4, "i": 4, "f": 4, "?": 1, "Q": 8, "q": 8, "d": 8}
STR, ARR = 8, 9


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
            return [read_str(f) for _ in range(n)]
        c = SCALAR[et]
        return list(struct.unpack("<%d%s" % (n, c), f.read(n * WIDTH[c])))
    raise ValueError(t)


def f16_to_f32(raw):
    return struct.unpack("<%de" % (len(raw) // 2), raw)


def load_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    struct.unpack("<I", f.read(4))
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    for _ in range(n_kv):
        read_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        read_value(f, t)
    infos = {}
    for _ in range(n_tensors):
        name = read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        gtype = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos[name] = (dims, gtype, off)
    data_start = f.tell()
    align = 32
    while data_start % align:
        data_start += 1
    return f, data_start, infos


def tensor(f, data_start, info, limit=4096):
    dims, gtype, off = info
    n = 1
    for d in dims:
        n *= d
    f.seek(data_start + off)
    if gtype == 0:
        raw = f.read(min(n, limit) * 4)
        return list(struct.unpack("<%df" % (len(raw) // 4), raw))
    raw = f.read(min(n, limit) * 2)
    return list(f16_to_f32(raw))


class ST:
    def __init__(self, path):
        import json
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n

    def get(self, name, limit=4096):
        a, b = self.h[name]["data_offsets"]
        n = min((b - a) // 4, limit)
        self.f.seek(self.base + a)
        return list(struct.unpack("<%df" % n, self.f.read(n * 4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("ckpt")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--tmax", type=int, default=4)
    a = ap.parse_args()

    f, data_start, infos = load_gguf(a.gguf)
    st = ST(a.ckpt)
    n_slots = st.h["workspace_entry.g_state_pass"]["shape"][0]
    T = a.passes

    def slot(idx, n, mx):
        return max(0, min(idx, min(n - 1, mx)))

    def row(t, k, d=5120):
        return t[k * d:(k + 1) * d]

    ok = True

    def cmp(name, got, want, tol=2e-3):
        nonlocal ok
        m = max(abs(x - y) for x, y in zip(got, want)) if got else 1e9
        flag = "OK " if m <= tol else "BAD"
        if m > tol:
            ok = False
        print("%s %-32s max|d|=%.5f  got[0..2]=%s want[0..2]=%s"
              % (flag, name, m, ["%.5f" % x for x in got[:3]], ["%.5f" % x for x in want[:3]]))

    base_gs = st.get("workspace_entry.g_state_base")
    base_gm = st.get("workspace_entry.g_mix_base")
    full = n_slots * 5120
    for p in range(1, T):
        pi, ri = slot(p - 1, n_slots, a.tmax), slot(T - 1 - p, n_slots, a.tmax)
        gs = [b + s + r for b, s, r in zip(base_gs,
                                          row(st.get("workspace_entry.g_state_pass", limit=full), pi),
                                          row(st.get("workspace_entry.g_state_rem", limit=full), ri))]
        gm = [b + s + r for b, s, r in zip(base_gm,
                                           row(st.get("workspace_entry.g_mix_pass", limit=full), pi),
                                           row(st.get("workspace_entry.g_mix_rem", limit=full), ri))]
        cmp("we.gs.p%d" % p, tensor(f, data_start, infos["blk.0.attn_norm.we.gs.p%d" % p]),
            [math.tanh(x) for x in gs])
        cmp("we.gm.p%d" % p, tensor(f, data_start, infos["blk.0.attn_norm.we.gm.p%d" % p]), gm)

    # a core-step LoRA b that carries the folded gate
    for i in (0, 3):
        pfx = "core_steps.%d.layer." % i
        sub = "linear_attn.in_proj_qkv" if i != 3 else "self_attn.q_proj"
        key = pfx + sub + ".lora_b"
        want_b = st.get(key, limit=64)
        pd = st.get(pfx + sub + ".pass_delta", limit=n_slots * 16)
        rd = st.get(pfx + sub + ".rem_delta", limit=n_slots * 16)
        p = 1
        pi, ri = slot(p - 1, n_slots, a.tmax), slot(T - 1 - p, n_slots, a.tmax)
        rank = 16
        scale = 32.0 / rank
        gate = [1.0 + pd[pi * rank + k] + rd[ri * rank + k] for k in range(rank)]
        want = [b * gate[k % rank] * scale for k, b in enumerate(want_b)]
        name = "blk.0.attn_norm.lo.p%d.%d.%s.b" % (p, i, "qkv" if i != 3 else "q")
        cmp(name, tensor(f, data_start, infos[name], limit=64), want[:64])

    # coda LoRA A is stored verbatim (only b is scaled)
    name = "blk.0.attn_norm.lo.c0.qkv.a"
    if name in infos:
        cmp(name, tensor(f, data_start, infos[name], limit=64),
            st.get("coda.0.linear_attn.in_proj_qkv.lora_a", limit=64))

    print("\nRESULT:", "byte-exact enough" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
