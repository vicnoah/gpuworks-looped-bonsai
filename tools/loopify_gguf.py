#!/usr/bin/env python3
"""Bake a *looped* (recurrent-depth) qwen35 GGUF, optionally with the loopedqwen
`gated_workspace` adapter folded in.

Two things happen here:

1. **Core block replay.**  Blocks in `[--start, --end)` are replayed
   `--passes - 1` extra times in the logical layer order.  The replay copies
   hold byte-identical copies of the core block weights, because llama.cpp's
   GGUF reader requires tensor offsets to be strictly sequential (it rejects
   aliased ranges), and the runtime needs one KV / GDN-state slot per *logical*
   layer anyway -- vLLM's loop implementation also gives every pass its own
   cache.

2. **Adapter tensors.**  With `--adapter`, the per-pass `WorkspaceEntry`
   gates, `CrossPassMixer` matrices and rank-16 LoRAs of
   `jasontitus/loopedqwen` (`v3.1/ckpt_200.safetensors`) are pre-folded for
   this exact `T` (the `pass_delta` / `rem_delta` slots are indexed by
   `(p-1, T-1-p)`) and appended to the GGUF.  The patched qwen35 graph reads
   them by name and applies them inside the repeated passes.

    python3 loopify_gguf.py in.gguf out.gguf --start 24 --end 40 --passes 3 \
        --adapter ckpt_200.safetensors
"""

import argparse
import json
import os
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
WIDTH = {"B": 1, "b": 1, "H": 2, "h": 2, "I": 4, "i": 4, "f": 4, "?": 1, "Q": 8, "q": 8, "d": 8}
STR = 8
ARR = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# adapter target -> (safetensors sub-name, ggml tensor "in" width source)
LORA_TARGETS = [
    ("qkv",  "linear_attn.in_proj_qkv"),
    ("a",    "linear_attn.in_proj_a"),
    ("b",    "linear_attn.in_proj_b"),
    ("out",  "linear_attn.out_proj"),
    ("up",   "mlp.up_proj"),
    ("down", "mlp.down_proj"),
]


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


def f32_bytes(vals):
    return struct.pack("<%df" % len(vals), *vals)


def f16_bytes(vals):
    return struct.pack("<%de" % len(vals), *vals)


# --------------------------------------------------------------------------- adapter


class Safetensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(self.n).decode("utf-8"))
        self.header.pop("__metadata__", None)
        self.base = 8 + self.n

    def has(self, name):
        return name in self.header

    def get(self, name):
        info = self.header[name]
        a, b = info["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            raw = f.read(b - a)
        return list(struct.unpack("<%df" % (len(raw) // 4), raw))


def vec_add(*vs):
    out = list(vs[0])
    for v in vs[1:]:
        for i, x in enumerate(v):
            out[i] += x
    return out


def slot(idx, n_slots, max_slot):
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def build_adapter(path, passes, core_start, core_end, coda_layers, ref_layers):
    """Return [(name, dims, gtype, payload_bytes)] for the baked adapter."""
    st = Safetensors(path)
    meta = {}
    jpath = os.path.splitext(path)[0] + ".json"
    if os.path.exists(jpath):
        with open(jpath) as f:
            meta = json.load(f).get("loop_config", {})
    alpha = float(meta.get("lora_alpha", 32.0))
    rank = int(meta.get("lora_rank", 16))
    max_slot = int(meta.get("T_max", passes))
    n_slots_pass = len(st.header["workspace_entry.g_state_pass"]["shape"]) and \
        st.header["workspace_entry.g_state_pass"]["shape"][0]

    out = []
    tag = "blk.0.attn_norm."

    def add(name, dims, gtype, payload):
        out.append((tag + name, dims, gtype, payload))

    # ---- workspace entry
    add("we.ns", [5120], GGML_TYPE_F32, f32_bytes(st.get("workspace_entry.norm_s.weight")))
    add("we.na", [5120], GGML_TYPE_F32, f32_bytes(st.get("workspace_entry.norm_a.weight")))
    ea = st.get("workspace_entry.entry_a")           # (rank, 2*n_embd)
    eb = st.get("workspace_entry.entry_b")           # (n_embd, rank)
    add("we.a", [10240, 128], GGML_TYPE_F16, f16_bytes(ea))
    add("we.b", [128, 5120], GGML_TYPE_F16, f16_bytes(eb))

    gs_base = st.get("workspace_entry.g_state_base")
    gm_base = st.get("workspace_entry.g_mix_base")
    gs_p = st.get("workspace_entry.g_state_pass")
    gs_r = st.get("workspace_entry.g_state_rem")
    gm_p = st.get("workspace_entry.g_mix_pass")
    gm_r = st.get("workspace_entry.g_mix_rem")

    for p in range(1, passes):
        pi = slot(p - 1, n_slots_pass, max_slot)
        ri = slot(passes - 1 - p, n_slots_pass, max_slot)
        row = lambda t, k: t[k * 5120:(k + 1) * 5120]
        gs = vec_add(gs_base, row(gs_p, pi), row(gs_r, ri))
        gm = vec_add(gm_base, row(gm_p, pi), row(gm_r, ri))
        add("we.gs.p%d" % p, [5120], GGML_TYPE_F32, f32_bytes([0.7615941559557649 * x for x in gs]))  # tanh
        add("we.gm.p%d" % p, [5120], GGML_TYPE_F32, f32_bytes(gm))

    # ---- per core step
    n_core = core_end - core_start
    for i in range(n_core):
        pfx = "core_steps.%d." % i
        mx = st.get(pfx + "mixer.mix_a")             # (128, n_embd)
        mb = st.get(pfx + "mixer.mix_b")             # (n_embd, 128)
        add("mx.%d.n" % i, [5120], GGML_TYPE_F32, f32_bytes(st.get(pfx + "mixer.norm.weight")))
        add("mx.%d.a" % i, [5120, 128], GGML_TYPE_F16, f16_bytes(mx))
        add("mx.%d.b" % i, [128, 5120], GGML_TYPE_F16, f16_bytes(mb))

        gamma = st.get(pfx + "mixer.gamma")
        dk = st.get(pfx + "mixer.delta_kappa")
        gamma_p = st.get(pfx + "mixer.gamma_pass")
        gamma_r = st.get(pfx + "mixer.gamma_rem")
        dk_p = st.get(pfx + "mixer.dkappa_pass")
        dk_r = st.get(pfx + "mixer.dkappa_rem")

        for p in range(1, passes):
            pi = slot(p - 1, n_slots_pass, max_slot)
            ri = slot(passes - 1 - p, n_slots_pass, max_slot)
            row = lambda t, k: t[k * 5120:(k + 1) * 5120]
            g = vec_add(gamma, row(gamma_p, pi), row(gamma_r, ri))
            d = vec_add(dk, row(dk_p, pi), row(dk_r, ri))
            add("mx.%d.g.p%d" % (i, p), [5120], GGML_TYPE_F32, f32_bytes(g))
            add("mx.%d.dk.p%d" % (i, p), [5120], GGML_TYPE_F32, f32_bytes(d))

            for t, sub in LORA_TARGETS:
                la_key = pfx + "layer." + sub + ".lora_a"
                lb_key = pfx + "layer." + sub + ".lora_b"
                if not st.has(la_key):
                    continue
                in_dim, out_dim = ref_layers[(i, t)]
                a = st.get(la_key)                       # (r, in)
                b = st.get(lb_key)                       # (out, r)
                gate = [1.0] * rank
                pd = st.get(pfx + "layer." + sub + ".pass_delta")
                rd = st.get(pfx + "layer." + sub + ".rem_delta")
                for k in range(min(rank, len(pd) // n_slots_pass)):
                    gate[k] += pd[pi * rank + k] + rd[ri * rank + k]
                scale = alpha / float(rank)
                f = [g_ * scale for g_ in gate]
                for row_i in range(out_dim):
                    base = row_i * rank
                    for k in range(rank):
                        b[base + k] *= f[k]
                add("lo.p%d.%d.%s.a" % (p, i, t), [in_dim, rank], GGML_TYPE_F16, f16_bytes(a))
                add("lo.p%d.%d.%s.b" % (p, i, t), [rank, out_dim], GGML_TYPE_F16, f16_bytes(b))

    # ---- coda layers
    for j in range(coda_layers):
        pfx = "coda.%d." % j
        for t, sub in LORA_TARGETS:
            la_key = pfx + sub + ".lora_a"
            lb_key = pfx + sub + ".lora_b"
            if not st.has(la_key):
                continue
            in_dim, out_dim = ref_layers[("coda", j, t)]
            a = st.get(la_key)
            b = st.get(lb_key)
            scale = alpha / float(rank)
            for k in range(len(b)):
                b[k] *= scale
            add("lo.c%d.%s.a" % (j, t), [in_dim, rank], GGML_TYPE_F16, f16_bytes(a))
            add("lo.c%d.%s.b" % (j, t), [rank, out_dim], GGML_TYPE_F16, f16_bytes(b))

    return out


def lora_dims(src_infos):
    """in/out width of the 6 LoRA targets, read from the source GGUF tensor table."""
    dims = {}
    for name, dp, gt, off, nb in src_infos:
        p = block_index(name)
        if p is None:
            continue
        i, tail = p
        dims[(i, tail)] = dp
    return dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--start", type=int, default=24)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--adapter", default=None, help="loopedqwen ckpt_*.safetensors")
    ap.add_argument("--coda-layers", type=int, default=12)
    ap.add_argument("--skip-name", action="store_true")
    a = ap.parse_args()

    extra = a.passes - 1
    span = a.end - a.start
    if a.passes < 1:
        sys.exit("--passes must be >= 1")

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
    nxt = {o: (offs[k + 1] if k + 1 < len(offs) else file_end - data_start) for k, o in enumerate(offs)}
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

    out = []      # (name, dims, gtype, src_off, nbytes, payload)

    def emit(info, new_name):
        out.append((new_name, info[1], info[2], info[3], info[4], None))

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

    # ---- adapter
    extra_tensors = []
    if a.adapter:
        tdim = lora_dims(infos)

        def ref_width(i, target):
            if target == "qkv":
                return tdim[(i, "ssm_qkv.weight")][0], tdim[(i, "ssm_qkv.weight")][1]
            if target in ("a", "b"):
                return tdim[(i, "ssm_beta.weight")][0], tdim[(i, "ssm_beta.weight")][1]
            if target == "out":
                return tdim[(i, "ssm_out.weight")][0], tdim[(i, "ssm_out.weight")][1]
            if target == "up":
                return tdim[(i, "ffn_up.weight")][0], tdim[(i, "ffn_up.weight")][1]
            if target == "down":
                return tdim[(i, "ffn_down.weight")][0], tdim[(i, "ffn_down.weight")][1]
            raise KeyError(target)

        ref_layers = {}
        for i in range(a.end - a.start):
            for t, _ in LORA_TARGETS:
                try:
                    ref_layers[(i, t)] = ref_width(a.start + i, t)
                except KeyError:
                    pass
        coda_phys = a.end + extra * span
        for j in range(a.coda_layers):
            for t, _ in LORA_TARGETS:
                try:
                    ref_layers[("coda", j, t)] = ref_width(coda_phys + j, t)
                except KeyError:
                    pass

        extra_tensors = build_adapter(a.adapter, a.passes, a.start, a.end, a.coda_layers, ref_layers)
        for name, dims, gtype, payload in extra_tensors:
            out.append((name, tuple(dims), gtype, -1, len(payload), payload))

    cursor = 0
    placed = []
    for name, dims, gtype, src_off, nbytes, payload in out:
        cursor = align_up(cursor, alignment)
        placed.append((name, dims, gtype, cursor, src_off, nbytes, payload))
        cursor += nbytes
    data_bytes = cursor

    new_infos = [(p[0], p[1], p[2], p[3]) for p in placed]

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
                g.write(f.read(e - s))
        for name, dims, gtype, off in new_infos:
            g.write(enc_str(name))
            g.write(struct.pack("<I", len(dims)))
            g.write(struct.pack("<%dQ" % len(dims), *dims))
            g.write(struct.pack("<I", gtype))
            g.write(struct.pack("<Q", off))
        header_end = g.tell()
        g.write(b"\0" * (align_up(header_end, alignment) - header_end))

        pos = 0
        for name, dims, gtype, new_off, src_off, nbytes, payload in placed:
            if new_off < pos:
                raise SystemExit("offset regression on %s" % name)
            if new_off > pos:
                g.write(b"\0" * (new_off - pos))
                pos = new_off
            if payload is not None:
                g.write(payload)
            else:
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
        "ok: blocks %d -> %d (core %d..%d x%d), tensors %d -> %d (%d adapter), "
        "data %.2f GiB, file %.2f GiB"
        % (old_count, new_count, a.start, a.end - 1, a.passes,
           len(infos), len(new_infos), len(extra_tensors),
           data_bytes / 2**30, os.path.getsize(a.dst) / 2**30)
    )


if __name__ == "__main__":
    main()
