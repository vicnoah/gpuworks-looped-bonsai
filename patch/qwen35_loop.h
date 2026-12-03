// looped-workspace adapter for the qwen35 architecture (PrismML llama.cpp fork).
//
// Reproduces, on stock ggml ops, the forward pass of `jasontitus/loopedqwen`
// (`vllm_looped_qwen38/modeling_looped_qwen3_5.py` + `layers.py`):
//
//   prelude L0..cs-1            -> anchor
//   pass 0 core Lcs..ce-1       -> m0                     (frozen base weights)
//   pass p=1..T-1 core, weights      -> m_p                (same weights, separate KV/GDN state)
//       x  = WorkspaceEntry(anchor, m_{p-1})
//       x  = CrossPassMixer_i(x, m_{p-1})  before every core layer i
//       +  rank-16 LoRA delta on all 6 projections of every core layer
//   LoopCD-Hidden at Lce:  m = m_{T-1} + omega*(m_{T-1} - m_{T-2}), RMS-matched to m_{T-1}
//   coda Lce..            with rank-16 LoRA on the first `coda_layers` coda layers
//
// The extra passes are *physical* copies of the core blocks inside the GGUF
// (created by tools/loopify_gguf.py), so each pass owns its own KV cache and
// GDN recurrent state, exactly like vLLM's per-pass caches.  This header only
// adds the adapter math on top of the duplicated blocks.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

struct qwen35_loop_cfg {
    int   passes      = 1;
    int   core_start  = 24;
    int   core_end    = 40;
    int   coda_layers = 12;
    float cd_omega    = 0.15f;

    bool enabled() const { return passes > 1; }
    int  span()   const { return core_end - core_start; }
    int  n_core() const { return core_end - core_start; }
    int  coda_start() const { return core_end + (passes - 1) * span(); }

    // LOOP_PASSES / LOOP_CORE_START / LOOP_CORE_END / LOOP_CODA_LAYERS / LOOP_CD_OMEGA
    static qwen35_loop_cfg from_env() {
        qwen35_loop_cfg c;
        if (const char * s = getenv("LOOP_PASSES"))      c.passes      = atoi(s);
        if (const char * s = getenv("LOOP_CORE_START"))  c.core_start  = atoi(s);
        if (const char * s = getenv("LOOP_CORE_END"))    c.core_end    = atoi(s);
        if (const char * s = getenv("LOOP_CODA_LAYERS")) c.coda_layers = atoi(s);
        if (const char * s = getenv("LOOP_CD_OMEGA"))    c.cd_omega    = (float) atof(s);
        if (c.passes < 1)   c.passes = 1;
        if (c.core_end <= c.core_start) c.passes = 1;
        return c;
    }
};

static inline ggml_tensor * q35_loop_get(const llama_model & model, const char * key) {
    const auto it = model.loop_t.find(key);
    return it == model.loop_t.end() ? nullptr : it->second;
}

// y = (x * w) / sqrt(mean(x^2) + eps)   -- StandardRMSNorm(eps=1e-5) of the reference
static inline ggml_tensor * q35_loop_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    ggml_tensor * y = ggml_rms_norm(ctx, x, eps);
    if (w) {
        y = ggml_mul(ctx, y, w);
    }
    return y;
}

// match the per-token RMS of `src` to `ref` (fp32 in the reference; eps is 1e-6 and
// negligible next to mean(x^2) ~ 1e3 for these activations, so it is dropped here)
static inline ggml_tensor * q35_loop_rms_match(ggml_context * ctx, ggml_tensor * src, ggml_tensor * ref) {
    const float inv_n = 1.0f / (float) src->ne[0];
    ggml_tensor * ms    = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, ref)), inv_n);
    ggml_tensor * rms_r = ggml_sqrt(ctx, ms);
    return ggml_mul(ctx, ggml_rms_norm(ctx, src, 1e-6f), rms_r);
}

// out = anchor + gs * (rms_match(norm_s(s_prev), anchor) - anchor) + gm * ((cat[ns,na] @ A) @ B)
static inline ggml_tensor * q35_loop_entry(
        ggml_context * ctx, const llama_model & model, int p,
        ggml_tensor * anchor, ggml_tensor * s_prev) {
    char key[64];

    ggml_tensor * ns = q35_loop_norm(ctx, s_prev, q35_loop_get(model, "we.ns"), 1e-5f);
    ggml_tensor * na = q35_loop_norm(ctx, anchor, q35_loop_get(model, "we.na"), 1e-5f);
    ggml_tensor * s_hat = q35_loop_rms_match(ctx, ns, anchor);

    ggml_tensor * cat   = ggml_concat(ctx, ns, na, 0);
    ggml_tensor * delta = ggml_mul_mat(ctx, q35_loop_get(model, "we.b"),
                                       ggml_mul_mat(ctx, q35_loop_get(model, "we.a"), cat));

    snprintf(key, sizeof(key), "we.gs.p%d", p);
    ggml_tensor * gs = q35_loop_get(model, key);
    snprintf(key, sizeof(key), "we.gm.p%d", p);
    ggml_tensor * gm = q35_loop_get(model, key);

    // ggml_mul(a, b) keeps a's shape and broadcasts b, so the [n_embd] gate is b
    ggml_tensor * out = ggml_add(ctx, anchor, ggml_mul(ctx, ggml_sub(ctx, s_hat, anchor), gs));
    out = ggml_add(ctx, out, ggml_mul(ctx, delta, gm));
    return out;
}

// out = x * (1 + dk) + g * ((norm(m_prev) @ A) @ B)
static inline ggml_tensor * q35_loop_mixer(
        ggml_context * ctx, const llama_model & model, int p, int i,
        ggml_tensor * x, ggml_tensor * m_prev) {
    char key[64];

    snprintf(key, sizeof(key), "mx.%d.n", i);
    ggml_tensor * n = q35_loop_get(model, key);
    snprintf(key, sizeof(key), "mx.%d.a", i);
    ggml_tensor * a = q35_loop_get(model, key);
    snprintf(key, sizeof(key), "mx.%d.b", i);
    ggml_tensor * b = q35_loop_get(model, key);

    snprintf(key, sizeof(key), "mx.%d.g.p%d", i, p);
    ggml_tensor * g = q35_loop_get(model, key);
    snprintf(key, sizeof(key), "mx.%d.dk.p%d", i, p);
    ggml_tensor * dk = q35_loop_get(model, key);

    ggml_tensor * u     = q35_loop_norm(ctx, m_prev, n, 1e-5f);
    ggml_tensor * delta = ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, u));

    ggml_tensor * xf = x;
    if (dk) {
        xf = ggml_add(ctx, x, ggml_mul(ctx, x, dk));   // x * (1 + dk)
    }
    return g ? ggml_add(ctx, xf, ggml_mul(ctx, delta, g)) : xf;
}

// LoopCD-Hidden: m + omega*(m - m_ref), then RMS-matched back onto m
static inline ggml_tensor * q35_loop_cd(
        ggml_context * ctx, ggml_tensor * m_prev, ggml_tensor * m_ref, float omega) {
    if (omega == 0.0f || m_ref == nullptr) {
        return m_prev;
    }
    ggml_tensor * h = ggml_add(ctx, m_prev, ggml_scale(ctx, ggml_sub(ctx, m_prev, m_ref), omega));
    return q35_loop_rms_match(ctx, h, m_prev);
}

// (x @ A) @ B   -- the LoRA lives in the primal basis and reads the *unrotated* input
static inline ggml_tensor * q35_loop_delta(
        ggml_context * ctx, const llama_model & model, ggml_tensor * x,
        int mode, int p, int i, int j, const char * t) {
    char key[64];
    if (mode == 1) {
        snprintf(key, sizeof(key), "lo.p%d.%d.%s.a", p, i, t);
    } else {
        snprintf(key, sizeof(key), "lo.c%d.%s.a", j, t);
    }
    ggml_tensor * a = q35_loop_get(model, key);
    if (!a) {
        return nullptr;
    }
    if (mode == 1) {
        snprintf(key, sizeof(key), "lo.p%d.%d.%s.b", p, i, t);
    } else {
        snprintf(key, sizeof(key), "lo.c%d.%s.b", j, t);
    }
    ggml_tensor * b = q35_loop_get(model, key);
    if (!b) {
        return nullptr;
    }
    return ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x));
}

static inline ggml_tensor * q35_loop_lora(
        ggml_context * ctx, const llama_model & model, ggml_tensor * out, ggml_tensor * x,
        int mode, int p, int i, int j, const char * t) {
    ggml_tensor * d = q35_loop_delta(ctx, model, x, mode, p, i, j, t);
    return d ? ggml_add(ctx, out, d) : out;
}

// The reference's fused q+gate projection and the GGUF may order the two halves
// differently: [all q ; all gate] vs head-interleaved (q0 g0 q1 g1 ...). which one
// it is depends on how the checkpoint was converted, so it is a runtime switch
// (LOOP_QG_PERM, default 1 = permute [q;gate] -> interleaved) that can be A/B'd by
// teacher-forced loss.
static inline bool q35_loop_qg_perm() {
    static const bool v = [] {
        const char * s = getenv("LOOP_QG_PERM");
        return !(s && (s[0] == '0' || s[0] == 'n' || s[0] == 'N'));
    }();
    return v;
}

static inline ggml_tensor * q35_loop_lora_qg(
        ggml_context * ctx, const llama_model & model, ggml_tensor * qg, ggml_tensor * x,
        int mode, int p, int i, int j, int64_t hd, int64_t nh) {
    ggml_tensor * d = q35_loop_delta(ctx, model, x, mode, p, i, j, "q");
    if (d == nullptr) {
        return qg;
    }
    const int64_t n = d->ne[1];
    if (!q35_loop_qg_perm() || d->ne[0] != 2 * hd * nh) {
        return ggml_add(ctx, qg, d);
    }
    ggml_tensor * d4  = ggml_reshape_4d(ctx, d, hd, nh, 2, n);              // [hd, head, q|gate, token]
    ggml_tensor * d4p = ggml_cont(ctx, ggml_permute(ctx, d4, 0, 2, 1, 3));  // -> [hd, q|gate, head, token]
    return ggml_add(ctx, qg, ggml_reshape_2d(ctx, d4p, 2 * hd * nh, n));
}
