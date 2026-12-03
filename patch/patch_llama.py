#!/usr/bin/env python3
"""Insert looped-workspace support into the PrismML llama.cpp fork (qwen35).

Usage:  python3 patch_llama.py <path-to-llama.cpp-checkout>

The patch is textual and anchored on exact source lines of tag
`prism-b12232-f702476`; every anchor is asserted, so a mismatch fails loudly
instead of producing a silently wrong build.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sub(path, old, new, count=1):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    n = src.count(old)
    assert n == count, "anchor x%d (expected %d) in %s:\n%s" % (n, count, path, old[:200])
    src = src.replace(old, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print("patched", os.path.basename(path), "<-", old.split("\n")[0][:60])


def main():
    root = sys.argv[1]
    src = os.path.join(root, "src")
    q35 = os.path.join(src, "models", "qwen35.cpp")
    models_h = os.path.join(src, "models", "models.h")
    model_h = os.path.join(src, "llama-model.h")

    shutil.copy(os.path.join(HERE, "qwen35_loop.h"), os.path.join(src, "models", "qwen35_loop.h"))

    # ---------------------------------------------------------------- includes
    sub(q35,
        '#include "models.h"\n',
        '#include "models.h"\n#include "qwen35_loop.h"\n')

    # ------------------------------------- graph state: which pass/step we are in
    sub(models_h,
        """        // device-dependent path choices, scanned once per graph build (not per layer)
        bool gdn_state_rows_dev_ok = true; // every GPU device is Metal: fused GDN may read state rows in place
        bool gdn_raw_gates_dev_ok  = true; // every device is CPU/Metal/CUDA/ROCm/MUSA: fused GDN takes raw gates""",
        """        // device-dependent path choices, scanned once per graph build (not per layer)
        bool gdn_state_rows_dev_ok = true; // every GPU device is Metal: fused GDN may read state rows in place
        bool gdn_raw_gates_dev_ok  = true; // every device is CPU/Metal/CUDA/ROCm/MUSA: fused GDN takes raw gates

        // looped-workspace adapter: which pass / core step the layer builders are currently in
        int loop_mode       = 0; // 0 = base pass (or loop disabled), 1 = extra core pass, 2 = coda
        int loop_p          = 0; // 1 .. T-1
        int loop_i          = 0; // core step index inside the pass
        int loop_coda_start = 0; // first physical block of the coda""")

    # ------------------------------------------- adapter tensors on the model
    sub(model_h,
        """    std::string name = "n/a";
""",
        """    std::string name = "n/a";

    // looped-workspace adapter tensors (optional, see src/models/qwen35_loop.h)
    std::unordered_map<std::string, ggml_tensor *> loop_t;
""")

    # ------------------------------------------------- load the adapter tensors
    sub(q35,
        """    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}""",
        """    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }

    // ---- looped-workspace adapter tensors (baked into this GGUF by tools/loopify_gguf.py)
    {
        static const char * k_targets[6]      = { "qkv", "a", "b", "out", "up", "down" };
        static const char * k_targets_attn[6] = { "q",   "k", "v", "o",   "up", "down" };

        auto loop_tensor = [&](const std::string & key, std::initializer_list<int64_t> ne) -> ggml_tensor * {
            ggml_tensor * t = create_tensor(tn(LLM_TENSOR_ATTN_NORM, key.c_str(), 0), ne, TENSOR_NOT_REQUIRED);
            if (t) {
                loop_t[key] = t;
            }
            return t;
        };

        // how many passes were baked in: count the per-pass entry gates
        int n_passes = 1;
        for (int p = 1; p < 8; ++p) {
            char key[32];
            snprintf(key, sizeof(key), "we.gs.p%d", p);
            if (ml.get_tensor_meta(tn(LLM_TENSOR_ATTN_NORM, key, 0).str().c_str()) == nullptr) {
                break;
            }
            n_passes = p + 1;
        }

        const int lora_r = 16;

        if (n_passes > 1) {
            loop_tensor("we.ns", { n_embd });
            loop_tensor("we.na", { n_embd });
            loop_tensor("we.a",  { 2 * n_embd, 128 });
            loop_tensor("we.b",  { 128, n_embd });
            for (int p = 1; p < n_passes; ++p) {
                char key[32];
                snprintf(key, sizeof(key), "we.gs.p%d", p);
                loop_tensor(key, { n_embd });
                snprintf(key, sizeof(key), "we.gm.p%d", p);
                loop_tensor(key, { n_embd });
            }

            const int core_start = 24;
            const int core_end   = 40;
            for (int i = 0; i < core_end - core_start; ++i) {
                const auto & layer = layers[core_start + i];
                char key[48];
                snprintf(key, sizeof(key), "mx.%d.n", i);
                loop_tensor(key, { n_embd });
                snprintf(key, sizeof(key), "mx.%d.a", i);
                loop_tensor(key, { n_embd, 128 });
                snprintf(key, sizeof(key), "mx.%d.b", i);
                loop_tensor(key, { 128, n_embd });

                const bool    gdn      = layer.ssm_beta  != nullptr;
                const int64_t wqkv_out = layer.wqkv      ? layer.wqkv->ne[1]      : 0;
                const int64_t ssm_out  = layer.ssm_beta  ? layer.ssm_beta->ne[1]  : 0;
                const int64_t v_out    = layer.ssm_out   ? layer.ssm_out->ne[0]   : 0;
                const int64_t down_in  = layer.ffn_down  ? layer.ffn_down->ne[0]  : 0;
                const int64_t q_out    = layer.wo        ? layer.wo->ne[0]        : 0;

                for (int p = 1; p < n_passes; ++p) {
                    snprintf(key, sizeof(key), "mx.%d.g.p%d", i, p);
                    loop_tensor(key, { n_embd });
                    snprintf(key, sizeof(key), "mx.%d.dk.p%d", i, p);
                    loop_tensor(key, { n_embd });

                    for (int t = 0; t < (gdn ? 6 : 6); ++t) {
                        // GDN steps: qkv / a / b / out / up / down; full-attention steps: q / k / v / o / up / down
                        const char * tn_ = gdn ? k_targets[t] : k_targets_attn[t];
                        int64_t in_dim = n_embd, out_dim = 0;
                        if (gdn) {
                            switch (t) {
                                case 0: out_dim = wqkv_out; break;
                                case 1: out_dim = ssm_out;  break;
                                case 2: out_dim = ssm_out;  break;
                                case 3: in_dim  = v_out;    break;
                                case 4: out_dim = n_ff;     break;
                                case 5: in_dim  = down_in;  break;
                            }
                        } else {
                            switch (t) {
                                case 0: out_dim = 2 * q_out;         break; // fused q+gate
                                case 1: out_dim = n_embd_k_gqa;      break;
                                case 2: out_dim = n_embd_k_gqa;      break;
                                case 3: in_dim  = q_out;             break;
                                case 4: out_dim = n_ff;              break;
                                case 5: in_dim  = down_in;           break;
                            }
                        }
                        if (out_dim == 0) {
                            out_dim = n_embd;
                        }
                        const bool o_side = gdn ? (t == 3 || t == 5) : (t == 3 || t == 5);
                        snprintf(key, sizeof(key), "lo.p%d.%d.%s.a", p, i, tn_);
                        loop_tensor(key, { in_dim, lora_r });
                        snprintf(key, sizeof(key), "lo.p%d.%d.%s.b", p, i, tn_);
                        loop_tensor(key, { lora_r, o_side ? n_embd : out_dim });
                    }
                }
            }

            const int coda_phys = core_end + (n_passes - 1) * (core_end - core_start);
            for (int j = 0; j < 12 && coda_phys + j < n_layer; ++j) {
                const auto & layer = layers[coda_phys + j];
                const bool gdn = layer.ssm_beta != nullptr;
                const int64_t q_out_c = layer.wo ? layer.wo->ne[0] : 0;
                for (int t = 0; t < 6; ++t) {
                    const char * tn_ = gdn ? k_targets[t] : k_targets_attn[t];
                    int64_t in_dim = n_embd, out_dim = 0;
                    if (gdn) {
                        switch (t) {
                            case 0: out_dim = layer.wqkv     ? layer.wqkv->ne[1]     : 0; break;
                            case 1: out_dim = layer.ssm_beta ? layer.ssm_beta->ne[1] : 0; break;
                            case 2: out_dim = layer.ssm_beta ? layer.ssm_beta->ne[1] : 0; break;
                            case 3: in_dim  = layer.ssm_out  ? layer.ssm_out->ne[0]  : 0; break;
                            case 4: out_dim = n_ff;                                       break;
                            case 5: in_dim  = layer.ffn_down ? layer.ffn_down->ne[0] : 0; break;
                        }
                    } else {
                        switch (t) {
                            case 0: out_dim = 2 * q_out_c;                               break; // fused q+gate
                            case 1: out_dim = n_embd_k_gqa;                              break;
                            case 2: out_dim = n_embd_k_gqa;                              break;
                            case 3: in_dim  = q_out_c;                                   break;
                            case 4: out_dim = n_ff;                                      break;
                            case 5: in_dim  = layer.ffn_down ? layer.ffn_down->ne[0] : 0; break;
                        }
                    }
                    if (out_dim == 0) {
                        out_dim = n_embd;
                    }
                    if (in_dim  == 0) {
                        in_dim = n_embd;
                    }
                    char key[48];
                    snprintf(key, sizeof(key), "lo.c%d.%s.a", j, tn_);
                    loop_tensor(key, { in_dim, lora_r });
                    snprintf(key, sizeof(key), "lo.c%d.%s.b", j, tn_);
                    loop_tensor(key, { lora_r, t == 3 || t == 5 ? n_embd : out_dim });
                }
            }

            LLAMA_LOG_INFO("%s: looped-workspace adapter loaded (%d passes, %zu tensors)\\n",
                           __func__, n_passes, loop_t.size());
        }
    }
}""")

    # -------------------------------------------------------- graph: pre-hook
    sub(q35,
        """    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;""",
        """    // ---- looped-workspace adapter state
    const qwen35_loop_cfg loop_cfg = qwen35_loop_cfg::from_env();
    const int   loop_span    = loop_cfg.span();
    const int   loop_n_extra = loop_cfg.enabled() ? (loop_cfg.coda_start() - loop_cfg.core_end) / loop_span : 0;
    loop_coda_start          = loop_cfg.coda_start();
    ggml_tensor * loop_anchor    = nullptr;
    ggml_tensor * loop_m0        = nullptr;
    ggml_tensor * loop_prev      = nullptr;
    ggml_tensor * loop_penult    = nullptr;
    ggml_tensor * loop_pass_out  = nullptr;

    if (loop_cfg.enabled()) {
        GGML_ASSERT((loop_cfg.coda_start() + loop_cfg.n_core()) <= n_layer &&
                "baked block count does not match LOOP_PASSES");
        GGML_ASSERT(loop_cfg.span() > 0);
    }

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        // ---- looped-workspace pre-hook: entry gate / cross-pass mixer of the extra passes
        if (loop_cfg.enabled()) {
            const int rel = il - loop_cfg.core_end;
            if (rel >= 0 && rel < loop_n_extra * loop_span) {
                const int p = 1 + rel / loop_span;
                const int i = rel % loop_span;
                if (i == 0) {
                    loop_prev   = (p == 1) ? loop_m0 : loop_pass_out;
                    // LoopCD ref is "prev" -> m_{T-2}: at the final pass m_{p-1} *is* m_{T-2}
                    loop_penult = loop_prev;
                    inpL        = q35_loop_entry(ctx0, model, p, loop_anchor, loop_prev);
                }
                // the reference mixes every core step, i == 0 included (after the entry gate)
                inpL = q35_loop_mixer(ctx0, model, p, i, inpL, loop_prev);
                loop_mode = 1;
                loop_p    = p;
                loop_i    = i;
            } else if (rel >= loop_n_extra * loop_span) {
                loop_mode = 2;
            }
        }

        ggml_tensor * inpSA = inpL;""")

    # ------------------------------------------------------- graph: post-hook
    sub(q35,
        """        // Input for next layer
        inpL = cur;
""",
        """        // Input for next layer
        inpL = cur;

        // ---- looped-workspace post-hook: capture anchor / m0 / pass outputs, LoopCD before the coda
        if (loop_cfg.enabled()) {
            if (il == loop_cfg.core_start - 1) {
                loop_anchor = cur;
            } else if (il == loop_cfg.core_end - 1) {
                loop_m0 = cur;
            } else if (il >= loop_cfg.core_end && il < loop_coda_start &&
                       (il - loop_cfg.core_end + 1) % loop_span == 0) {
                loop_pass_out = cur;
                if (il == loop_coda_start - 1) {
                    cur  = q35_loop_cd(ctx0, loop_pass_out, loop_penult, loop_cfg.cd_omega);
                    inpL = cur;
                }
            }
        }
""")

    # ------------------------------------------------------------- LoRA hooks
    sub(q35,
        """    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);""",
        """    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = q35_loop_lora(ctx0, model, qkv_mixed, input, loop_mode, loop_p, loop_i,
                              il - loop_coda_start, "qkv");""")

    sub(q35,
        """    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);""",
        """    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = q35_loop_lora(ctx0, model, beta, cur, loop_mode, loop_p, loop_i, il - loop_coda_start, "b");
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);""")

    sub(q35,
        """    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);""",
        """    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = q35_loop_lora(ctx0, model, alpha, cur, loop_mode, loop_p, loop_i, il - loop_coda_start, "a");
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);""")

    sub(q35,
        """    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);""",
        """    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (loop_mode != 0) {
        Qcur_full = q35_loop_lora_qg(ctx0, model, Qcur_full, cur, loop_mode, loop_p, loop_i,
                                     il - loop_coda_start, n_embd_head, n_head);
        Kcur = q35_loop_lora(ctx0, model, Kcur, cur, loop_mode, loop_p, loop_i, il - loop_coda_start, "k");
        Vcur = q35_loop_lora(ctx0, model, Vcur, cur, loop_mode, loop_p, loop_i, il - loop_coda_start, "v");
    }""")

    sub(q35,
        """    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);""",
        """    {
        ggml_tensor * wo_in = cur;
        cur = build_lora_mm(model.layers[il].wo, wo_in, model.layers[il].wo_s);
        cur = q35_loop_lora(ctx0, model, cur, wo_in, loop_mode, loop_p, loop_i, il - loop_coda_start, "o");
    }""")

    sub(q35,
        """    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);""",
        """    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cur = q35_loop_lora(ctx0, model, cur, final_output, loop_mode, loop_p, loop_i, il - loop_coda_start, "out");
    cb(cur, "linear_attn_out", il);""")

    sub(q35,
        """    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,""",
        """    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    if (loop_mode != 0) {
        // same math as build_ffn(LLM_FFN_SILU, LLM_FFN_PAR), with the rank-16 LoRA deltas folded in
        ggml_tensor * inp = cur;
        ggml_tensor * up  = build_lora_mm(model.layers[il].ffn_up, inp, model.layers[il].ffn_up_s);
        up = q35_loop_lora(ctx0, model, up, inp, loop_mode, loop_p, loop_i, il - loop_coda_start, "up");
        ggml_tensor * gate = build_lora_mm(model.layers[il].ffn_gate, inp, model.layers[il].ffn_gate_s);
        gate = ggml_silu(ctx0, gate);
        ggml_tensor * act = ggml_mul(ctx0, up, gate);
        cur = build_lora_mm(model.layers[il].ffn_down, act, model.layers[il].ffn_down_s);
        cur = q35_loop_lora(ctx0, model, cur, act, loop_mode, loop_p, loop_i, il - loop_coda_start, "down");
        cb(cur, "ffn_out", il);
        return cur;
    }

    cur = build_ffn(cur,""")

    print("all anchors applied")


if __name__ == "__main__":
    main()
