# Looped Bonsai 27B on GPUWorks — 带 loopedqwen 适配器

把 [loopedqwen](https://github.com/jasontitus/loopedqwen) 的**循环深度 + `gated_workspace` 适配器**
搬到 Ternary Bonsai 2.5 27B（PTQ1_0，27B/1.76-bit）上，用 12 GB 消费级显卡（RTX 4070 SUPER）
**单卡单实例**跑起来，部署到 GPUWorks 推理平台。

> 这不是「把 core 块重复执行」的空壳。适配器的 6 826 万个参数（240 MB / 682 张量）——
> `WorkspaceEntry` 入口门控、`CrossPassMixer` 跨 pass 低秩消息、每层 rank-16 LoRA、
> `LoopCD-Hidden` 外推 —— 全部真的在 llama.cpp 的 qwen35 图里执行。

**结论先行：**

1. loopedqwen 的适配器是 hidden-state 级的运算（`cat[ns,na] @ A @ B`、per-head 交织的 q 增量），
   GGUF 里没有地方能"配置"它 —— 必须**同时**做两件事：把 core 块物理复制进 GGUF（每 pass 独立
   KV/GDN 状态，与 vLLM 的实现一致），再给 `qwen35.cpp` 打补丁把适配器算子插进图里。
2. 适配器的 slot 表（`pass_delta`/`rem_delta`/`gamma_pass`/`dkappa_pass`…）只有 7 行，索引是
   `(p-1, T-1-p)` 经 `_clamp_slot` 夹取 —— 所以烘焙时就能按目标 T **预折叠**进 `b_eff` / `g`，
   运行时零动态索引、零额外显存。
3. 单卡 12 GB 上，T=3（core 24–39 跑三遍）是唯一能同时保住 32K 上下文的档位；T=4 适配器更"原味"，
   但 9.79 GiB 权重只剩 ~8K 上下文。实测数据见第 4 节。

---

## 1. 参考实现到底做了什么

`loopedqwen` 的 `vllm_looped_qwen38/modeling_looped_qwen3_5.py`（第 955–1010 行）把一次前向拆成：

```
anchor  = prelude(L0..23)                       # 冻结
m0      = core(L24..39)                          # 冻结，pass 0
for p in 1..T-1:                                 # 额外的 pass，权重同 pass 0
    m_penult = m_prev
    x = WorkspaceEntry[p](anchor, m_prev)        # 入口门控：把 anchor 与上一 pass 的输出混合
    for i in 0..15:
        x = CrossPassMixer[p][i](x, m_prev)      # 每个 core step 之前（含 step 0！）
        x = CoreLayer[i](x)                      # 权重里带 per-pass rank-16 LoRA
    m_prev = x
m = LoopCD(m_prev, m_penult)                     # m + ω·(m - m_{T-2})，再 rms_match 回 m
coda = L40..63                                   # 前 12 层带 rank-16 LoRA
```

四个算子（`src/layers.py`）：

| 算子 | 公式 | 参数 |
|---|---|---|
| `WorkspaceEntry` | `out = anchor + tanh(g_s)·(rms_match(norm_s(s_prev), anchor) − anchor) + g_m·(([norm_s; norm_a] @ A) @ B)` | `entry_a[128,10240]`, `entry_b[5120,128]`, `g_state/g_mix` 各 base[5120] + pass/rem[7,5120] |
| `CrossPassMixer` | `out = x·(1+Δκ) + g·((norm(m_prev) @ A) @ B)` | `mix_a[128,5120]`, `mix_b[5120,128]`, `gamma/dkappa` 各 base + pass/rem[7,5120]（16 个 step 各一套） |
| `SlicedLoRALinear` | `out = W·x + (x @ A)·(B ⊙ (gate·α/r))` | `lora_a[16,in]`, `lora_b[out,16]`, `pass_delta/rem_delta[7,16]` |
| `LoopCD-Hidden` | `m + ω·(m − m_{T-2})`，然后 `rms_match` 回 `m` | `ω=0.15`，`ref="prev"` |

关键细节（都是踩过的坑）：

- **`g_state` 是 `torch.tanh(gs)` 逐元素算的**，不是乘个常数。
- **全注意力层（core step 3/7/11/15）的 LoRA 走 `self_attn.q/k/v/o_proj`**，其余 12 个 step 走
  `linear_attn.in_proj_qkv/a/b` + `out_proj`。q 还要按头与 gate **交织**（`q0 g0 q1 g1 …`）。
- **`LoopCD` 的参考向量是 `m_{T-2}`**（不是 `m_0`，也不是 `m_{T-3}`）。
- **mixer 对 step 0 也生效**：`entry → mixer[0] → layer0`。

## 2. 在 llama.cpp 里怎么落地

```
                    ┌── 烘焙期（一次性，28 秒）──────────────┐
base GGUF ──► loopify_gguf.py ──► looped GGUF（T 份 core 块 + 适配器张量）
                    └───────────────────────────────────────┘
                                     │
                          ┌── 运行期（每层）──────────────┐
                          │ qwen35.cpp（打了补丁）        │
                          │  pre-hook : entry / mixer     │
                          │  layer    : 6 处 LoRA 钩子    │
                          │  post-hook: anchor/m0/m_p 捕获│
                          │             + LoopCD          │
                          └───────────────────────────────┘
```

1. **物理复制 core 块。** llama.cpp 的 `gguf_init_from_reader` 要求 tensor offset 严格按序紧贴，
   不能用 alias 共享数据区；而且循环本来就需要**每个 pass 各自的 KV 和 GDN 递归状态**
   （vLLM 也是这么做的）。T=3 时 `block_count 65 → 97`，文件 6.23 → 8.48 GiB。
   span 必须是 4 的倍数（层类型由 `i % 4` 决定），否则 SSM/注意力会错位。
2. **适配器预折叠后写进同一个 GGUF**（命名空间挂在 `blk.0.attn_norm.` 下，用 `TENSOR_NOT_REQUIRED`
   加载，缺了就等于关掉适配器）。
3. **C++ 侧只用 ggml 原生算子**（`rms_norm`/`mul_mat`/`concat`/`reshape_3d`），CUDA kernel 零改动，
   `-fa on`、MTP 投机解码、KV 量化全都照旧可用。

补丁由 `patch/patch_llama.py` 文本级注入，**每个锚点都 assert**，源码对不上就当场报错而不是悄悄
产出一个错的二进制：

```
patch_llama.py <llama.cpp-checkout>
  qwen35.cpp   : +适配器张量加载（自动探测 T）、pre/post hook、6 处 LoRA 钩子（含 q/gate 交织）
  models.h     : +loop_mode / loop_p / loop_i / loop_coda_start
  llama-model.h: +std::unordered_map<std::string, ggml_tensor*> loop_t
```

## 3. 单卡 12 GB 的取舍

T 越大越"原味"，但每多一个 pass 就多一份 core 块权重（**+1.31 GiB**）和一份 KV/GDN 状态：

| T | 文件 | 权重显存 | 12 GB 卡上能开的上下文 |
|---|---|---|---|
| 1（base） | 6.23 GiB | ~5.8 GiB | 128K+ |
| 2 | 7.07 GiB | ~7.1 GiB | 64K |
| **3** | **8.48 GiB** | **~8.5 GiB** | **32K** ← 推荐 |
| 4 | 9.79 GiB | ~9.8 GiB | 8K（勉强） |

## 4. 实测

RTX 4070 SUPER 12 GB（12282 MiB），`-ngl 99 -fa on -np 1`，单卡单实例，`--jinja`，KV q4_0。

<!-- MEASUREMENTS -->

## 5. 部署到 GPUWorks

派生 GGUF 不进镜像：镜像只加 `python3-minimal`、一个 17 KB 的烘焙脚本和 240 MB 适配器，
容器启动时用**已挂载的 base GGUF + 镜像内适配器**现场烘出 looped 文件（T=3 约 30 秒），
再 `exec llama-server`。

```
docker/
  Dockerfile.looped   # FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04 + 自编译的补丁版 llama.cpp
  start-looped.sh     # 烘 -> exec llama-server（LOOP_* / BONSAI_* 全走环境变量）
tools/
  loopify_gguf.py     # GGUF 重写 + 适配器折叠
  verify_bake.py      # 把烤进去的适配器读回来跟 ckpt 逐元素比对
  measure.sh          # 单卡显存/吞吐测量
patch/
  patch_llama.py      # 文本级打补丁（锚点全 assert）
  qwen35_loop.h       # 适配器算子（纯 ggml）
inference-template-looped.yaml
```

```bash
# 镜像：GitHub Actions 自动构建（tag `looped-t3-cuda12.8`）
ghcr.io/vicnoah/gpuworks-looped-bonsai-nvidia:looped-t3-cuda12.8

# 本地复现
docker build -f docker/Dockerfile.looped -t looped:t3 docker/
docker run --gpus all -e LOOP_PASSES=3 -e BONSAI_CTX=32768 \
  -v /path/to/base:/model:ro -v /path/to/cache:/cache -e LOOP_CACHE=/cache \
  -p 8080:8080 looped:t3
```

模板导入：GPUWorks → 推理模板 → 导入模板 → `inference-template-looped.yaml`。

## 6. 已知限制

1. **LoopCD 的 thinking 门控没做**：参考实现只在「思考段」施加 `ω=0.15` 的外推（非 thinking 请求
   保持 `ω=0`）。这里恒定施加，对纯 chat 请求会略微偏离参考。想关掉就 `LOOP_CD_OMEGA=0`。
2. **riccati_rho_guard / EchoLock 自适应停机没做**：`rho_guard=0`、`T` 固定，不做 T 的早停。
3. **`outlier_rms_thresh` 默认 0**（参考默认也是 0，行为一致），非 0 时需要额外通道掩码。
4. 烘焙在容器 `/tmp` 或挂载卷里，重启不保留；多副本各烘一份（N × 8.5 GiB 临时磁盘）。

## 7. 另一条路：vLLM

如果集群里有 48 GB 以上的卡，直接上 vLLM + loopedqwen 官方建模文件是更省事的路（能加载 bf16 适配器、
支持 thinking 门控与自适应停机）。12 GB 卡走不通：27B 的 bf16 权重就要 54 GB。
细节见 `vllm/README.md`。

## 8. 复现

```bash
# 1. 烘（含适配器）
python3 tools/loopify_gguf.py \
    Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf bonsai-looped-t3.gguf \
    --start 24 --end 40 --passes 3 \
    --adapter ckpt_200.safetensors --coda-layers 12
# ok: blocks 65 -> 97 (core 24..39 x3), tensors 866 -> 1938 (648 adapter),
#     data 8.47 GiB, file 8.48 GiB

# 2. 校验烘焙结果（逐元素对比 ckpt 重算值）
python3 tools/verify_bake.py bonsai-looped-t3.gguf ckpt_200.safetensors --passes 3

# 3. 打补丁 + 编译（CUDA 12.8 / sm_89）
python3 patch/patch_llama.py llama.cpp
cmake -S llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j --target llama-server

# 4. 跑
LOOP_PASSES=3 llama-server -m bonsai-looped-t3.gguf -ngl 99 -fa on -c 32768 \
      --cache-type-k q4_0 --cache-type-v q4_0 --jinja
```
