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
3. 单卡 12 GB 上，T=3（core 24–39 跑三遍）是唯一能同时保住 **64K** 上下文的档位；T=4 适配器更"原味"，
   但 9.79 GiB 权重只剩 ~16K 上下文。实测数据见第 4 节。

---

## 0. 为什么不直接用官方后端

官方（`jasontitus/loopedqwen`）有两条后端，都不覆盖「12 GB NVIDIA 单卡 + Bonsai」：

| 后端 | 形态 | 门槛 | 本场景可用 |
|---|---|---|---|
| `mlx-serve` 插件 v0.3.5（`liblooped_qwen38.dylib`） | Apple Silicon / Metal | 16–24 GB Mac，16k–32k 峰值 12.1–12.6 GB 统一内存 | ✗ 非 macOS |
| `vllm_looped_qwen38` v0.3.1（`install_cuda.sh`） | NVIDIA / CUDA | BF16 需 ≥75 GB，FP8 需 ≥48 GB；vLLM 不支持 1.76-bit ternary GGUF | ✗ 显存差 4–6 倍 |
| **本仓库**（llama.cpp + 补丁） | NVIDIA / CUDA | **1×12 GB，64K** | ✓ |

那条「Bonsai 1.76-bit MTP」的更新（`0% → 71.8%–79.3%` 接受率、`+41%` `<think>` 解码、
`~1.3 GB` 省内存）落在 **MLX 插件**上，README 原文是
`plugs zero-shot into … Prism's 1.76-bit Ternary Bonsai 2.5 27B … via native mlx-serve plugin v0.3.5`，
配套产物是 macOS 的 `liblooped_qwen38.dylib` 与 `mlx-serve-plugin/`；仓库 map 里没有任何
llama.cpp / GGUF 后端。所以这里不是重复造轮子，是补官方缺的那一格 —— 而且只补这一格。

反过来，官方文档也支持这里的做法：

- **适配器本来就能 zero-shot 插到 Bonsai 上**（官方实测 KL 相对 8-bit 从 `0.217` 降到 `0.160`），
  这正是本仓库做的折叠。
- 官方 `To Explore Next` 第 2 条把 vLLM 侧的 MTP 投机列为**尚未接线**；本仓库的 llama.cpp 版
  已经跑通 —— 同一个 looped 模型，关掉 MTP 是 36.5 tok/s，打开是 61.4 tok/s。

### Hadamard 基底：折叠适配器时最容易踩的坑

Bonsai 的 GGUF 带 `prism.hadamard.version=1`、`block_size=1024`、`axis=input-last-dimension`，
一批权重（`output.weight`、`blk.*.attn_qkv`、`blk.*.attn_gate`、`blk.*.ssm_out`、`blk.*.ffn_down` …）
在量化时被同时旋转过。所以 LoRA delta **不能**加进权重（那是另一个基底），必须加在 matmul 的
**输出**上、用**未旋转**的输入去算。fork 自己的注释就是契约：

```cpp
// a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
ggml_tensor * cur_mm = build_hadamard_input(w, cur);
```

本仓库的钩子正是「读 `cur` → `[norm(x)@A]@B` → 加到 matmul 结果」，与契约一致；若把 delta 直接
写进量化权重，适配器会退化成噪声。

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

| T | 文件 | 权重显存 | 12 GB 卡上能开的上下文（实测） |
|---|---|---|---|
| 1（base） | 5.81 GiB | 5944 MiB | **192K**（11312 MiB） |
| 2 | 7.18 GiB | 7330 MiB | **128K**（11473 MiB） |
| **3** | **8.48 GiB** | **8688 MiB** | **64K 稳 / 80K 到顶** ← 推荐 |
| 4 | 9.79 GiB | ~10030 MiB | ~32K（估算，未实测） |

推荐 T=3：权重只比 T=2 多 1.36 GiB，换来一个完整的额外 core pass，而 64K 上下文在
12 GB 卡上仍然站得住。这是「单卡单实例 + 上下文不能太低」这条约束下的最优档。
如果业务更吃上下文而不是循环深度，T=2 + 128K 是现成的替代档（实测 11473 MiB / 50.4 tok/s）。

## 4. 实测

RTX 4070 SUPER 12 GB（12282 MiB），`-ngl 99 -fa on -np 1`，单卡单实例，`--jinja`，KV q4_0，
MTP 投机解码开启（`--spec-type draft-mtp --spec-draft-n-max 3`）。

### 4.1 上下文与显存（T=3，含 q/gate LoRA 的完整适配器）

| 上下文 | 显存 | decode | prefill |
|---|---|---|---|
| 16K | 10310 MiB | 67.2 tok/s | — |
| 32K | 10910 MiB | 61.1 tok/s | — |
| 48K | 11366 MiB | 64.0 tok/s | — |
| **64K** | **11870 MiB** | **63.8 tok/s** | **544 tok/s** |
| 80K | 11950 MiB | 55.8 tok/s | — |
| 96K | — | 2.8 tok/s | 层被挤到 CPU，不可用 |

- 每 1K 上下文约 **30 MiB** KV（q4_0，K/V 同精度），每 16K 约 480 MiB。
  裸卡真实天花板在 **64K–80K** 之间：80K 还能 55.8 tok/s，96K 就掉到 CPU 上（2.8 tok/s）。
- **吞吐几乎不随上下文下降**：循环模型的成本在权重带宽，不在 KV。所以能开 64K 就开 64K，
  没有理由为了速度退回 32K。
- prefill 必须在长 prompt 上量：5.2K token 的 prompt 实测 **544 tok/s**；短 prompt 报出的
  20–30 tok/s 全部是请求延迟，不是算力。
- 纯重复（`loop3-noq`，无 q/gate LoRA）在 32K 是 10838 MiB，加上 12288×16 的 q/gate 适配器后
  10910 MiB —— 适配器本身只占 72 MiB。

### 4.1.1 为什么不是基座那种 192K

同一个 GGUF、同一张卡，基座的 192K 档实测 11312 MiB 还有 970 MiB 余量（见 `gpuworks-bonsai-nvidia`），
循环 T=3 却只能 64K–80K。差在三笔账同时上涨：

| 项 | 基座 T=1 | 循环 T=3 | 变化 |
|---|---|---|---|
| 权重常驻 | 5944 MiB | 8688 MiB | **+2744 MiB（+46%）** |
| 全注意力层数（决定 KV） | 16 | 24 | ×1.5 |
| KV / 1K 上下文 | 19.1 MiB | 30.0 MiB | ×1.57 |
| 非权重固定开销 | ~1700 MiB | ~1262 MiB | — |

按这套系数，T=3 想开 192K 需要 `8688 + 192×30 + 1262 ≈ 15.7 GiB`，超了 3.4 GiB，物理上不可能。

权重这一项是 llama.cpp 特有的代价：KV 与 GDN 递推状态都按 **block index** 分配，而 GGUF 的
tensor offset 不允许 alias，所以每个 pass 必须有自己的一份 core 块副本 —— 每多一遍 +1358 MiB。
vLLM 那边靠 per-pass prefix 让缓存管理器分配独立状态，权重可以按引用共享，所以官方文档里
「0 extra GB of base weights」对 vLLM 成立，对这里不成立。

T 与上下文的对应关系（同一张 12 GB 卡实测）：

| 循环 | 权重文件 | 裸卡可跑的最大上下文 | 该档 decode |
|---|---|---|---|
| T=1（基座） | 5.81 GiB | 192K（11312 MiB） | 66–69 tok/s |
| **T=2** | **7.18 GiB** | **128K（11473 MiB）** | **50.4 tok/s** |
| T=3 | 8.48 GiB | 64K 稳 / 80K 到顶 | 63.8 / 55.8 tok/s |

平台预算还要再减 **1223 MiB** 预留（`12282 − 1223 = 11059`），所以 T=3 在平台上声明 11000 时
只够 32K；48K 需要实际 11387 MiB（超声明 387 MiB，与旧 192K 档同等风险）；T=2 则能在
平台上保住 128K。

### 4.1.2 关掉 MTP 能换回多少上下文

MTP 投机解码本身要额外占一份草稿上下文，所以它是和上下文抢显存的两个东西。同一份
T=3 权重、同样 KV q4_0，只把 `--spec-type draft-mtp` 去掉：

| 配置 | 上下文 | 显存 | decode |
|---|---|---|---|
| T=3 + MTP | 64K | 11870 MiB | **63.8 tok/s** |
| T=3 + MTP | 80K | 11950 MiB | 55.8 tok/s |
| T=3 关 MTP | 96K | 11499 MiB | 39.7 tok/s |
| T=3 关 MTP | 112K | 11627 MiB | 10.2 tok/s（掉 CPU） |

也就是说 MTP 大约值 32K 上下文：开着是 64K 稳、80K 到顶；关掉能到 96K，但 decode 掉到
39.7 tok/s（这也是不开投机时的正常水平）。

按「上下文 × 速度」两条轴算，**T=2 + MTP 的 128K / 50.4 tok/s 同时优于 T=3 关 MTP 的
96K / 39.7 tok/s** —— 所以要长上下文，减一遍循环比关 MTP 更划算；T=3 关 MTP 只是
「不想动循环深度、又必须再长一点」时的补丁档。

### 4.2 质量：teacher-forced NLL

`/v1/completions` 不回吐 prompt 的 logprob，所以用 `/tokenize` 取到精确 token 序列后逐个位置
要 1 token、`n_probs=150`，从 top-k 里读**真实下一个 token** 的概率（`tools/nll.py`，
300 个位置约 2 分钟，prompt cache 让每步只算 1 个 token）。语料是同一段 300 token 英文散文，
各变体均计分 269 个位置：

| 变体 | mean NLL | ppl | Δ vs 基座 |
|---|---|---|---|
| 基座 T=1 | 2.16252 | 8.693 | — |
| **循环 T=3，`LOOP_QG_PERM=1`** | **2.15816** | **8.655** | **−0.004** |
| 循环 T=3，`LOOP_QG_PERM=0` | 2.17864 | 8.834 | +0.016 |
| 循环 T=3，无 q/gate LoRA | 2.15443 | 8.623 | −0.008 |

三点结论：

1. **行序必须是 `perm=1`**。GGUF 里 `attn_q.weight` 是按 head 交错的
   `[q_h0|gate_h0|q_h1|gate_h1|…]`（`qwen35.cpp` 里 `Qcur`/`gate` 两个 `view_3d` 的
   `nb1 = esz*hd*2`、gate 偏移 `esz*hd` 就是证据），而检查点的 q_proj LoRA 是
   `[q_all|gate_all]` 分块；`perm=0` 等于把 delta 的行序打乱再注进去，是四个变体里唯一
   明显退化的那个。`LOOP_QG_PERM` 默认就是 1，正常不需要动。
2. **q/gate LoRA 在这个检查点（step 200）贡献很小** —— 开不开、开对开错都在 0.02 nat
   以内。它是 rank-16、只挂在 `routing_and_out` 目标上，主要表达力在 WorkspaceEntry /
   CrossPassMixer（rank 128）和 LoopCD 上。
3. 循环 T=3 在这段散文上略优于基座 T=1，属于"不吃亏"的量级；循环的价值在深度泛化，
   不在同分布困惑度 —— 这类小样本 NLL 只适合做**同架构内的 A/B**（行序、slot 折叠），
   不适合用来宣称模型变强了。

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
  sweep.sh            # 批量扫 T × 上下文，报显存/decode
  bench.sh            # 长 prompt 测真实 prefill，不算请求延迟
  nll.py              # teacher-forced NLL（逐位置 n_probs，用来 A/B 适配器）
  ab_qg.sh            # q/gate 行序 A/B（perm=1 vs perm=0）
  ask.py / cmp.py     # 单实例 / 多实例对照生成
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
