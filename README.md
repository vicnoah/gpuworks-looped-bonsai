# Looped Bonsai 27B on GPUWorks

把 [loopedqwen](https://github.com/jasontitus/loopedqwen) 的「循环深度」思想叠到 Ternary Bonsai 2.5 27B
上，**不改一行 C++、不重编译 llama.cpp**，用原生 `llama-server` 直接跑起来，并按 GPUWorks 推理模板的
方式部署到 12 GB 消费级显卡集群。

**结论先行：**

1. llama.cpp 的 qwen35 架构没有实现 `num_loops`，`--override-kv` 会被静默忽略，
   所以循环必须**烘进 GGUF 文件**（`tools/loopify_gguf.py`）。
2. 烘焙后的文件 `block_count 65 → 81`，标准 `llama-server` 就会真实执行 core 块 T 遍。
3. 在 RTX 4070 SUPER 12 GB 上实测（T=2，即 core 24–39 重复两遍）：

   | 配置 | 显存 | 解码速度 |
   |---|---|---|
   | base T=1，4K，f16 KV | 6509 MiB | 60.6 tok/s |
   | **looped T=2，32K，q4_0 KV + MTP** | **9349 MiB** | **72.3 tok/s** |
   | looped T=2，128K，q4_0 KV（无投机） | 10575 MiB | — |

   加上 MTP 投机解码后，T=2 反而**比 base 更快**（72.3 vs 66.7 tok/s）：循环加深让 draft 接受率上去了。

---

## 1. 为什么不能"打开一个开关"

| 路线 | 结论 |
|---|---|
| `llama-server --override-kv qwen35.num_loops=int:3` | **无效**。qwen35 的 `load_arch_hparams` 只读 `full_attention_interval`，不读 `num_loops`。实测 T=1 与"T=3"显存、速度完全一致（6959 MiB / ~56 tok/s）。 |
| 给 `qwen35.cpp` 打补丁 | 可行但要重编译 llama.cpp；本机到 GitHub 只有 5–33 KB/s，二进制拉不下来。 |
| 用 vLLM + loopedqwen 官方实现 | 官方 CUDA 路线要求 BF16 权重（27B ≈ 54 GB），我们只有 12 GB 卡。 |
| 用 mlx-serve | 仅 Apple Silicon。 |

llama.cpp 里的 `{arch}.num_loops` 机制只对"物理层数放大"的架构生效
（ouro / nanbeige / dory：`n_layer_phys * n_loops`），qwen35 不在其中。

## 2. 做法：把循环烘进 GGUF

`tools/loopify_gguf.py` 直接对 GGUF 做二进制重写：

```
block_count : 65  ->  65 + (T-1) * (end - start)         # T=2 -> 81
tensor 表   : blk.40..64  ->  blk.56..80                 # 整体后移 16
              blk.24..39  ->  blk.40..55                 # 物理复制一份
```

因为所有块都按逻辑层号排好，标准 `llama-server` 读到 81 层就会老老实实跑 81 层 —— 也就是 core 段跑了两遍。

三个实现要点（都是踩过的坑）：

1. **必须物理复制，不能共享 offset。** llama.cpp 的 `gguf_init_from_reader` 要求 tensor offset 严格按序紧贴，
   用 alias 复用同一段数据区会直接报
   `tensor 'blk.40.attn_gate.weight' has offset ..., expected ...`。
2. **span 必须是 4 的倍数。** 层类型由 `i % full_attention_interval`（=4）决定，后移 16 层是 4 的倍数，
   全注意力/SSM 的排布才不会错位。复制 12 层就会把 SSM 层变成注意力层，权重形状对不上。
3. **未修改的 KV 按原始字节拷贝。** Bonsai 的 tokenizer 有 24 万条 merges，重新编码一次会跑 4 分钟以上
   （实测卡死）；直接按记录的字节区间搬运，全程 28 秒。

代价（T=2）：

| 项 | T=1 | T=2 | Δ |
|---|---|---|---|
| 文件 | 6.23 GiB | 7.07 GiB | +0.84 GiB |
| 显存（16K/q8_0） | 6789 MiB | 8263 MiB | +1474 MiB |
| 解码（无投机） | 60.6 tok/s | 48.8 tok/s | 0.81× |
| 全注意力层数 | 16 | 20 | +25%（KV 随之 +25%） |

## 3. 实测数据

RTX 4070 SUPER 12 GB（12282 MiB），`llama.cpp b12220`，`-ngl 99 -fa on -np 1`，单卡。

| 模型 | ctx | KV | MTP | 显存 | 解码 tok/s |
|---|---|---|---|---|---|
| base T=1 | 4096 | f16 | off | 6509 MiB | 60.6 |
| base T=1 | 16384 | q8_0 | off | 6789 MiB | — |
| base T=1 | 8192 | q4_0 | on | — | 66.7 |
| looped T=2 | 4096 | f16 | off | — | 48.8 |
| looped T=2 | 16384 | q8_0 | off | 8263 MiB | 50.3 |
| looped T=2 | 32768 | q4_0 | off | 8319 MiB | — |
| looped T=2 | 32768 | q4_0 | on | 9349 MiB | — |
| looped T=2 | 65536 | q4_0 | on | 10231 MiB | — |
| looped T=2 | 131072 | q4_0 | off | 10575 MiB | — |

质量抽查（`--temp 0`）：

- 蝙蝠球问题：T=1 与 T=2 都答 `0.05`，都给出了正确方程。
- 写一首 autumn leaves 俳句：T=1 卡在凑音节上没写完；T=2 给出
  `crimson leaves drift down / swirling in the amber wind / touching the cold earth`（5-7-5 正确）。

样本太小，只能说明**没有明显退化**，不代表质量提升 —— 见第 6 节。

## 4. 部署到 GPUWorks

设计取舍：**7 GiB 的派生 GGUF 不进镜像**。镜像只加 `python3-minimal` 和一个 9 KB 脚本，
推送时只传十几 MB 的增量层；容器启动时用 28 秒从平台已下载的 base GGUF 现场烘出 looped 文件。

```
docker/
  Dockerfile          # FROM ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8
  start-looped.sh     # 烘 -> exec llama-server
tools/
  loopify_gguf.py     # GGUF 重写器
inference-template-looped.yaml
```

```bash
# 1. 构建（只需一次，约 90 秒；改了 loopify 才需要重建）
docker build -f docker/Dockerfile -t ghcr.io/vicnoah/gpuworks-bonsai-nvidia:looped-t2-cuda12.8 .
docker push ghcr.io/vicnoah/gpuworks-bonsai-nvidia:looped-t2-cuda12.8
# 也可以交给 CI：push 到 main 时 .github/workflows/build-push.yml 自动构建

# 2. 导入模板
#    GPUWorks -> 推理模板 -> 导入模板 -> inference-template-looped.yaml
```

已实测的端到端结果（`local/looped-t2:cuda12.8`，RTX 4070 SUPER）：

```
loopify: baking T=2 (core 24..39) from /md/...PTQ1_0-mtp.gguf
-> /tmp/looped/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-loop2.gguf   7,589,448,640 B (7.07 GiB)
health 200 after ~30 s，显存 9349 MiB，/v1/chat/completions 正常返回
```

模板里有三档规格：

| spec | ctx | KV | MTP | `gpu_memory_mib_per_device` | 实测占用 |
|---|---|---|---|---|---|
| `bonsai-loop2-27b-cuda-12g-32k` | 32768 | q4_0 | on | 9600 | 9349 MiB |
| `bonsai-loop2-27b-cuda-12g-64k` | 65536 | q4_0 | on | 10200 | 10231 MiB |
| `bonsai-loop2-27b-cuda-8g-16k` | 16384 | q8_0 | off | 8600 | 8263 MiB |

> `gpu_memory_mib_per_device` 是**调度声明值**，不是实际占用。12 GB 卡调度器只报 ~10800 MiB 可用
> （预留 ~1.2 GiB 驱动/碎片），所以声明值必须 ≤ 10800，哪怕进程真实占用更高。

`weights` 仍然指向 modelscope 上的**原始** GGUF —— 派生文件是运行时产物，不需要对外托管任何 7 GB 权重。

## 5. 调参

`start-looped.sh` 全部走环境变量，模板里改 `env` 即可：

| 变量 | 默认 | 说明 |
|---|---|---|
| `LOOP_PASSES` | 2 | 循环次数 T；3 预计再 +1.8 GiB 显存、约 -0.15× 速度 |
| `LOOP_START` / `LOOP_END` | 24 / 40 | core 段，对应 loopedqwen 的 `core_start=24, core_end=40` |
| `BONSAI_CTX` | 32768 | 上下文 |
| `BONSAI_KV_TYPE` | q4_0 | KV cache 量化 |
| `BONSAI_SPECULATIVE` | 1 | MTP 投机解码（改写后 MTP 头变成 blk.80，仍然可用） |
| `LOOP_CACHE` | /tmp/looped | 派生 GGUF 落盘位置，可挂卷复用 |

## 6. 已知限制

1. **这是"纯重复"，不是训练出来的循环。** loopedqwen 的收益来自 `gated_workspace`
   （62.8 M 参数的入口/出口门控）与 `LoopCD-Hidden`（ω=0.15）；我们只重复了冻结的 base 权重，
   相当于论文里的 Core-Repeat 基线，**没有**那 240 MB 适配器权重带来的增益。
   要在 GGUF 路上补上它，需要把适配器合并进各层权重（等价于 llama.cpp 侧的 per-layer gate），
   目前没做。
2. T=3 只做了结构推演（`block_count 97`），没有实测加载与质量。
3. 层类型依赖 `i % 4`，所以 `LOOP_START/END` 必须落在 4 的倍数上，否则会静默错位。
4. 派生文件在容器内 `/tmp`，重启即丢（28 秒重烘）；多副本各自烘一份，占用 N × 7 GiB 临时磁盘。

## 7. 另一条路：vLLM

如果集群里有 48 GB 以上的卡，vLLM 才是正路 —— 直接用 loopedqwen 的
`modeling_looped_qwen3_5.py`，它能真正加载 `gated_workspace` 适配器、支持 `num_passes`、
`loop_cd_omega` 和 MTP 投机解码，而不用把权重物理复制一遍。

平台已经有现成的 `gpuworks/gpuworks-runner:cuda13.0-vllm0.30.0-r4` 运行镜像，
需要做的只是：把 looped 的建模文件注册进 vLLM 的模型注册表，并把适配器权重融进 base。
细节见 `vllm/README.md`。

## 8. 复现

```bash
# 原始 -> looped
python3 tools/loopify_gguf.py \
    Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
    bonsai-looped-t2.gguf --start 24 --end 40 --passes 2
# ok: blocks 65 -> 81 (core 24..39 x2), tensors 866 -> 1078, data 7.06 GiB, file 7.07 GiB

# 冒烟
llama-cli -m bonsai-looped-t2.gguf -p "What is 17*23?" -n 64 --temp 0 -st \
          -ngl 99 -fa on -c 8192
```
