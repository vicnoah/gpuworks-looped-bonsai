# vLLM 路线（设计稿，未在本集群验证）

> 状态：**未实测**。本文只说明"如果要在 vLLM 上跑 looped Bonsai 需要做什么"，
> 因为本集群是 6×RTX 4070 SUPER 12 GB，物理上装不下这条路的权重。
> 已验证可跑的是 `../README.md` 里的 GGUF 路线。

## 为什么这条是"正路"

GGUF 路线把 core 段**物理复制**了一遍，得到的是"冻结权重的纯重复"（Core-Repeat 基线）。
vLLM + loopedqwen 的官方实现能做到 GGUF 做不到的三件事：

| 能力 | GGUF（本仓库） | vLLM（官方） |
|---|---|---|
| `gated_workspace` 适配器（62.8 M / 240 MB） | ✗ 无法加载 | ✓ 真正的循环门控 |
| `LoopCD-Hidden`（ω=0.15，跨 pass 残差混合） | ✗ | ✓ |
| 权重复制开销 | +0.84 GiB 磁盘 / +1.47 GiB 显存 | 0 |
| 引擎改动 | 无（改文件） | 需注册自定义建模 |

`gated_workspace` 不是能"融进权重"的东西 —— 它在每次 pass 的入口/出口做加权注入，
是前向逻辑，所以必须在建模层实现，不能靠 merge LoRA 的方式绕过。

## 硬件门槛

| 精度 | 权重 | 最低配置 |
|---|---|---|
| BF16 | ~54 GB | 2×48 GB（TP=2）或 4×24 GB |
| FP8（W8A8，sm89+） | ~28 GB | 1×48 GB；或 2×24 GB |
| 4-bit（AWQ/GPTQ，需先量化） | ~15 GB | 2×12 GB（TP=2），但量化会打断 loop 适配器的数值假设 |

RTX 4070 SUPER 是 sm89，FP8 张量核是有的，但 28 GB 权重装不进 12 GB 卡 —— 这就是本集群必须走 GGUF 的原因。

## 需要准备的文件

来自 [loopedqwen](https://github.com/jasontitus/loopedqwen)：

```
modeling_looped_qwen3_5.py     # 建模实现（本仓库 src/ 下有一份快照）
ckpt_200.safetensors           # gated_workspace 适配器，约 240 MB
config.json                    # 含 num_passes / core_start / core_end / loop_cd_omega
```

对应到本仓库的 `src/modeling_looped_qwen3_5.py`，关键默认值是：

```python
LoopedRuntimeConfig(
    num_passes=3,          # T，官方默认 3，不是 2
    core_start=24,
    core_end=40,
    loop_cd_omega=0.15,
    loop_cd_ref="prev",
)
```

## 接入 vLLM 的方式

vLLM 0.30 支持通过 `--model-impl` + 外部模块注册自定义建模：

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --trust-remote-code \
  --model-impl modeling_looped_qwen3_5 \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice
```

`modeling_looped_qwen3_5.py` 里需要有 `register_model()` 或 `ModelRegistry.register_model(...)`
把 `LoopedQwen3_5ForCausalLM` 挂到架构名上；不同 vLLM 版本这个入口叫法不同，需要按版本改。

## GPUWorks 侧的骨架

平台已有现成运行镜像 `gpuworks/gpuworks-runner:cuda13.0-vllm0.30.0-r4`（32 GB），
不需要从零做 vLLM 环境，只要把建模文件和适配器塞进去：

```dockerfile
FROM gpuworks/gpuworks-runner:cuda13.0-vllm0.30.0-r4

# 建模文件 + 适配器（适配器不进镜像的话，改由 weight source 挂到
# GPUWORKS_MODEL_PATH，再在启动脚本里软链到模型目录）
COPY modeling_looped_qwen3_5.py /opt/looped/
COPY ckpt_200.safetensors       /opt/looped/

ENV PYTHONPATH=/opt/looped
COPY start-looped-vllm.sh /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/start-looped-vllm.sh"]
```

模板形状与 `inference-template-looped.yaml` 一致，只改三处：
`image`、`weights.sources`（改成含适配器的 HF/MS 仓库）、`manual_command`（换成 `vllm serve`）。

## 迁移到 vLLM 前必须先确认的两件事

1. **建模文件与 vLLM 0.30 的接口兼容性。** loopedqwen 的 `modeling_looped_qwen3_5.py`
   是按某个具体版本写的（`forward()` 里直接操作 `workspace_entries` / `cross_pass_mixers`），
   跨小版本大概率要改 `Attention` / `MLP` 的构造签名。
2. **`num_passes` 与 MTP 投机解码的交互。** 官方 vLLM 分支带 MTP draft head，
   但循环后 draft 的接受率变化没有公开数据；GGUF 路线实测 T=2 的接受率反而更高（72.3 vs 66.7 tok/s），
   可以作为参考预期。
