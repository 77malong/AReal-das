# HCU 适配代码

`hcu_areal` 为官方 AReaL v2.1.0 提供 HCU 运行时适配。训练示例及 YAML 配置见
[examples](../examples/README.md)。

## 代码结构

- `launch.py`：读取统一 YAML，准备设备环境，并显式启动训练脚本和服务进程。
- `patch_init.py`：保留 AReaL v2.1.0 包入口的原有导出，并在启用 HCU 的 HIP 进程中激活公共补丁。
- `engine/bridge_imports.py`：在加载 AReaL 的 Megatron 模块时设置桥接默认值，并按需导入旧桥接依赖。
- `areal_adaptor.py`：集中登记补丁、模型开关和共享 AWEX 分派；各进程在自身入口只应用相关补丁。
- `patch_utils.py`：补丁注册、应用和回滚。
- `api/`、`infra/`、`engine/`、`models/`、`trainer/`、`workflow/`、`v2/`：按 AReaL 上游组件组织具体适配实现。
- `v2/weight_update/awex/fsdp_adapter.py`、`megatron_adapter.py`、`sglang_adapter.py`：分别对应
  AReaL 的三个 AWEX adapter；模型布局及公共预检位于同目录的辅助文件。
- `third_party/`：对 Megatron-Bridge 等第三方源码的适配，按其实际模块路径命名。
- `tests/unit/`：HCU 适配单元测试。
- `.github/scripts/`：CI 镜像检查、单元测试和模型冒烟入口。

原 `features_manager/` 中的登记逻辑已合并至 `areal_adaptor.py`。共享 AWEX 适配按模型开关统一分派，Gemma3
单独启用时也会登记所需的推理适配。旧自动启动目录和全局延迟导入机制已移除；模型和部署环境仍需分别验证。

共享钩子的诊断标识按启用模型选择：推理适配依次选择 Qwen3.5、GLM5、DeepSeek、Gemma3 的标识。Megatron 权重更新依次选择
GLM5、DeepSeek、Qwen3.5 的标识。标识用于定位注册项，实际分派还会检查对应模型开关。

项目使用 `3rdparty/AReaL`、`3rdparty/Megatron-LM-das` 和 `3rdparty/Megatron-bridge-das`
子模块；SGLang 由镜像提供。克隆后先运行 `git submodule update --init --recursive`。启动器在
`runtime.cache_dir` 指定的目录下缓存 HCU 包入口和上游源码路径。未指定时使用 `AREAL_CACHE_DIR` 或系统临时目录。
AReaL 模块从原始 checkout 加载。HCU 入口将默认桥接设为 Megatron-Bridge-das，并在旧桥接路径实际使用时才加载
`mbridge`、模型注册和 HF 权重读写助手。显式设置 `bridge_type: mbridge` 时沿用旧桥接。

启动器会把缓存入口和项目内 Megatron、Bridge 加入各进程的 Python 路径，同时保留镜像中的
SGLang。多机运行时各节点需要使用相同的代码路径、镜像和缓存路径；对于已有 Ray 集群，缓存入口必须位于所有节点可访问的位置，或者先在每个节点执行
`python -m hcu_areal.launch --install-init` 并使用相同的 `AREAL_CACHE_DIR`。

通过启动器设置 `HCU_AREAL_ENABLE=1` 后，导入缓存入口中 `areal` 的 HIP 进程会应用公共补丁，不会预先导入 Megatron 或
SGLang。直接导入未经处理的子模块不会启用 HCU 入口。训练与推理后端所需补丁仍在明确的组件边界按需安装；自行启动训练脚本时使用
`python -m hcu_areal.launch --driver 脚本路径 脚本参数`。已启动的 Python 进程不会自动更新补丁。

AWEX 训练和推理元数据诊断仅在设置 `HCU_AREAL_PATCH_TRACE_DIR` 时登记；这不影响模型权重转换和传输前检查。

controller、gateway 和 Gemma3 视觉工作流采用对应路径中的显式适配实现；升级 AReaL
时需重新审阅这些适配。模型适配按目标模型分发，具体精度与布局边界见专项验证材料。

DeepSeek R1 的官方检查点使用 FP8 E4M3、128×128 分块和 `weight_scale_inv`。训练端加载交给固定版本的
Megatron-Bridge-das。AWEX 权重同步由相应训练和推理适配器处理。完整官方 FP8 检查点的端到端训练待验证。

## Megatron v2 AWEX 模型适配

- Qwen3.5/3.6‑35B‑A3B 的 `qwen3_5_moe` 和 Qwen3.8‑27B 的 `qwen3_5` 共用 Megatron 导出流程。它们分别使用
  Bridge 的 MoE 和 dense 语言模型映射，并共用视觉塔映射。导出会把融合的注意力与 Gated DeltaNet 权重拆成 SGLang
  可接收的布局。此路径支持未量化、关闭 LoRA 和 MTP 的训练。Qwen3.8 示例使用 TP2 × PP2，AWEX 按流水线阶段聚合权重，以控制临时显存。
- DeepSeek‑V4‑Flash 使用 Bridge 流式导出。发送端按 UE8M0 比例量化，接收端写入 SGLang
  融合投影和专家权重的视图。已验证路径使用每个推理副本 TP2、PP1、EP1 和镜像的 FP4 专家转 FP8 路径。
- DeepSeek‑V4‑Flash 示例设置 `HCU_AREAL_MCORE_DEV_COMPAT=1`。该开关适配
  [示例指定的 Core dev](../examples/README.md#deepseek-v4-flash-megatron)，恢复 AReaL v2.1.0 所需的
  checkpoint 工厂，在无梯度上下文构建 CPU 卸载优化器，并使用 Core 自带的梯度范数和裁剪实现。

## Megatron 优化器 CPU 卸载

默认不启用。可在启动配置的 `runtime.env` 中设置 `HCU_AREAL_OPTIMIZER_CPU_OFFLOAD_FRACTION`，取值为
`(0, 1]`，将该比例传给 Megatron 的优化器 CPU 卸载配置。按参数张量分配时，实际比例可能不完全相同。可选设置
`HCU_AREAL_OPTIMIZER_PIN_CPU_GRADS: 'false'`，关闭 CPU 梯度缓冲的锁页；不设置时沿用 Megatron
默认值。该开关必须与卸载比例同时设置。

CPU 卸载使用 Megatron 的混合设备优化器，CPU AdamW 状态为 FP32，即使训练配置中的优化器名为
`adam_bf16`。锁页设置可能影响传输效率；完整模型的显存、主机内存和训练数值需要在目标环境中验证。

可选设置 `HCU_AREAL_MEGATRON_AWEX_RELEASE_GRADS: '1'`，在优化器更新后的常规 Megatron AWEX 权重同步期间暂时释放
DDP 梯度缓冲，同步结束后重新分配并清零。此设置不备份梯度，适用于同步后下一轮会重新计算梯度的训练流程；DTE
路径沿用其已有的缓冲管理。默认不启用，具体模型仍需验证同步及后续训练。

## L20 固定 rollout 的注意力后端对照

官方 AReaL v2.1.0 基准为 [areal-project/AReaL `ecc8b0e4dfb4e3965f67121a5c87866a07c390ae`](https://github.com/areal-project/AReaL/commit/ecc8b0e4dfb4e3965f67121a5c87866a07c390ae)。L20 回放使用 Megatron Core `4b4acac9a1d28ea6829c8d4f566d75698a21249d` 和 Megatron Bridge `51885cf132b2814188b6855c25a8588254274c2a`。

在本项目根目录执行以下命令，从已初始化的官方子模块导出基准和实验源码。将需要运行的源码目录只读挂载到 L20 容器的 `/AReaL`。

```bash
set -euo pipefail
base_commit=ecc8b0e4dfb4e3965f67121a5c87866a07c390ae
patch_file="$PWD/hcu_areal/third_party/areal/megatron-attention-backend.patch"
run_sources=$(mktemp -d)
mkdir "$run_sources/official" "$run_sources/unfused"
git -C 3rdparty/AReaL archive "$base_commit" | tar -x -C "$run_sources/official"
cp -a "$run_sources/official/." "$run_sources/unfused/"
GIT_CEILING_DIRECTORIES="$run_sources" git -C "$run_sources/unfused" apply --check "$patch_file"
GIT_CEILING_DIRECTORIES="$run_sources" git -C "$run_sources/unfused" apply "$patch_file"
grep -n 'provider.attention_backend = AttnBackend' "$run_sources/unfused/areal/models/mcore/registry.py"
```

在实验回放 YAML 的现有 `actor.megatron` 下加入以下设置。

```yaml
actor:
  megatron:
    bridge_type: megatron-bridge
    attention_backend: unfused
```

`attention_backend` 省略或为 `null` 时沿用 provider 的默认值。显式值 `auto` 和 `unfused` 适用于 `megatron-bridge`。
`unfused` 在模型创建前设置 Megatron provider，使训练前向和 `prox_logp` 重算都使用 TE 的 Unfused Attention。
启动各 rank 时清除继承的 `NVTE_FLASH_ATTN`、`NVTE_FUSED_ATTN` 和 `NVTE_UNFUSED_ATTN`，由 Megatron 初始化这些变量。

官方基准使用原始 `--config`，实验使用添加该设置的 `--config`。两次都向 `--capture-config` 传原始采集配置，使用同一模型、fixture 和镜像。用 `--steps 1 --trace-first-step` 核对两条前向实际选中的算子、`train_logp` 与 `prox_logp` 的差异，以及它们与 rollout logp 的差异。

### 2026-11-30 回放结果

在 `nv-pro5000` 的 4 张 L20 上，使用镜像 `sha256:eddbecb5d6936b1015b8d9c3d732b3056cc8d3b0139140068c8ab69f8f6a07a0`，重新跑了官方 `auto` 首步和补丁版 50 步。补丁版成功更新 50/50 步，处理 446,094 个有效 token。逐步 batch 哈希及有效 token 数均与历史 L20 官方 50 步基准一致。

| 运行 | 训练前向 | `prox_logp` 重算 | 首步 train 与 prox 平均绝对差 | 首步 prox 与 rollout 平均绝对差 | 首步 actor loss |
| --- | --- | --- | ---: | ---: | ---: |
| L20 官方 `auto` | `UnfusedDotProductAttention` | `FusedAttention` | 1.03140979 | 0.00856951 | 0.27597344 |
| L20 补丁 `unfused` | `UnfusedDotProductAttention` | `UnfusedDotProductAttention` | 0 | 1.03148288 | -0.02215643 |
| 11 月 26 日 HCU BW1000 探针 | FlashAttention 2.8.4 | FlashAttention 2.8.4 | 0.00044935 | 0.00835816 | 0.00003492 |

L20 两次首步的 5,664 个有效 token 上，`train_logp` 逐元素相同。补丁版 50 步的 `mean(abs(actor_loss))` 为 `0.01610760`，历史官方 `auto` 50 步为 `0.16955366`，11 月 26 日 HCU 的两轮为 `0.00037543` 和 `0.00034579`。HCU 后端来自 `bw67` 的 TE 调试日志，训练与重算各有 30 次后端选择，均选中海光版 `2.8.4+dtk2610.torch2130.2610211904.g0f1a5a`。11 月 30 日三镜像对照没有采集逐次后端选择。

L20 原始日志、逐步指标和 `comparison.json` 位于 `nv-pro5000:/public2/home/malong01/AReal-das-fixed-rollout/logs/qwen35-l20-attention-patch-20261130.XFP4C9/`。

## 验证

```bash
export PYTHONPATH="$(python3 -m hcu_areal.launch --pythonpath)"
python3 -m pytest -q tests/unit
```

单元测试使用 CPU 张量，不验证完整模型或 HCU 通信。测试范围及硬件冒烟入口见 [tests/README.md](../tests/README.md)。
