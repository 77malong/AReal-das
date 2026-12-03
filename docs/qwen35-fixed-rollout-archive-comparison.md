# 2026-11-30 Qwen3.5-2B 固定 rollout 镜像对照

在 `m09r2n10` 的同一组 4 张 BW1000（`gfx936`）上，用原实验的 50 批 rollout 和 `megatron:d2p1t2` 配置顺序回放。四张卡的 PCI 地址为 `85:00.0`、`b5:00.0`、`d5:00.0`、`f5:00.0`。每轮从同一份初始权重开始。10 个模型文件、配置及每一批 rollout 的 SHA-256 均与原实验 manifest 相符。回放直接使用已保存的输入。[官方模型 revision](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)

各轮挂载同一份源码，分别为 AReaL-das `73afbc4`、AReaL `ecc8b0e`、Megatron-LM-das `7f5fedf` 和 Megatron-Bridge-das `b220d60`。回放从挂载的 checkout 加载 Megatron Core `0.19.2` 和 Megatron Bridge `0.6.1`。每个镜像单独使用 Triton 缓存，同一镜像的两轮复用该缓存。

选择回放节点时，`m09r2n10` 的 `/data/docker` 所在分区有约 587 GiB 可用，且容器内 Torch 在四张卡上通过设备检查。`m09r2n09` 的磁盘有足够空间，但宿主机执行 `rocminfo` 时 `/dev/kfd` 的 ioctl 返回 `EBADF`，最终报 `HSA_STATUS_ERROR_OUT_OF_RESOURCES`。11 月 19 日旧镜像和一份 DTK 26.10 对照镜像在 `.09` 上均无法枚举 HCU。因此本轮用 `.09` 构建当前 Dockerfile，在 `.10` 做回放。

两份旧镜像从 `nv-pro5000` 通过 SSH 转发地址直传 `.09`，随后通过 `.09` 与 `.10` 的 SHCA 网络复制。两端均核对了归档 SHA-256。

| 归档 | 归档 SHA-256 | 镜像 ID |
| --- | --- | --- |
| `areal-das-v2.1.0-ubuntu22.04-dtk26.04-py3.12-torch2.10-20261119.tar.gz` | `e715e61051ddc4e6b8e01e1594f55a18c8b9e360030f7bf37827055e9b856ab2` | `sha256:bc1811b38f7a7434ed407777355153f2e1c99f9d29542562722044d17a80d529` |
| `areal-das-20261109.tar.gz` | `c65f575a8cc795b03ecb704e2065ee74ea754a5aae5dca3cd869b2265e06c402` | `sha256:38b0caafe96517531dcc7430a8a88364dcd59b7b81c0275ddc75b0528de9e43e` |

11 月 9 日镜像与 11 月 19 日归档共享前 11 个文件系统层，并增加了两个层。静态包清单的版本差异仅有 `sglang` 和 `sglang-kernel`。两份旧镜像的 DTK 均为 26.04，Torch 为 `2.10.0+das.opt1.dtk2604.2609081206.g28498c`，Triton 为 `3.6.0+das.opt1.dtk2604.torch2100.2609081433.g65af71`，Transformer Engine 为 `2.13.0+das185.dtk2604.torch2100.2608131458.g06a38a`，FLA 为 0.5.1。

## 当前 Dockerfile 构建

使用根目录 `Dockerfile`，构建输入中的 Dockerfile SHA-256 为 `cdbad72dd113812f321b8d293cee4110d81d9ea7538327f7461a45d5193a4833`。使用 `MAX_JOBS=12` 和默认的 `HCU_TARGET=dual`。首次在拉取 SGLang 时遇到 GitHub 路由错误，第二次使用 `--add-host github.com:57.155.223.240` 验证通过的直连地址，并复用了已完成的层。SGLang 和 mbridge 仍使用 Dockerfile 中的固定提交。

构建成功生成 `areal-das:rollout-ab-current-20261130`，镜像 ID 为 `sha256:bb86f999316ebd89ac02feaa229fb9e3a2544676fe4212de2536a2773284bd3d`。AICC 安装器选中了 `2.0.0+dtk2610.2611281601.g3b284e`。这次构建使用 DTK 26.10、Torch 2.13、Triton 3.7、Transformer Engine 2.17.1 和 FLA 0.5.1。

构建后的 `pip check` 返回 1。vLLM 声明需要 `transformers>=5.16.1`、`tokenizers>=0.23.2`、`xgrammar==0.2.8`，镜像里分别是 `5.12.1`、`0.22.2`、`0.2.1`。SGLang 包元数据还声明了 `cuda-python` 等 CUDA 依赖。完整构建日志与包检查结果存于 `m09r2n09:/tmp/areal-image-rollout-20261130/` 下的 `build.log` 和 `results/current-pip-check.log`。

## 回放记录

| 镜像 | 首步 actor loss A / B | 两轮成功更新 | loss 相同步数 | loss 平均绝对差 | loss 最大绝对差 | 首步 proximal logp 最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 月 19 日归档 | `-1.41307e-4` / `1.44455e-4` | 50 / 50 | 4/50 | `1.86574e-4` | `5.59987e-4` | `0.238878` |
| 11 月 9 日归档 | `-2.74342e-4` / `-1.48162e-4` | 50 / 50 | 4/50 | `2.03970e-4` | `6.36267e-4` | `0.242315` |
| 当前 Dockerfile | `4.12585e-6` / `-1.23183e-5` | 50 / 50 | 4/50 | `1.73928e-4` | `4.70755e-4` | `0.242057` |

两份旧镜像之间的四个跨镜像比较中，loss 平均绝对差为 `1.91946e-4` 至 `2.23221e-4`，首步 proximal logp 最大绝对差为 `0.233011` 至 `0.242035`。

当前镜像与旧镜像的八个跨镜像比较中，loss 平均绝对差为 `1.55649e-4` 至 `2.19456e-4`，首步 proximal logp 最大绝对差为 `0.228963` 至 `0.247904`。两者都与旧镜像之间的差异处在同一量级。三份镜像都在第一次 optimizer 更新前出现了 proximal logp 差异。两份旧镜像已经复现 loss 偏差，当前镜像的 loss 波动幅度未见放大。

六轮均正常退出，每轮处理了 446,094 个有效 token。15 个成对比较都核对了逐步 batch 哈希、有效 token 数和 DP 分组。原始训练日志、逐 token proximal logp 和成对比较结果存于 `m09r2n10:/tmp/areal-image-rollout-20261130/results/`。[本地逐步 loss 和统计数据](../logs/qwen35-fixed-rollout-archive-comparison-20261130/loss-record.json)
