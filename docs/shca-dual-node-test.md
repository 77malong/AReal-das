# DTK 26.10 SHCA 双机验证记录

实验在 2026-11-29 使用 `10.211.11.1` 和 `10.211.11.2` 进行，两台均为 BW1000 (`gfx936`)，使用仓库 `Dockerfile` 和 `docker/Dockerfile.shca` 构建的镜像 `areal-das:shca-b075-dtk2610-torch213-20261128-102335`。容器使用 host 网络和 IPC，挂载 `/dev/kfd`、`/dev/mkfd`、`/dev/dri`、`/dev/infiniband` 和宿主机 `/opt/hyhal`。两台机器上的模型都以只读方式挂载到 `/model`，Ray 和 AReaL 使用相同的容器内仓库路径，结果和名称发现目录使用同一份 NFS 挂载。

| 节点 | Docker 镜像 ID（前 12 位） |
| --- | --- |
| `10.211.11.1` | `ed768ae8b7dd` |
| `10.211.11.2` | `f0c005725128` |

两个镜像分别构建。两台的 Torch 为 `2.13.0+dtk2610.2610261432.gefb4e1`，Ray 为 `2.55.1`，SGLang 为 `0.5.18+g453edca`，AWEX 为 `0.8.1`。抽检的 `libtorch_hip`、DTK `libgalaxyhip`、RCCL 和宿主机 HSA runtime 的 SHA-256 一致。分别编译的 SHCA RCCL 网络插件 SHA-256 有差异。

实测镜像由当前两个 Dockerfile 的构建输入生成。MLX 基础层实际走 `Dockerfile.cached`，通过同机镜像和 Git 缓存读取固定基底 digest 及 SGLang 提交，并补装 `hip-dsa`、`causal-conv1d` 的锁定 wheel。SHCA 层直接使用 `docker/Dockerfile.shca`。归档的 `artifacts/build-input/` 保留了实际构建文件和 wheel 清单。

## 双机 DDP 已通过

两台各用一张 HCU，`torchrun` 启动 Qwen3-4B BF16 DDP。两端均完成 4 步并退出 `0`，RCCL 日志确认选中 `shca_0:1`，GPU Direct RDMA 处于关闭状态。后三步每个 rank 的逻辑梯度量约 8.045 GB，按第一个通信 bucket 提交到最后一个 bucket 的 Future 回调执行计算，速率为 23.41–28.80 GB/s。同期 SHCA 网卡计数器窗口内发送和接收分别约为 57–81 Gb/s。逻辑梯度速率与网卡计数器的采样窗口和字节口径不同。

两台的原始 DDP 日志、RCCL 日志和端口计数器均位于 `/tmp/areal-dual-comm-20261129/`，对应 `ddp.log`、`nccl-ddp.*.log` 和 `ib-counters.csv`。该目录还包含 `ddp.sh`、`ddp-measure.py` 和 `summarize.py`。

## AReaL 双机

最初的 Qwen3-4B 短训使用 Megatron TP4 actor 和 SGLang TP4 rollout，各放在一台机器。这个布局的跨机通信发生在 actor 和 rollout 之间。补测将 actor 改为 Megatron DP3×TP2、rollout 改为 SGLang TP2，6 张训练卡跨两台，另外 2 张运行推理。成功标准为完成训练步、AWEX 权重同步并正常退出。

| 实验 | 结果 |
| --- | --- |
| 原始 DTK 26.10 SHCA 双机短训 | Megatron 在 `warmup_process_groups` 的 `torch.zeros` 处报告 `hipErrorInvalidDeviceFunction`。未运行到 AWEX。 |
| 原始 DTK 26.04/Torch 2.10 对照 | 同一阶段复现错误。 |
| `cleanhip` | 移除 YAML 中的 `HIP_*` 和 `GPU_MAX_HW_QUEUES` 调优变量，设置 `AMD_SERIALIZE_KERNEL=3` 并指定 `shca_0:1`。Megatron 的 `torch.zeros` 和 SGLang 分布式初始化的 `torch.ones` 仍报同样的 HIP 错误，随后停止本次测试容器。 |
| `socket` | 设置 `NCCL_IB_DISABLE=1`，Megatron 仍在 `torch.zeros` 处报相同错误。 |
| `warmup-v2` | 将预热诊断加入临时源码副本。四个 rank 的设备同步均成功，FP32 填充值在 `HIPLoops.cuh` 的 `launch_vectorized_kernel` 失败。CPU 填零后拷到 HCU 成功，随后第一次 `all_reduce` 返回 `ncclUnhandledCudaError`。 |
| `eager` | 强制立即加载 HIP 模块时提前报 `Cannot retrieve Static function, error: 218`。该次诊断覆盖了 `socket` 的输入 YAML，TCP 的实际渲染配置保存在 `artifacts/m11r1n02/socket-rendered.yaml`。 |

在两台机器各自单独使用 GPU 0–3，`torch.zeros` 和 `torch.ones` 在 FP32、BF16、INT32、INT64 上通过。另一个通过同一 Ray 集群启动的探针载入了原始 Qwen YAML 的环境变量，在两台上分别对 GPU 0 执行基础张量检查，也以 `0` 退出。

### 已确认的触发条件

此前双机实验把 `runtime.temp_dir` 指向了未创建的容器内目录。AReaL 启动器把该值传给 driver、训练和推理进程的 `TMPDIR`、`TMP` 与 `TEMP`。在两台机器上分别用同一镜像、同一张 HCU 和同一段 PyTorch 代码，仅替换这三个环境变量指向的目录。指向不存在的目录时 `torch.zeros` 报 `invalid device function` 并退出 `1`。指向预先创建且可写的本地目录时，四种 dtype 的 `torch.zeros` 和 `torch.ones` 均通过，退出 `0`。

在 `.2` 上对失败探针执行 `strace`，确认 DTK 的 COMGR 尝试在配置路径下创建 `comgr-*` 目录，`mkdir` 返回 `ENOENT`，随后 PyTorch 报 `invalid device function`。

运行前在**每台宿主机**创建目录，然后挂载到两边容器一致的位置。该路径要允许容器内的运行用户写入。也可以保持 `runtime.temp_dir` 未设置并使用容器默认的 `/tmp`。

```bash
# 两台宿主机上分别执行。使用现有 Docker 命令将该工作目录挂载到 /qa。
mkdir -p /tmp/areal-dual-fix-20261129/mkdir-rdma-tmp

# 两台容器内分别执行。
test -d /qa/mkdir-rdma-tmp && test -w /qa/mkdir-rdma-tmp
```

```yaml
runtime:
  temp_dir: /qa/mkdir-rdma-tmp
  env:
    NCCL_SOCKET_IFNAME: '=eth0'
    NCCL_IB_HCA: '=shca_0:1'
```

`runtime.temp_dir` 使用节点本地挂载。实验输出、名称发现目录和提交的 YAML 继续使用两台节点共同访问的 NFS。各节点通过 Ray 集群地址通信，模型路径和源码路径须在容器内一致。

### 临时目录修正后的复跑

| 实验 | 结果 |
| --- | --- |
| `mkdir-rdma`，4 张 TP4 训练卡与 4 张 TP4 推理卡 | 进程组预热与 8 rank AWEX 通信自检通过。并行的 DP3 任务选中了同一个 AWEX 网关地址，注册重名的 `actor-rollout` 时返回 HTTP 500，本轮退出 `1`。 |
| `mkdir-dp3`，6 张 DP3×TP2 训练卡与 2 张 TP2 推理卡 | 两步训练、两次 AWEX，退出 `0`。本轮复用了另一轮先绑定的 AWEX HTTP 网关，另做独立验证。 |
| `dp3-isolated`，同一 6+2 布局独立复跑 | 使用自己的 AWEX 网关 `10.211.11.2:17672`。两步训练、两次 AWEX 均完成，退出 `0`。 |

复跑保持原镜像与项目源码。并行试验即使各用自己的 Ray GCS 端口、GPU 和共享目录，也可能在使用 host 网络的同一台 driver 上争用 AWEX 网关端口。此处按实验先后顺序启动完整短训，并检查各自网关的绑定日志。

`dp3-isolated` 使用 8 条合成算术题。Megatron 全局组的 rank 0–3 在 `.1`，rank 4–5 在 `.2`，同一个 RCCL 通信组 ID 为 `0x297a1d280ac6cb05`。DP 子组的跨机通道使用 `NCCL RDMA Plugin v8` 和 `shca_0:1`，GPU Direct RDMA 处于关闭状态。SGLang TP2 在 `.2`，AWEX 的训练和推理通信组跨两台。

| 步数 | 训练阶段耗时 | 梯度范数 | AWEX 网关耗时 | `.2` `shca_0` 训练阶段发送 / 接收 | `.2` `shca_0` 权重同步阶段接收 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.008 s | 7.8018 | 2.661 s | 24.29 / 24.28 Gb/s | 84.93 Gb/s |
| 2 | 3.187 s | 5.1799 | 2.405 s | 38.81 / 38.81 Gb/s | 66.41 Gb/s |

网卡数值按 `.2` 的 250 ms 端口采样计算，覆盖整个 `train_step` 或 `update_weights` 阶段，包含窗口内该端口的所有流量。AWEX 网关耗时直接来自 `Weight update vN completed`，对应单次权重更新。两种时间使用各自的边界。

最终配置保存在共享目录的 `dp3-isolated/runtime/dual.yaml`，启动脚本和生成配置的代码在 `artifacts/m11r1n02/` 下。保留 `runtime.ray.address=10.211.11.2:28383`、每机 4 张卡与 `megatron:d3p1t2` / `sglang:d1p1t2`。再次运行时使用新的输出、名称发现和本地临时目录。独立复跑收尾时输出了一次超时诊断栈，driver 随后退出 `0`，本次专用 Ray 容器已停止。

### `runtime.temp_dir: null` 对照复跑

`dp3-null` 复用同一镜像、6+2 卡布局和 SHCA 网络配置，使用独立的运行目录。实际提交的 `dp3-null/runtime/dual.yaml` 中 `runtime.temp_dir` 为 `null`。两台容器和检查到的训练、推理进程都没有设置 `TMPDIR`、`TMP` 或 `TEMP`，两台容器的默认 `/tmp` 均可写。

6 个 Megatron rank 在 `shca_0:1` 上完成预热，原来的 `invalid device function` 没有复现。该轮完成两步 GRPO 和两次 AWEX，权重同步耗时分别为 2.652 秒和 2.399 秒。两步梯度范数分别为 6.6448 和 6.3688，driver 退出 `0`。两台的环境检查和 RCCL 日志归档在共享目录的 `artifacts/` 下，训练结果摘要为 `artifacts/m11r1n02/dp3-null-summary.txt`。

本轮日志位于两台的 `/tmp/areal-dual-fix-20261129/`。AReaL driver 在 `.2`，实际提交的 YAML、角色日志及训练输出保存在共享目录 `/mnt/q256-mimo-checkpoints/.areal-dual-fix-20261129/` 的各实验子目录内。共享目录下的 `artifacts/m11r1n01/` 和 `artifacts/m11r1n02/` 分别保存各节点的探针日志、启动脚本和通信记录。
