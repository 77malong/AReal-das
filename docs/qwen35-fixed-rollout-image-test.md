# Qwen3.5-2B 新镜像固定 rollout 复跑

2026-11-29 在 `10.211.11.2` 同一组 4 张 BW1000 上，使用 `areal-das:shca-b075-dtk2610-torch213-20261128-102335`，镜像 ID 为 `sha256:f0c005725128957c241ea753a5d20b791e90da72b9fa826653528fe7eea3ac1d`，依次完成 `new-a` 和 `new-b`。沿用 [飞书原实验](https://kcnm6g5dkw5p.feishu.cn/docx/OWREdkLqPo4RhfxrYhMcUF34nrd) 的回放代码、50 批固定数据和 `megatron:d2p1t2` 配置。官方 Qwen3.5-2B 的权重和模型文件与原始 manifest 的 SHA-256 全部一致。[模型 revision](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)

两轮均从初始权重开始，各成功更新 50 步、处理 446,094 个有效 token，退出码均为 `0`。比较脚本逐步校验了输入批次哈希、有效 token 和 DP 分组。

| 指标 | 新镜像两轮结果 |
| --- | ---: |
| Loss 完全相同 | 4/50 步（13、24、28、34） |
| Loss 平均绝对差 | `2.28871e-4` |
| Loss 最大绝对差 | `1.01468e-3`（第 4 步） |
| 梯度范数最大绝对差 | `0.087565` |
| 首步 proximal logp 最大绝对差 | `0.234079` |
| 全程 proximal logp 最大绝对差 | `0.492898`（第 47 步） |

首步 actor loss 分别为 `-1.79681e-4` 和 `8.90770e-5`。逐 token proximal logp 在首步更新前计算，说明差异在第一次 optimizer 更新前已出现。飞书记录里的旧镜像四轮两两比较也只有 4/50 步 Loss 相同，平均绝对差范围为 `1.80681e-4` 到 `2.35480e-4`。本次平均绝对差在该区间内。历史旧镜像运行在 `bw67`，只能用于量级对照。新镜像仍可复现差异，具体触发算子有待定位。

第一次启动时缺少原实验用于检查 optimizer 状态 dtype 的辅助模块，已从原始包补齐。以上两轮均为从初始权重完成的完整回放。共享归档目录 `/mnt/q256-mimo-checkpoints/.areal-loss-replay-20261129/` 下的 `new-comparison.json` 含逐步对比，`new-summary.json` 含摘要。`new-a/`、`new-b/` 含原始逐步日志和 proximal logp 张量。
