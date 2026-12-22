<p align="center">
  <img src="assets/clipflow.svg" width="100%" alt="ClipFlow | Short-video recommendation">
</p>

<h1 align="center">ClipFlow | 短视频推荐系统研究</h1>

<p align="center">
  <a href="#intro">项目简介</a>　|　<a href="#architecture">系统架构</a>　|　<a href="#highlights">技术亮点</a>　|　<a href="#results">核心结果</a>　|　<a href="#quickstart">Quick Start</a>　|　<a href="#code">代码导航</a>
</p>

<a id="intro"></a>

## 项目简介

ClipFlow 基于快手 KuaiRand-27K 的 **3.22 亿条普通推荐日志**，研究如何在有限的精排预算下兼顾用户兴趣和内容时效。系统每次对 100 条候选视频进行精排，从中选出用户在未来六小时内最可能感兴趣的 10 条。

如果每天只在零点生成一次候选，白天新出现的视频就没有机会上榜。在四天的开发集回放中，按用户、视频和日期去重后，**28.9% 的有效观看**来自当天零点前从未出现在普通曝光日志中的视频。为此，ClipFlow 每六小时补充一次候选，让新内容与原有视频竞争同样的 100 个精排名额。

<a id="architecture"></a>

## 系统架构

![数据与训练、候选生成、精排重排及离线评估](assets/architecture.svg)

<a id="highlights"></a>

## 技术亮点

- **多路召回**　用热度和兴趣标签圈定热门候选，通过门控为不同用户选择双塔匹配分的权重。结合偏好作者、共看协同过滤和行为转移，合并去重后每人约有 300 条候选。
- **日内更新**　每天 6 点、12 点和 18 点各补充最多 20 条视频，只使用刷新时刻一小时前已产生的日志。原候选分数保持不变，因此只需将新增视频与原前 100 条重新比较。
- **粗精排融合**　DCNv2 学习候选来源、热度与个人偏好的组合。轻量 HyFormer 按候选查询最近 200 次有效观看。在同一批 100 条候选中，将两种分数分别标准化后等权融合。三天回放中，前十比单用 DCNv2 多命中 590 次，比单用 HyFormer 多命中 2,235 次。
- **多样性重排**　MMR 逐条选出前十。如果某个标签已经出现，就将同标签的剩余候选降 0.05 分。重排后，历史兴趣覆盖率从 41.87% 提升至 42.62%。
- **推理加速**　精简单路历史的计算，缓存同一用户在同一截止时刻的历史表示。模型版本和观看历史保持不变且缓存命中时，单列表 GPU 精排耗时中位数从 4.013 ms 降至 1.424 ms。[计时数据](results/p15/bench.json)仅覆盖模型计算。

<a id="results"></a>

## 核心结果

2022 年 5 月 6–8 日离线滚动回放，覆盖 **26,469 名用户、205,692 个有效用户时段、8,378,629 个去重正例**。

| 方案 | Recall@100 | Recall@10 | NDCG@10 | ILD@10 |
| :--- | ---: | ---: | ---: | ---: |
| 零点候选 + 双模型融合 | 2.38985% | 0.72023% | 0.022507 | 0.60416 |
| 日内更新 + 仅 DCNv2 打分 | 2.83964% | 0.74731% | 0.023251 | 0.59509 |
| 日内更新 + 仅 HyFormer 打分 | 2.83964% | 0.71678% | 0.021929 | **0.62435** |
| 日内更新 + 双模型融合 | 2.83964% | **0.75887%** | 0.023506 | 0.60032 |
| **ClipFlow &#124; 加入 MMR** | **2.83964%** | 0.75849% | **0.023522** | 0.61085 |

与零点对照相比，最终方案的 Recall@100、Recall@10、NDCG@10 分别相对提升 **18.82%、5.31%、4.51%**，前十净增 2,509 次命中。主要命中收益来自日内更新。MMR 提高了标签多样性，Recall@10 略有下降。

<details>
<summary>评估口径与适用范围</summary>

- 只使用普通推荐流。有效观看采用数据集的 `long_view == 1`，同一用户与视频每天只计首次有效观看，按上海时间分配到六小时时段。
- 只统计有正例的用户时段，未召回的正例计入分母，零命中列表保留。先按用户时段等权平均，再平均两个训练种子。
- 所有日内方案均由 DCNv2 筛选 100 条。单模型对照仅改变决定前十的分数。ILD@10 衡量前十的标签多样性，计算两条视频的标签均已知时，标签不同的视频对所占的比例。
- 视频首次出现在日志中的时间可能晚于平台上传时间。线上观看时长和端到端服务延迟仍需单独验证。

[分时结果与区间](results/p15/final.json) | [开发回放](results/p15/development.json)

</details>

<a id="quickstart"></a>

## Quick Start

### 1 | 复核 27K 结果

从仓库根目录执行。只使用 Python 标准库读取已保存的聚合结果，无需 GPU 或下载数据。

```bash
python scripts/run.py report
```

### 2 | 用真实 1K 数据训练

建议使用 Python 3.11 和独立虚拟环境。先查看 [KuaiRand 数据说明](https://kuairand.com/) 和 [官方数据归档](https://zenodo.org/records/10439422)。首次准备将下载约 1.14 GB 的 1K 原包并校验，工作目录需另留解压与计算空间。

```bash
python -m pip install -r requirements.txt
python scripts/run.py prepare
python scripts/run.py mini
```

默认使用 CPU，训练 Mean、DIN 和 Unified 三个小规模基线，输出至 `runs/pilot.json`。已有同名实验输出会被更新。可在 [mini.json](configs/mini.json) 调整设备、种子、批量与训练轮数。

### 3 | 运行回归测试

```bash
python scripts/run.py test
```

> 1K 入口用于验证真实数据的训练与回放。完整 27K 实验还依赖 Linux、CUDA、OpenMP、按日缓存和锁定检查点。本仓库包含算法实现和聚合结果，未附原始数据、模型权重或用户级样本。

<a id="code"></a>

## 代码导航

| 阶段 | 实现 |
| :--- | :--- |
| 数据 | [时间分区](clipflow/data/partition.py) &#124; [候选与特征](clipflow/data/slates.py) |
| 召回 | [双塔](clipflow/retrieval/two_tower.py) &#124; [共看与转移](clipflow/retrieval/sparse.cpp) &#124; [自适应融合](clipflow/retrieval/gate.py) |
| 粗排 | [候选并集](clipflow/ranking/coarse/candidates.py) &#124; [DCNv2 与 LambdaRank](clipflow/ranking/coarse/dcnv2.py) |
| 日内更新 | [时效池](clipflow/retrieval/intraday.py) &#124; [新增候选打分](clipflow/retrieval/refresh.py) |
| 精排 | [HyFormer](clipflow/ranking/fine/hyformer.py) &#124; [轻量训练](clipflow/ranking/fine/lightweight.py) &#124; [缓存推理](clipflow/inference/cache.py) |
| 重排与评估 | [标签 MMR](clipflow/reranking/mmr.py) &#124; [全链路回放](clipflow/evaluation/replay.py) |
| 实验与测试 | [KuaiRand-1K](experiments/kr1k) &#124; [KuaiRand-27K](experiments/kr27k) &#124; [回归测试](tests) |
