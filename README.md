<p align="center">
  <img src="assets/clipflow.svg" width="100%" alt="ClipFlow · Short-video recommendation">
</p>

<h1 align="center">ClipFlow · 短视频推荐系统</h1>

<p align="center">
  <b>KuaiRand-27K</b> &nbsp; · &nbsp; PyTorch &nbsp; · &nbsp; C++ / OpenMP &nbsp; · &nbsp; DCNv2 &nbsp; · &nbsp; HyFormer
</p>

<p align="center">
  <a href="#architecture">系统架构</a>　·　<a href="#highlights">技术亮点</a>　·　<a href="#results">核心结果</a>　·　<a href="#quickstart">Quick Start</a>　·　<a href="#code">代码导航</a>
</p>

ClipFlow 使用快手 KuaiRand-27K 的 **3.22 亿条普通推荐日志**，预测用户未来六小时愿意停下来看的视频。系统从多路候选中逐步选出十条视频，兼顾观看兴趣、内容时效和列表多样性。

**一张零点生成的榜单能用一整天吗？** 在四天开发回放中，28.9% 的有效观看正例对应的视频，在当天零点前还没有出现在普通曝光日志里。为让这些内容及时参与推荐，ClipFlow 每六小时补充候选，维持相同的百位精排预算。

<a id="architecture"></a>

## 系统架构

![数据与训练、候选生成、精排重排及离线评估](assets/architecture.svg)

<a id="highlights"></a>

## 技术亮点

- **多路召回**　用热度和兴趣标签圈定热门候选，通过门控为不同用户选择双塔匹配分的权重。结合偏好作者、共看协同过滤和行为转移，合并去重后每人约有 300 条候选。
- **日内更新**　在 06、12、18 点分别补充最多 20 条日志中新出现的视频，为反馈留出一小时延迟。冻结原候选特征与粗排分，只需将新项与旧前百重新比较。
- **粗精排融合**　DCNv2 学习候选来源、热度与个人偏好的组合。轻量 HyFormer 按候选查询最近 200 次有效观看。两种分数在同一百位内标准化后等权融合，较单用 DCNv2 多命中 590 次，较单用 HyFormer 多命中 2,235 次。
- **多样性与效率**　标签 MMR 对同类候选轻微降分，历史兴趣覆盖从 41.87% 提升至 42.62%。推理时复用同一模型、用户、历史及截止时刻的历史表示。缓存命中时，单列表 GPU 精排 P50 从 4.013 ms 降至 1.424 ms。[计时数据](results/p15/bench.json)仅覆盖模型计算。

<a id="results"></a>

## 核心结果

2022 年 5 月 6–8 日离线滚动回放，覆盖 **26,469 名用户、205,692 个有效用户时段、8,378,629 个去重正例**。

| 方案 | Recall@100 | Recall@10 | NDCG@10 | ILD@10 |
| :--- | ---: | ---: | ---: | ---: |
| 零点候选 + 双模型融合 | 2.38985% | 0.72023% | 0.022507 | 0.60416 |
| 日内更新 + 仅 DCNv2 打分 | 2.83964% | 0.74731% | 0.023251 | 0.59509 |
| 日内更新 + 仅 HyFormer 打分 | 2.83964% | 0.71678% | 0.021929 | **0.62435** |
| 日内更新 + 双模型融合 | 2.83964% | **0.75887%** | 0.023506 | 0.60032 |
| **ClipFlow · 加入 MMR** | **2.83964%** | 0.75849% | **0.023522** | 0.61085 |

与零点对照相比，最终方案的 Recall@100、Recall@10、NDCG@10 分别相对提升 **18.82%、5.31%、4.51%**，前十净增 2,509 次命中。主要命中收益来自日内更新。MMR 提高了标签多样性，Recall@10 略有下降。

<details>
<summary>评估口径与适用范围</summary>

- 只使用普通推荐流。有效观看采用数据集的 `long_view == 1`，同一用户与视频每天只计首次有效观看，按上海时间分配到六小时时段。
- 只统计有正例的用户时段，未召回的正例计入分母，零命中列表保留。先按用户时段等权平均，再平均两个训练种子。
- 所有日内方案均由 DCNv2 筛选 100 条。单模型对照仅改变决定前十的分数。ILD@10 表示前十中已知标签的视频对中标签不同的比例。
- 日志首次曝光时间无法代表平台上传时间。离线命中与真实线上观看时长、端到端服务延迟需要分别验证。

[分时结果与区间](results/p15/final.json) · [开发回放](results/p15/development.json)

</details>

<a id="quickstart"></a>

## Quick Start

### 1 · 复核 27K 结果

从仓库根目录执行。只使用 Python 标准库读取已保存的聚合结果，无需 GPU 或下载数据。

```bash
python scripts/run.py report
```

### 2 · 用真实 1K 数据训练

建议使用 Python 3.11 和独立虚拟环境。先查看 [KuaiRand 数据说明](https://kuairand.com/) 和 [官方数据归档](https://zenodo.org/records/10439422)。首次准备将下载约 1.14 GB 的 1K 原包并校验，工作目录需另留解压与计算空间。

```bash
python -m pip install -r requirements.txt
python scripts/run.py prepare
python scripts/run.py mini
```

默认使用 CPU，训练 Mean、DIN 和 Unified 三个小规模基线，输出至 `runs/pilot.json`。已有同名实验输出会被更新。可在 [mini.json](configs/mini.json) 调整设备、种子、批量与训练轮数。

### 3 · 运行回归测试

```bash
python scripts/run.py test
```

> 1K 入口用于验证真实数据的训练与回放。完整 27K 实验还依赖 Linux、CUDA、OpenMP、按日缓存和锁定检查点。本仓库包含算法实现和聚合结果，未附原始数据、模型权重或用户级样本。

<a id="code"></a>

## 代码导航

| 阶段 | 实现 |
| :--- | :--- |
| 数据 | [时间分区](clipflow/data/partition.py) · [候选与特征](clipflow/data/slates.py) |
| 召回 | [双塔](clipflow/retrieval/two_tower.py) · [共看与转移](clipflow/retrieval/sparse.cpp) · [自适应融合](clipflow/retrieval/gate.py) |
| 粗排 | [候选并集](clipflow/ranking/coarse/candidates.py) · [DCNv2 与 LambdaRank](clipflow/ranking/coarse/dcnv2.py) |
| 日内更新 | [时效池](clipflow/retrieval/intraday.py) · [新增候选打分](clipflow/retrieval/refresh.py) |
| 精排 | [HyFormer](clipflow/ranking/fine/hyformer.py) · [轻量训练](clipflow/ranking/fine/lightweight.py) · [缓存推理](clipflow/inference/cache.py) |
| 重排与评估 | [标签 MMR](clipflow/reranking/mmr.py) · [全链路回放](clipflow/evaluation/replay.py) |
| 实验与测试 | [KuaiRand-1K](experiments/kr1k) · [KuaiRand-27K](experiments/kr27k) · [回归测试](tests) |
