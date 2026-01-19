# 项目总览与运行指南

本项目用于系统性探索“基于节点度数幂次 η 的结构加权边操作”对图学习任务（节点分类）的影响，提供端到端 GPU 向量化攻击器、轻量 GCN 评估、指标统计与可视化绘图，并支持图缓存与快速复现实验。

## 核心思路
- 结构权重: 对任意节点对 $(i,j)$，定义权重 $w_{ij} = d_i^{\eta} + d_j^{\eta}$（行列按度数的幂次），用来排序选择要操作的边。
- 策略集合: `weight`（全图翻转）、`delete`（仅删边）、`add`（仅加边）、`flip`（与 weight 等价）、以及 `random_delete`/`random_add`/`random_flip` 的随机基线。
- 评估模型: 纯 PyTorch 实现的两层稠密 GCN（`GCN_PyTorch`），在 GPU/CPU 上训练与验证节点分类准确率。
- 实验流水线: 基线评估 → 多扰动率 `ptb_rate` × 策略 × η 全量网格 → 训练评估 → 指标汇总与绘图 → 结果落盘（CSV/PNG/缓存图）。

## 代码结构
- `explore_eta.py`: 主实验脚本（GPU 端到端）。
  - `WeightedMettackGPU`: 向量化攻击器（稠密 `Tensor`，上三角候选，保持无向）。
  - `GCN_PyTorch`: 两层 GCN（线性层 + ReLU + Dropout），使用预归一化邻接。
  - `evaluate_nc_gpu(...)`: 训练 GCN 并返回测试集准确率（含简易早停逻辑）。
  - `calculate_denoising_metrics(...)`: 去噪机制分析（全图异质率、被删边异质率、去噪因子）。
  - `analyze_degree_stratified_acc(...)`: 以原图度数划分 Top20%/Bottom20%，在改图上评估分层准确率。
  - `plot_results(...)` / `plot_deep_analysis_results(...)`: 绘制性能曲线与机制分析图。
  - `save_checkpoint(...)` / `load_checkpoint(...)`: 生成图缓存（含稀疏存储、扰动日志、指标与元信息）。
- `test_quick_run.py`: 轻量快速验证脚本（CPU 默认，迭代次数更少）。
- `explore_eta.py.bak`: 早期 CPU/DeepRobust 版本的备份，包含 LP 相关代码，仅作参考。
- `data/`: 数据目录，已包含 `cora.npz`、`citeseer.npz`、以及 `pubmed` 的原始分片文件。
- 输出文件（运行后生成）:
  - `eta_exploration_{dataset}_full_gpu.csv` / `.xlsx`: 全量实验结果。
  - `nc_*.png`、`nc_drop_*.png`、`deep_analysis_*.png`: 绘图产物。
  - `saved_graphs/{dataset}/{strategy}/eta_{eta}/adj_ptb_{ptb_rate}_seed_{seed}.pt`: 缓存的改图与指标。

## 依赖安装
建议使用虚拟环境（conda 或 venv）。如果需要 GPU 训练，请先安装与你 CUDA 对应的 PyTorch 版本。

```bash
# 创建并激活虚拟环境（示例：venv）
python -m venv .venv
source .venv/bin/activate

# 安装 PyTorch（请根据你的 CUDA 版本替换指令）
# 官方指令参见: https://pytorch.org/
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 安装项目依赖
pip install -r requirements.txt
```

说明:
- `deeprobust` 用于加载标准图数据集（返回 SciPy/Numpy 对象）。
- `openpyxl` 可选，仅用于导出 Excel。

## 快速验证（小步运行）
使用较少迭代与少量组合，快速确认依赖与流程正常：

```bash
python test_quick_run.py
```

默认在 CPU 上运行 `cora` 数据集；会生成 `quick_test_cora.csv` 和一张机制分析图（若依赖满足）。

## 全量探索运行
在 GPU 上对指定数据集做全网格探索、缓存与绘图：

```bash
# 示例：在 Cora 上使用 GPU 全量探索
python explore_eta.py --dataset cora --device cuda --save_graphs --evaluator gcn

# 其他常用参数
#   --dataset {cora|citeseer|pubmed}
#   --device {cuda|cpu}
#   --seed <int>                 实验随机种子（默认 15）
#   --sample                     对候选边使用概率采样（默认关闭，Top-K）
#   --attack_force               即使已有缓存也强制重新生成改图
#   --no_save_graphs             关闭缓存保存（默认开启）
#   --evaluator {gcn|gat|appnp}  选择评估模型（默认 gcn）
#   --repeat <int>               重复运行次数（不同种子），并输出平均结果
```

运行完成后，关键输出包括：
- `eta_exploration_{dataset}_full_gpu.csv`：核心指标表，绘图使用的数据源。
- `nc_*.png`、`nc_drop_*.png`：不同策略的准确率与下降曲线；横轴是扰动率。
- `deep_analysis_denoising_{dataset}.png`、`deep_analysis_stratified_{dataset}.png`：机制与影响分析图。
- `saved_graphs/.../*.pt`：包含稀疏改图、扰动日志、训练用索引与指标等，便于复现。

## 指标说明（表/图字段）
- `nc`: 改图后的节点分类准确率（测试集）。
- `nc_drop`: 相对干净图的准确率下降量（越大代表攻击越有效）。
- `edge_change`: 改图后的边数相对原图变化量（+/-），便于 sanity check。
- `baseline_hetero`: 干净图的全局异质率（不同标签的边占比）。
- `deleted_hetero`: 被删除边的异质率。
- `denoising_factor`: `deleted_hetero / baseline_hetero`（>1 表示更倾向删除异质边，具备“去噪”效果）。
- `acc_top` / `acc_bot`: 以原图度数划分的 Top20% 与 Bottom20% 节点在改图上的准确率，用于观察 “hub/尾部” 的差异影响。

## 关键实现要点
- 稠密张量实现：为保证 GPU 端向量化效率，邻接矩阵在内存中以 `N x N` 稠密 `FloatTensor` 表示，请留意大图的显存/内存占用。
- 上三角候选与对称写回：所有边操作均在上三角选择，并同步写回下三角，保持图无向性与无自环。
- 缓存校验：`load_checkpoint(...)` 会检查 `seed/eta/strategy/ptb_rate/dataset` 是否匹配；不匹配则强制重算，避免“错用缓存”。

## 常见改动入口
- 新增/修改边选择策略：在 `WeightedMettackGPU` 中添加对应方法，并在 `attack(...)` 的分支里注册；遵循“生成候选掩码 → 选择 Top-K/采样 → 对称写回”范式。
- 变更权重函数：修改 `compute_edge_weights(...)`，例如加入二阶信息或标签先验。
- 替换评估模型：可选 `GCN_PyTorch` / `GAT_PyTorch` / `APPNP_PyTorch`，分别对应 `--evaluator gcn|gat|appnp`。
- 调整实验网格：修改 `run_exploration()` 内的 `ptb_rate_list`、`eta_list`、`strategy_list`。

## 性能与资源提示
- `pubmed` 比 `cora/citeseer` 大，稠密 `N x N` 张量会占用更多显存/内存。如遇 OOM，可改用 `--device cpu` 或缩小网格（减少 `ptb_rate_list`），或将实现切换为稀疏版（需重写矩阵运算与候选索引）。
- `--sample` 采用概率采样在候选集上做 `multinomial`，更具随机性但可能略慢；默认 Top-K 更可复现。

## 复现技巧
- 设定固定 `--seed` 并开启默认 Top-K；若使用 `--sample`，请注意随机性带来的波动。
- 通过查看 `saved_graphs/.../*.pt` 中的 `perturbation_log` 可定位具体被翻转/删除/新增的边位置（上三角）。

## 安装 deeprobust（GitHub 版本）
如需直接使用 GitHub 版本（而非 PyPI 发布版），可执行：

```bash
# 方式一：直接从 GitHub 安装指定分支（示例 master）
pip install git+https://github.com/DSE-MSU/DeepRobust.git@master

# 方式二：本地可编辑安装
git clone https://github.com/DSE-MSU/DeepRobust.git
cd DeepRobust
pip install -e .
```

完成后再次运行本项目脚本即可正常加载数据集。

## 许可证与致谢
- 数据集加载来自 `deeprobust`，请遵循其许可证与使用规范。

如需我帮你调整网格、改策略或接入新的评估模型，告诉我你的目标与优先级即可。
