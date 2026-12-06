# Milestone 3 · 成员 B（误差分析）操作指南

研究问题：**换成 HeaRT 困难负样本后，GNN（GAE / VGAE / SEAL）是否真的比数共同邻居（CN / AA）更好？什么情况下赢、什么情况下输？**

## 0. A 已经交付了什么、缺什么

| A 的文件 | 内容 | 对 B 够不够 |
|---|---|---|
| `results/m3/unified_raw_results.csv` | 每个 数据集 × 模型 × 配置 × seed × 设置(easy/heart) × 划分(valid/test) 一行指标（AUC、AP、MRR、Hits@K），GNN 10 个 seed | 够做 **性能下降** 和 **seed 方差** |
| `results/m3/summary_statistics.csv` | 上表的 mean ± std | 同上 |
| `results/m3/run_log.txt` | 说明：只用 valid 选配置；PubMed 没有 SEAL 测试结果 | 写局限时引用 |

**缺：逐条边的分数。** 没有它就做不了“按共同邻居数分组”“失败案例”“GAE+CN 融合”。解决办法：用 A 自己的代码（`baselines_m2.train_autoencoder`、heuristics、A 的 SEAL notebook）重新训练并把每条边的分数存下来，即 `src/export_scores_m3.py`。脚本会把重跑结果和 A 同一 seed 的数字对比（`export_check.csv`），CN/AA 应完全一致，GAE/VGAE 应基本一致，这一步本身就是复现性证据。

划分是 HeaRT 固定划分（85/5/10），所有模型共用；seed 只影响模型初始化和负采样。

## 1. 新增文件

| 文件 | 作用 |
|---|---|
| `src/export_scores_m3.py` | 重训模型，保存逐边分数（`results/m3/scores/*.npz`，大文件，已加入 .gitignore）和小的逐边排名表 `results/m3/per_edge_ranks.csv.gz` |
| `src/seal_model.py` | A 的 SEAL notebook 代码原样搬进模块，方便导入（没有改模型） |
| `src/analysis_m3.py` | 全部分析：表格 → `results/m3/analysis/`，图 → `results/m3/figures/`（PNG 300 dpi + PDF） |
| `notebooks/m3_member_b_analysis.ipynb` | Colab 一键运行全部步骤，交作业时保留输出 |

## 2. 分步操作

**第 1 步：把文件放进仓库。** 我没有该仓库的写权限。两种方式任选：
- 你有写权限：在仓库里 `git checkout -b m3-member-b-analysis`，把压缩包里的文件按相同路径复制进去（或 `git am 0001-*.patch`），提交并推送，开 PR 指向 A 的分支或 main。
- 没有写权限：fork 仓库后同样操作，从 fork 开 PR；或者把压缩包发给 A/仓库主人让他们提交。

**第 2 步：在 Colab 运行 notebook。** 打开 `notebooks/m3_member_b_analysis.ipynb`，运行时选 GPU，`BRANCH` 改成你推送的分支名，然后“全部运行”。
- CN/AA/GAE/VGAE，三个数据集，5 个 seed：几分钟。
- SEAL（可选，Cora + CiteSeer，3 个 seed）：每个 seed 约 10–20 分钟。时间不够就设 `RUN_SEAL = False`，其余分析照常进行，报告里写明“逐边分析不含 SEAL”。

**第 3 步：检查复现。** 看 notebook 里 `export_check` 那一格：CN/AA 的 `MRR_diff` 必须为 0；GAE/VGAE 接近 0。如果差很多，先别往下写，检查是不是装了不同版本的 PyG。

**第 4 步：把 notebook 连同输出保存到仓库**，并提交 `results/m3/analysis/`、`results/m3/figures/`、`per_edge_ranks.csv.gz`、`export_check.csv`。

**第 5 步：把图表交给 C**，按下面第 4 节的要点写 Results & Analysis。

只想先看 A 的 CSV 能得出的部分（不用 GPU、不用下载数据）：`python src/analysis_m3.py --part 1`。这部分我已经跑过，结果见下一节。

## 3. 每项分析做什么、怎么读

### 3.1 标准 vs HeaRT 的性能下降（图 1，`drop_table`）
- 每个数据集 × 模型取 **验证集 HeaRT MRR 最高** 的配置（`chosen_configs`，只看 valid），然后报告 test 上 easy 与 heart 的 mean ± std，以及逐 seed 计算的相对下降 `(easy − heart) / easy`。
- 主指标用 MRR（每个正样本在自己的候选里排第几）；同时给 AUC，用来说明 AUC 掩盖了问题。AP 不要跨设置比较（正负比例从 1:1 变成 1:500，AP 必然暴跌，没有意义）。

已用 A 的数据跑出的结果（test，HeaRT MRR %）：

| | CN | AA | GAE | VGAE | SEAL |
|---|---|---|---|---|---|
| Cora | 9.78 | **11.91** | 5.69 ± 0.34 | 4.19 ± 0.30 | 10.94 ± 1.09 |
| CiteSeer | 8.42 | **10.82** | 7.24 ± 0.69 | 4.72 ± 0.86 | 8.71 ± 1.13 |
| PubMed | 2.28 | 2.63 | **2.82 ± 0.14** | 2.46 ± 0.08 | – |

- MRR 下降 48–84%，AUC 在 Cora/CiteSeer 只降 4–11%，PubMed 约 20%。
- 换成困难负样本后排名翻转：easy 设置下 CiteSeer 上 GAE（35.2）领先 AA（29.4），HeaRT 下 AA 反超（10.8 vs 7.2）。SEAL 下降最少（48%、55%），因为它学的正是结构/共同邻居信号。
- 一个值得写的现象：HeaRT 下 GAE 的 **AUC 仍高于 CN**（Cora 83.5 vs 66.3），**MRR 却低于 CN**。AUC 是把所有查询的正负样本混在一起比，GAE 能把“正样本”和“别的正样本的负样本”分开，却分不开 **同一节点附近** 的困难负样本，而后者才是实际推荐要做的事。

### 3.2 跨 seed 方差（图 2，`seed_variance`、`seed_wins_vs_heuristics`）
- 10 个 seed 的 std、变异系数 CV、min/max；再数“每个 seed 是否赢过 CN/AA”。
- 结果：GAE 在 Cora 上 0/10 个 seed 赢 CN，CiteSeer 1/10；SEAL 在两个数据集上都 8/10 赢 CN，但赢 AA 的只有 1/10（Cora）和 0/10（CiteSeer）。
- SEAL 最不稳定：HeaRT MRR 的 CV 为 10–13%（Cora 最差 seed 8.52、最好 12.14，跨越了 CN 的 9.78）。只跑 1 个 seed 的论文可能得出相反结论，这正好支撑“必须报告多 seed”的论点。
- 逐边层面（第 2 部分，`per_edge_seed_instability`）：同一条边在不同 seed 下是否进出 top-10。

### 3.3 调参检查（`default_vs_tuned`）
A 的调参网格 6 个配置都用了 `weight_decay=1e-4`，没有包含默认配置（wd=0）。结果所有“调过的”配置在 **验证集** 上都比默认差（例如 Cora GAE 3.21 vs 5.89），所以按验证集选，最终用的是默认配置。这不算泄漏（只看了 valid），但应写进局限：调参预算小、网格设计有缺陷，GNN 可能还没达到最佳状态。

### 3.4 按共同邻居数分组（图 3，`cn_bucket_metrics`、`cn_bucket_sizes`、`hard_negative_cn`）
- 对每条 test 正样本，用 **仅训练图** 计算 CN(u,v)，分成 0、1–2、≥3 三组；每组内算 HeaRT MRR / Hits@10（先按 seed 算，再 mean ± std）。同时报告每组占多少比例。
- `hard_negative_cn`：同组正样本对应的 500 个困难负样本里，CN ≥ 正样本 CN 的比例。HeaRT 负样本就是按 CN 类启发式挑的，所以它解释“为什么 CN 本身在 HeaRT 下也会掉”。
- `degree_bucket_metrics`：按两端点较小的度（1、2–3、4–9、≥10）分组，看冷启动节点。
- 预期解读模板：CN=0 组里 CN/AA 只能靠并列平均排名（相当于瞎猜），这是 GNN 唯一可能稳定占优的地方；CN≥3 组里启发式几乎完美。重点写：**GNN 的优势集中在哪一组、占多少比例的边**。

### 3.5 失败案例（图 4，`failure_summary`、`failure_examples`）
- 每条 test 边取各 seed 的平均排名（共 501 个候选，1 = 最好）。定义：排名 ≤ 10 为“成功”，> 100 为“失败”。
- 四类：GAE 失败但 CN 成功；GAE 成功但 CN 失败；所有模型都失败；所有模型都成功。每类给数量、占比、CN 中位数、CN=0 比例、度的中位数。
- `failure_examples` 列出每个方向差距最大的 15 条边（节点 id、度、CN、各模型排名），挑 2–3 个写进报告，格式例如：“边 (u, v)：两端度为 a、b，共同邻居 c 个；CN 排第 1，GAE 平均排第 230（5 个 seed）”。
- 写的时候要用数据说话，不要猜原因：只写表里能看到的特征（CN、度）。

### 3.6 GAE + CN 融合（图 5，`fusion_summary`）
- `score = α · z(GAE) + (1 − α) · z(log(1 + CN))`，z 标准化的均值/方差只用验证集候选分数计算。
- α ∈ {0, 0.05, …, 1}，**每个 seed 在验证集 HeaRT MRR 上选 α**，然后只在 test 上算一次。图 5 同时画出 test 曲线，只用于展示，不参与选择（报告里说清楚）。
- 解读：如果融合后高于 GAE 和 CN 两者，说明两者错在不同的边上（与 3.5 的“GAE 成功但 CN 失败”呼应）；如果选出的 α 接近 0，说明 GAE 几乎没有提供额外信息。

## 4. Results & Analysis 写作要点（给 C，英文报告）

建议结构（约 1–1.5 页 + 3 张图）：

1. **Main comparison (Table + Fig. 1).** 一句话结论先行，例如：*"Under HeaRT hard negatives, no GNN beats Adamic–Adar on Cora or CiteSeer; only SEAL beats Common Neighbours, and GAE/VGAE fall below both heuristics."* 给出 mean ± std（10 seeds）和相对下降。
2. **Why the easy benchmark misled us.** MRR 降 48–84% 而 AUC 只降 4–11%；GAE 的 AUC 仍高于 CN 但 MRR 更低 → pooled AUC rewards separating positives from unrelated pairs, not ranking a link against its plausible alternatives.
3. **Where GNNs win and lose (Fig. 3).** 按 CN 分组的结果；写出每组边的占比和哪个模型领先。
4. **Failure analysis (Fig. 4 + 2–3 examples).** 四类边的数量和特征。
5. **Stability across seeds (Fig. 2).** SEAL CV 10–13%，单 seed 的结论可能翻转；GAE 0/10 seeds beat CN on Cora。
6. **Can heuristics and GNNs be combined? (Fusion).** 结果 + α 只在验证集选择的说明。
7. **Limitations.** ① 只有 Planetoid 三个小引文图；② PubMed 无 SEAL（算力）；③ 调参网格小，且全部带 weight decay，未包含默认配置；④ HeaRT 困难负样本由启发式生成，天然对 CN 类方法“针对性”强，也有少量负样本其实是未见的真实边（A 的 leak check 报告了比例）；⑤ 逐边分析是重新训练得到的分数，与 A 的运行在 GPU 上可能有微小差异（见 `export_check.csv`）。

注意事项：
- 所有数字都从 `results/m3/analysis/*.md` 复制，不要手抄 notebook 输出。
- 图注写清：test split、mean ± std over N seeds、HeaRT = 500 hard negatives per positive。
- 不要说“GNN 没用”：结论是 **在这个基准和这个调参预算下**，简单启发式和 GNN 打平或更好，而 GNN 的优势集中在 CN=0 的那部分边上（以第 2 部分实际结果为准）。
