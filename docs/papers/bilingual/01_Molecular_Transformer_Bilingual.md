# Paper 1 中英双语精读对照：Molecular Transformer (Schwaller et al., 2019)

- **英文原题**：*Molecular Transformer – A Model for Uncertainty-Calibrated Chemical Reaction Prediction*
- **作者与出处**：Philippe Schwaller, Teodoro Laino, Théophile Gaudin, Peter Bolgar, Costas Bekas, Alpha A. Lee（IBM Research Zurich & University of Cambridge），*ACS Central Science* 2019, 5(9), 1572–1583；本地原版 PDF：[01_Molecular_Transformer_Schwaller2019_arXiv1811.02633.pdf](file:///D:/auto_study_guideance_c_backup/orgchem_mech/docs/papers/01_Molecular_Transformer_Schwaller2019_arXiv1811.02633.pdf)
- **本篇精读目标**：吃透 **SMILES 分词与规范化**、**`separated` vs `mixed` 数据清洗口径**、**USPTO-MIT / USPTO-STEREO 标准划分**、**模型超参（为什么 `label_smoothing=0.0`）** 以及 **Top-k 评估与不确定性校准**。

---

## 1. 摘要（Abstract）

> **English Original**
> Organic synthesis is one of the key stumbling blocks in medicinal chemistry. A necessary yet unsolved step in planning synthesis is solving the forward problem: given reactants and reagents, predict the products. Similar to other work, we treat reaction prediction as a machine translation problem between SMILES strings of reactants-reagents and the products. We show that a multi-head attention Molecular Transformer model outperforms all algorithms in the literature, achieving a top-1 accuracy above 90% on a common benchmark dataset. Our algorithm requires no handcrafted rules, and accurately predicts subtle chemical transformations. Crucially, our model can accurately estimate its own uncertainty, with an uncertainty score that is 89% accurate in terms of classifying whether a prediction is correct. Furthermore, we show that the model is able to handle inputs without reactant-reagent split and including stereochemistry, which makes our method universally applicable.

**中文对照**
有机合成是药物化学中的主要瓶颈之一。合成规划中一个必要却尚未彻底解决的步骤是正向预测问题：给定反应物与试剂，预测产物。与先前工作类似，我们将反应预测视为反应物-试剂 SMILES 字符串到产物 SMILES 字符串之间的机器翻译问题。我们证明，基于多头注意力的 Molecular Transformer 模型优于文献中的所有算法，在常用基准数据集上的 Top-1 准确率超过 90%。我们的算法不需要任何手工规则，并能准确预测细微的化学转化。关键在于，模型能够准确估计自身的不确定性，其不确定性评分在判断预测是否正确时的分类准确率达到 89%（ROC-AUC 0.89）。此外，我们证明该模型能够处理不区分反应物与试剂、且包含立体化学信息的输入，使其具有广泛适用性。

---

## 2. 为什么放弃模板法与旧图方法？（Introduction 核心论点）

> **English Original**
> More problematically, all automatic template extraction algorithms rely on pre-existing atom mapping – a scheme that maps atoms in the reactants to atoms in the product. However, correctly mapping the product back to the reactant atoms is still an unsolved problem and, more disconcertingly, commonly used tools to find the atom-mapping (e.g. NameRXN) are themselves based on libraries of expert rules and templates. This creates a vicious circle – atom-mapping is based on templates and templates are based on atom-mapping...
> While an earlier version of the model included both reactants and reagents in the reaction center determination step, the accuracy was significantly improved by excluding the reagents from the reactivity score prediction in the more recent versions. This requires the user to know what are the identity of the reagents, which implicitly means that the user must already know the product as the reagent is defined as chemical species that do not appear in the product!

**中文对照**
更成问题的是，所有自动模板提取算法都依赖于预先存在的原子映射（atom mapping，即将反应物原子映射到产物原子的方案）。然而，把产物原子准确映射回反应物仍是一个未解决的难题；更令人不安的是，常用的原子映射工具（例如 NameRXN）本身就基于专家规则和模板库。这形成了一个恶性循环——原子映射依赖模板，而模板又依赖原子映射。
（对于图编辑方法如 Jin et al. WLDN）：虽然早期版本在反应中心定位步骤中同时包含反应物与试剂，但后续版本通过把试剂从反应性打分中剔除而大幅提高了准确率。但这要求用户预先知道哪些分子是“试剂”，而试剂的定义恰恰是“没有进入产物的化学物种”——这意味着用户必须事先就已经知道产物是什么！

- **精读笔记（对比你的项目）**：这就是为什么你在做 `USPTO_MIT` 评测时必须分清 **`separated`**（提前把反应物和试剂用 `>` 隔开，隐含了数据泄漏红利）和 **`mixed`**（把所有输入分子混在一起，不告诉模型谁是反应物谁是试剂，更接近真实实验室场景）！

---

## 3. 数据集划分、SMILES 分词与清洗口径（Data）

> **English Original**
> Table 1: Dataset splits and preprocessing methods used for the experiments:
> - **USPTO_MIT**: train = 409,035 | valid = 30,000 | test = 40,000 | total = 479,035 (No stereochemical information)
> - **USPTO_LEF**: test = 29,360 | total = 349,898 (Subset of USPTO_MIT without multi-step/non-linear electron flow reactions)
> - **USPTO_STEREO**: train = 902,581 | valid = 50,131 | test = 50,258 | total = 1,002,970 (Patent reactions until Sept. 2016, includes stereochemistry)
>
> Preprocessing methods:
> - `separated`: `COc1c(C)c(C)c(OC)c(C(CCCCC#CCCO)c2ccccc2)c1C>C.CCO.[Pd]` $\to$ `COc1c(C)c(C)c(OC)c(C(CCCCCCCCO)c2ccccc2)c1C`
> - `mixed`: `C.CCO.COc1c(C)c(C)c(OC)c(C(CCCCC#CCCO)c2ccccc2)c1C.[Pd]` $\to$ `COc1c(C)c(C)c(OC)c(C(CCCCCCCCO)c2ccccc2)c1C`
>
> All the reactions used in this work were canonicalized using RDKit. The inputs for our model were tokenized with the regular expression found in [28]. In contrast to Schwaller et al. [28], the reagents were not replaced by reagent tokens, but tokenized in the same way as the reactants.

**中文对照**
本文使用四个核心数据集：
- **USPTO_MIT**：训练集 409,035 条、验证集 30,000 条、测试集 40,000 条（共 479,035 条，**不含立体化学信息**）；
- **USPTO_LEF**：USPTO_MIT 的子集（共 349,898 条，测试集 29,360 条，剔除了多步反应和非线性电子流如周环反应）；
- **USPTO_STEREO**：训练集 902,581 条、验证集 50,131 条、测试集 50,258 条（共 1,002,970 条，**保留手性 `@/@@` 与顺反 `/\` 立体化学信息**）。

两种预处理方式：
- **`separated`（分离式）**：用 `>` 将“贡献原子到产物的反应物”和“不贡献原子的试剂/溶剂/催化剂”隔开；
- **`mixed`（混合式）**：把反应物和试剂全部用 `.` 拼在一起并打乱/规范排序，模型必须自己判断反应中心在哪里，难度显著更高。

所有反应均使用 **RDKit 规范化（canonicalized）**，并采用**原子级正则表达式分词**（而不是把常见试剂替换成固定词元，试剂与反应物采用完全相同的原子级分词）。

- **精读笔记（关键细节）**：
  1. 正则分词表达式就是你项目 [l5_macro_transformer.py](file:///D:/auto_study_guideance_c_backup/orgchem_mech/src/orgchem_mech/chem/l5_macro_transformer.py#L28-L30) 里用的那一条：`(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])`。
  2. **SMILES 数据增强（SMILES Augmentation）**：把训练集里每条反应的分子替换成等价的**随机非规范 SMILES**（double the training data），Top-1 直接从 `88.8%` 涨到 `89.6%`（+0.8%）。

---

## 4. 模型架构与关键训练技巧（The Molecular Transformer）

> **English Original**
> While the base transformer model had 65M parameters, we decreased the number of trainable weights to 12M by going from 6 layers of size 512 to 4 layers of size 256. We experimented with label smoothing and the number of attention heads. In contrast to the NMT model, we set the label smoothing parameter to 0.0. As seen below, a non-zero label smoothing parameter encourages the model to be less confident and therefore negatively affects its ability to discriminate between correct and incorrect predictions. Moreover, we observed that at least 4 attention heads were required to achieve peak accuracies. We however, kept the original 8 attention heads... For the training we use the ADAM optimizer and vary the learning rate as described in [31] using 8000 warm up steps, the batch size is set to approximately 4096 tokens, the gradients are accumulated over four batches and normalized by the number of tokens.

**中文对照**
虽然标准 NLP Transformer 有 6,500 万参数，但我们将可训练权重缩小到 **1,200 万参数**（从 6 层 512 维降至 **4 层 256 维**，8 个注意力头）。与机器翻译（NMT）不同，我们将 **Label Smoothing 设为 `0.0`**——实验表明非零的标签平滑会让模型变得不够自信，从而损害其区分“正确预测”与“错误预测”的不确定性校准能力。优化器采用 Adam + 8,000 步学习率预热（Noam 调度），按 token 计批大小约 4,096 tokens，梯度累积 4 步并按 token 数归一化。

- **精读笔记（极其重要的实操启示）**：
  1. **1,200 万参数在 USPTO-MIT 上就能做到 90.4% Top-1！** 这说明反应预测的瓶颈很多时候不是参数量，而是**完整训满收敛（48 小时 on P100）+ 随机 SMILES 增强 + 最后 20 个 checkpoint 权重平均（Weight Averaging）**！
  2. **Checkpoint 权重平均（`Augm. av. 20`）**：几乎零推理开销，就能把单模型 Top-1 从 `90.1%` 提到 `90.4%`，性价比远高于跑 20 个模型集成（推理慢 15 倍只多 0.2%）。
  3. **`label_smoothing=0.0` 对不确定性校准很关键**：你们的 L5 目前设了 `label_smoothing=0.05`，如果后续追求高校准置信度（给双轨融合用），建议试一下 `0.0`！

---

## 5. 核心实验结果与评估口径（Results & Discussion）

| 数据集与设定 | Top-1 (%) | Top-2 (%) | Top-3 (%) | Top-5 (%) | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `USPTO_MIT separated` | **90.4** | 93.7 | 94.6 | 95.3 | 单模型（随机 SMILES 增强 + 末 20 checkpoint 平均） |
| `USPTO_MIT mixed` | **88.6** | 92.4 | 93.5 | 94.2 | 不区分反应物与试剂，真实场景更硬核 |
| `USPTO_STEREO separated` | **78.1** | 84.0 | 85.8 | 87.1 | 保留手性与顺反立体化学 |
| `USPTO_STEREO mixed` | **76.2** | 82.4 | 84.3 | 85.8 | 立体化学 + 混合输入 |

- **评估口径要点**：
  - 预测生成的 SMILES 必须先用 **RDKit 规范化**，再与规范化的真实产物做精确字符串匹配（Exact Canonical Match）；
  - 当时所有基线（S2S 80.3%、WLDN 79.6%、ELECTRO 82.4%、WLDN5 85.6%）均采用单模型对比，因此论文主表也严格只用单模型对比以保证公平（集成模型 `91.0%` 单独列出）。
  - **不确定性校准**：直接用模型解码输出序列的联合概率作为置信度评分，在判断预测是否正确的二分类任务上达到 **ROC-AUC = 0.89**。
