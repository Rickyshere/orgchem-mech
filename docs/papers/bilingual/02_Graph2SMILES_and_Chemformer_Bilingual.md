# Paper 2 & 3 中英双语精读对照：Graph2SMILES (Tu & Coley, 2022) 与 Chemformer (Irwin et al., 2022)

- **Graph2SMILES 原题**：*Permutation Invariant Graph-to-Sequence Model for Template-Free Retrosynthesis and Reaction Prediction*（Zhengkai Tu & Connor W. Coley, MIT，*JCIM* 2022）；本地原版 PDF：[03_Graph2SMILES_TuColey2022_arXiv2110.09681.pdf](file:///D:/auto_study_guideance_c_backup/orgchem_mech/docs/papers/03_Graph2SMILES_TuColey2022_arXiv2110.09681.pdf)
- **Chemformer 原题**：*Chemformer: A Pre-Trained Transformer for Computational Chemistry*（Ross Irwin, Spyridon Dimitriadis, Jiazhen He, Esben Jannik Bjerrum, AstraZeneca，*Mach. Learn.: Sci. Technol.* 2022, 3, 015022；官方开放获取页面：`https://iopscience.iop.org/article/10.1088/2632-2153/ac3ffb`，开源仓库：`https://github.com/MolecularAI/Chemformer`）
- **本篇精读目标**：吃透 **序列模型 vs. 图模型的结构性优缺点**、**Graph2SMILES 局部 D-MPNN + 全局图注意力架构**、以及 **顶刊审稿人认可的对比表与消融实验写法**。

---

## 1. Graph2SMILES 摘要（Abstract）

> **English Original**
> Natural language approaches that model each problem as a SMILES-to-SMILES translation lead to a simple end-to-end formulation, reduce the need for data preprocessing, and enable the use of well-optimized machine translation model architectures. However, SMILES representations are not an efficient representation for capturing information about molecular structures, as evidenced by the success of SMILES augmentation to boost empirical performance. Here, we describe a novel Graph2SMILES model that combines the power of Transformer models for text generation with the permutation invariance of molecular graph encoders that mitigates the need for input data augmentation. ... In our encoder, an attention-augmented directed message passing neural network (D-MPNN) captures local chemical environments, and the global attention encoder allows for long-range and intermolecular interactions, enhanced by graph-aware positional embedding. Graph2SMILES improves the top-1 accuracy of the Transformer baselines by 1.7% and 1.9% for reaction outcome prediction on USPTO_480k and USPTO_STEREO datasets respectively, and by 9.8% for one-step retrosynthesis on the USPTO_50k dataset.

**中文对照**
把反应预测和逆合成建模为 SMILES 到 SMILES 翻译的自然语言方法具有端到端简洁、预处理少、可直接复用成熟机器翻译架构的优点。然而，SMILES 并不是捕捉分子结构的高效表征——这一点从“必须靠随机 SMILES 增强才能显著提分”即可看出。本文提出 Graph2SMILES 模型，将 Transformer 的文本生成能力与分子图编码器的**置换不变性（Permutation Invariance）**结合起来，从而彻底省去输入端的数据增强。在编码器中，注意力增强的有向消息传递网络（D-MPNN）捕捉局部化学环境，全局注意力编码器配合图感知位置编码（graph-aware positional embedding）捕捉长程与分子间相互作用。Graph2SMILES 在 `USPTO_480k` 和 `USPTO_STEREO` 正向反应预测上分别比纯 Transformer 基线提升 `1.7%` 和 `1.9%` Top-1 准确率，在 `USPTO_50k` 单步逆合成上提升 `9.8%`。

---

## 2. 序列模型 vs. 图模型的本质差异（核心方法对照）

> **English Original (Graph2SMILES, Sec. 2.2)**
> We replace the encoder part of the standard Transformer model used in Molecular Transformer with a novel attention-augmented directed message passing encoder, followed by a global attention encoder with carefully designed graph-aware positional embedding. Each module has its intuitive function: the D-MPNN captures the local chemical context, the global attention encoder allows for global-level information exchange, and the graph-aware positional embedding enables the attention encoder to make use of topological information more explicitly.

**中文对照**
我们将 Molecular Transformer 中标准的序列编码器替换为两阶段图编码器：先用注意力增强的有向消息传递网络（D-GAT / D-GCN）在有向键 $(u \to v)$ 上传递消息（防止相邻原子间来回“震荡/totters”），再接一个带**图感知相对位置编码**的全局 Transformer 编码器。两者分工明确：D-MPNN 捕捉局部官能团环境，全局注意力负责分子内长程和**多分子间（反应物 A 与反应物 B 之间）**的信息交互，而图最短路径分桶距离 $B_{u,v}$ 显式告诉注意力头“两个原子相距几根键，或者是否属于不同分子”：

$$B_{u,v} = \begin{cases} \text{dist}(u,v), & \text{dist}(u,v) < 8 \\ 8, & 8 \le \text{dist}(u,v) < 15 \\ 9, & \text{dist}(u,v) \ge 15 \text{ 且同属一分子} \\ 10, & u, v \text{ 分属不同分子} \end{cases}$$

### 序列模型（Molecular Transformer / Chemformer）与图模型（Graph2SMILES）优缺点速查

| 维度 | 纯序列模型（Molecular Transformer / Chemformer） | 图到序列模型（Graph2SMILES） |
| :--- | :--- | :--- |
| **表征特点** | 把分子压扁成一维 SMILES 字符串；同一分子有多种等价写法，**不具备置换不变性** | 输入原生是分子图 $(V, E)$，严格**置换不变**，与 SMILES 写法顺序无关 |
| **优势** | 极易做大规模无标注自监督预训练（**Chemformer** 在 1 亿 ZINC 分子上做 BART 掩码去噪预训练，微调收敛极快，USPTO-MIT mixed 达 **91.3%**） | 无需输入端 SMILES 数据增强；小数据/逆合成任务上结构归纳偏置极强（`USPTO_50k` 比纯 Transformer 高 +9.8%） |
| **短板** | 严重依赖 SMILES 数据增强（1×~100×）或海量预训练；分子拓扑远近在字符串上被拆散 | 编码器图计算比纯序列慢；且**输出端仍是 SMILES 解码器**，同样不保证原子守恒或输出弯箭头机理 |

---

## 3. 顶级论文怎么写对比实验与消融实验？（Sec. 4.3–4.5 精读范本）

> **English Original (Sec. 4.3 & 4.5)**
> While there is still a gap between Graph2SMILES and Augmented Transformer or Chemformer, our approach does not use test-time data augmentation and ensembling as in Augmented Transformer, nor have we performed pretraining as in Chemformer whose models have up to 10 times as many parameters as Graph2SMILES.
>
> From the results in Table 4, the removal of graph-aware positional embedding leads to a drop in top-1 accuracy of 2.1 points. The effect of removing the global attention encoder is more significant, decreasing the top-1 accuracy by 8.3 points.

**中文对照**
虽然 Graph2SMILES 与 Augmented Transformer 或 Chemformer 之间仍有差距，但我们的方法没有像 Augmented Transformer 那样使用测试时数据增强和集成，也没有像 Chemformer 那样进行大规模预训练（后者的参数量最高可达 Graph2SMILES 的 10 倍）。
在消融实验（表 4，USPTO_50k）中，去掉图感知位置编码导致 Top-1 下降 `2.1` 个百分点（`52.9% → 50.8%`），而去掉全局注意力编码器导致 Top-1 大跌 `8.3` 个百分点（`52.9% → 44.6%`），证明 D-MPNN、图位置编码与全局注意力三者缺一不可。

### 你写自己论文时最值得直接照搬的 4 条写作规范

1. **正向反应对比表（表 1）严格统一设定**：只拿同样在 `USPTO_480k_mixed` 上评测的方法同台对比（MEGAN 86.3%、Molecular Transformer 88.6%、Graph2SMILES 90.3%、Augmented Transformer 90.6%、Chemformer 91.3%）；把只测了更简单的 `separated` 的方法挪到附录，避免不公平混比。
2. **用特征勾选项把“外挂技巧”摊在桌面上**：表 2/表 3 专门列出 `Templ.`（是否用模板）、`Map.`（是否要原子映射）、`Aug.`（是否用输出增强），按是否用外挂分组比较——**哪怕总分不是全场最高，只要在“同条件无外挂组”做到第一，审稿人就认！**
3. **诚实解释不如别人的原因，不硬吹**：明确写出 Chemformer 参数量是自己 10 倍且做了 1 亿分子预训练，然后指出“预训练和集成与本架构正交，未来可叠加”。
4. **控制变量的减法消融（Leave-One-Out Ablation）**：每次只拆掉**一个**模块（去掉位置编码 / 去掉全局注意力），用精确掉分幅度证明每个组件的必要性——对比我们之前 M5 同时改了预算和 L4c，后续补实验时拆成“只放宽预算”和“预算+L4c”两行就是标准 JCIM 写法！
