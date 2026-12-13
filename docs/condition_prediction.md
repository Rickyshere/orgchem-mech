# 反应条件如何影响产物预测

在 180 条自然语言开发样本上，纯束搜索的首选产物从答对 100 条增至 113 条。教材组贡献了其中 10 条净增量，USPTO 组贡献了 3 条，BlindGold 组持平。现有结果支持改善条件识别和等价输入的一致性，尚不足以判断模型能否预测训练中没见过的反应族。

## 一条输入经过哪些模块

| 环节 | 代码入口 | 排查方法 |
| --- | --- | --- |
| 读条件 | [condition_text.py](../src/orgchem_mech/chem/condition_text.py) | `normalize_condition_text` 处理否定和完整试剂名。条件画像与 JSON 解析共用 `condition_switches` 和 `reagent_tags`，避免把“硼氢化钠”同时识别成“氢化钠”。 |
| 分配角色 | [llm_condition_parser.py](../src/orgchem_mech/chem/llm_condition_parser.py) | `deterministic_condition_parse` 区分试剂、催化剂、溶剂、后处理和旁观离子。SMILES 从保留大小写的原文提取。检查送入 L5 的 `l5_reagent_smiles` 是否包含预期试剂。 |
| 选择预测路径 | [forward_predictor.py](../src/orgchem_mech/chem/forward_predictor.py) | `predict_substrate_reaction_pathways` 默认用确定性解析器。常规路径会计算量子描述符，调用已有反应族规则和通用算子。`beam_search_only=True` 跳过这段常规预测，直接进入束搜索。下文的“纯束搜索”仍包含反应中心规则和按需检索的模板，无法单独衡量神经网络的贡献。 |
| 提议产物 | [l5_macro_transformer.py](../src/orgchem_mech/chem/l5_macro_transformer.py) | L5 按反应物、试剂、溶剂分别规范化 SMILES，保留重复片段、同位素和立体化学。它用请求内的固定随机序列生成多种等价写法，再按各写法的平均分合并同一产物。 |
| 搜索与排序 | [elementary_beam_search.py](../src/orgchem_mech/chem/elementary_beam_search.py) | L2 搜索基元步骤，L4 参与打分。L5、反应中心规则和模板可补充目标产物。合并去重后优先用 L6 排序，不能使用时可退回 L4c。 |
| 审计与展示 | [mechanism_chain_validator.py](../src/orgchem_mech/chem/mechanism_chain_validator.py) 和 [app.py](../src/orgchem_mech/api/app.py) | `audit_predicted_pathway` 检查候选产物和提供的步骤。API 对未验证的示意图返回 `pathway_audit`，并标明 `verified=false` 和 `blocked_for_publication=true`。 |

`is_macro_only=true` 表示只有产物提议。即使展示了总反应式，也不能据此认定基元链已经展开。最终评测中，180 个首选候选都通过了 MechGate，其中 95 个仍是产物提议，15 个标为 `is_astar_unfolded=true`。MechGate 统计的是 `passed_strict_gate`，完整弯箭头和版面验证另有检查。

条件开关描述整段文本。否定只影响紧随其后的已知引发剂或光照短语。不同步骤出现低温和加热时，两个开关都可能为真。当前经验阈值是 ≤5 °C 和 ≥40 °C。单独出现的数字不作温度处理。碱性过氧化氢后处理会设置 `has_peroxide`，只有检测到 HBr 时才优先考虑自由基 HBr 加成。

## 三个泛化问题

### 换一种条件写法，能否识别遗漏的试剂

[试剂补全模型](../src/orgchem_mech/chem/condition_recovery.py)只看条件文本。它用连续 2 到 5 个字符作为特征，为每个常见试剂片段训练一个逻辑回归分类器。每折只学习至少出现 25 次的片段。模型只补充得分达到 0.8 的缺失片段，保留已有化学角色。遇到纯 SMILES、已知否定表达、含未知字符组合的独立短缩写，或新增片段的总电荷不为零时，模型放弃补全。

[训练与验证报告](../data/rsi_logs/condition_recovery.json)按试剂集合判分，忽略钠、钾、锂旁观阳离子。下表比较同一套确定性解析器关闭和启用补全的结果。

| 验证方式 | 样本 | 试剂 F1 | 试剂集合完全匹配率 |
| --- | ---: | ---: | ---: |
| 按 2,396 种规范化条件文本分组，五折交叉验证 | 3,000 | 76.69% → 81.04% | 63.70% → 69.03% |
| 按 217 种完整试剂集合分组，五折交叉验证 | 3,000 | 76.69% → 77.99% | 63.70% → 65.47% |
| 排除与训练集或自然语言开发集共用底物集合或规范化文本的验证样本 | 187 | 74.62% → 81.30% | 57.75% → 65.24% |

验证集原有 250 条，去掉 63 条后剩余 185 种条件写法。187 条中只有 4 条使用了训练集中从未出现的试剂组合，补全没有改变这 4 条的答案。第二种分组验证更能反映新组合的难度。[单独关闭文本规范化的对照](../data/rsi_logs/condition_transfer.json)显示，只统一大小写、空格和下标时，试剂 F1 为 67.02%。这些样本来自项目已有的条件生成流程，仍可能共享句式。

补全默认关闭。180 条开发样本中，只有 11 条解析结果发生变化。对这 11 条[关闭补全](../data/rsi_logs/eval_nl_cond_recovery_control.json)和[启用补全](../data/rsi_logs/eval_nl_cond_recovery_added.json)分别跑束搜索，产物 Top‑1 从 9/11 变为 10/11，Top‑4 仍为 10/11。Top‑1 校准误差 ECE 从 0.2385 升到 0.2470，Brier 分数从 0.0751 升到 0.0857。样本太少，无法确认产物准确率有稳定提升。

### 同一个分子换一种 SMILES，模型还会给出同一产物吗

[等价输入实验](../data/rsi_logs/l5_invariance.json)在 RSI 和 USPTO 验证集中从第一条开始，每五条取一条。对每个化学角色反转原子编号，重新生成保留立体化学的 SMILES。两组都使用局部随机序列，模型权重、搜索宽度和排序保持一致。

| 数据集 | 原写法 Top‑1 | 改写后 Top‑1 | 规范化后两种写法的 Top‑1 | 改动前两种写法都正确 |
| --- | ---: | ---: | ---: | ---: |
| RSI | 12/20 | 14/20 | 12/20 | 12/20 |
| USPTO | 69/100 | 67/100 | 71/100 | 64/100 |

改动前 19 条的首选产物随写法变化。规范化后 120 对输入生成完全相同的视图，评测对相同视图只解码一次。两种写法都答对的样本从 76 条增至 83 条。RSI 的改写组少答对 2 条，说明统一输入也会丢掉某些写法偶然带来的优势。该实验只测 L5，完整搜索还受时间预算影响。

### 多种写法投票，能否改善排序

[固定候选池实验](../data/rsi_logs/l5_view_fusion.json)关闭了输入规范化，使用同一次解码的候选，比较平均分排序与倒数名次之和排序。规范化可能改变候选池，这组结果只适用于原写法。保留立体化学时，倒数名次排序令 RSI Top‑1 从 65/100 降到 63/100，USPTO 从 358/500 降到 356/500。Top‑4 分别从 82 升到 84、从 421 降到 420。实验代码留在评测脚本里，线上排序继续用平均分。

## 纯束搜索和教材组常规路径的端到端结果

[工作区基线](../data/rsi_logs/eval_nl_cond_cond_scope_before.json)和[最终结果](../data/rsi_logs/eval_nl_cond_cond_scope_final.json)都在 180 条开发样本上开启 `beam_search_only`，再对其中 60 条教材样本关闭这个开关，运行常规路径。评测均关闭视觉检查和可选试剂补全，没有更换 L5 或 L6 权重。预测函数默认走常规路径并开启视觉检查。

在有条件标注的 132 条样本中，确定性解析器的试剂 F1 从 66.46% 升至 82.63%，试剂集合完全匹配率从 52.27% 升至 73.48%。下表按项目原有的二维产物判分，允许匹配反应右侧发生变化的目标片段，与上面的 L5 立体化学判分不同。

| 指标 | 改动前 | 最终代码 |
| --- | ---: | ---: |
| 纯束搜索 Top‑1 | 100/180 | 113/180 |
| 纯束搜索 Top‑4 | 124/180 | 137/180 |
| 首选产物 ECE | 0.1121 | 0.0540 |
| Brier 分数 | 0.2264 | 0.1897 |
| 纯束搜索总耗时 | 342.4 秒 | 349.7 秒 |
| 教材组常规路径 Top‑1 | 25/60 | 41/60 |
| 教材组常规路径通过 MechGate | 54/60 | 60/60 |
| 教材组常规路径总耗时 | 16.38 秒 | 17.64 秒 |

纯束搜索 Top‑1 有 17 条从错变对，4 条从对变错。配对自助法估计提升 7.22 个百分点，95% 区间为 2.78 至 12.22 个百分点，双侧 McNemar 检验 p=0.0072。这个区间只反映抽样波动。[中间版本](../data/rsi_logs/eval_nl_cond_cond_scope_after.json)曾答对 116 条，最终版本少 3 条。按样本 ID 配对本地的[基线解析缓存](../out/tmp/nl_cond_cache_cond_scope_before.jsonl)和[最终解析缓存](../out/tmp/nl_cond_cache_cond_scope_final.jsonl)，逐项比较完整的 `parsed` 对象。解析结果相同的 80 条中，基线答对 41 条，最终版本答对 43 条。搜索预算和 L5 视图变化都可能影响结果。这两份缓存只保存在运行评测的工作区。

教材组常规路径另修复了已有步骤停在中间体、映射编号干扰产物比较和隐式氢漏计的问题。该组依赖已有反应族代码，不能用来证明模型能处理陌生反应族。

## 复现与数据边界

在项目根目录按[工程说明](../AGENTS.md)配置 Python。训练需要 `condition-training` 可选依赖，L5 实验还需要现有 PyTorch 环境和本地权重。训练脚本生成的模型位于 `models/condition_recovery.json`，按仓库约定不纳入版本管理。以下命令会重写同名评测报告，端到端运行使用新的标签。

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD\.venv\Lib\site-packages"
$py = (Get-Command python3.12 -ErrorAction Stop).Source
& $py scripts/eval_condition_transfer.py
& $py scripts/train_condition_recovery.py
& $py scripts/eval_l5_invariance.py --stride 5
& $py scripts/eval_l5_view_fusion.py --beam 8 --views 4
& $py scripts/eval_nl_cond_pipeline.py --parser-mode deterministic --tag local_check --refresh-cache --eval-curated-track1 --baseline-report data/rsi_logs/eval_nl_cond_cond_scope_before.json
& $py scripts/eval_nl_cond_pipeline.py --parser-mode deterministic --bench out/tmp/condition_recovery_changed.jsonl --tag local_control
& $py scripts/eval_nl_cond_pipeline.py --parser-mode deterministic --bench out/tmp/condition_recovery_changed.jsonl --tag local_added --recovery-model models/condition_recovery.json --baseline-report data/rsi_logs/eval_nl_cond_local_control.json
```

[端到端脚本](../scripts/eval_nl_cond_pipeline.py)按样本 ID 和分组配对，重复、缺失或分组不同会报错。使用者仍需确认底物、条件和答案相同。ECE 将首选候选的 `calibrated_prob` 分为 10 个等宽区间，排除没有候选的输入。基线中有一个零值，可能来自未打分时的默认值。评测层的预测和审计异常会写入 `errors`，所有对照均记录 0 条。搜索内部仍有捕获异常后继续运行的分支，次数未知。

[数据隔离审计](../data/rsi_logs/audit_split_isolation.json)报告封存集泄漏数为 0。封存集只做汇总审计。开发集 B、无条件版 C、D、E 和封存集 A、B、D 都没有条件文本，开发集 E 也没有试剂字段值。开发集 A 文件名中的 300 对应实际 298 条。本轮没有重跑其他盲测套件或 Qwen 模式。自然语言集 180 条都有文本，130 条另有试剂字段值。48 条 BlindGold 没有条件 JSON 标注，只参与产物评测。确定性解析器不输出机理族先验，相关 Top‑3 召回率为 0。
