"""One-shot number refresh for both manuscripts (en + zh).

Applies the 16,500-step -> 37,354-step result set to every stat in prose and
tables, plus the two wording changes for the training-budget claim. Idempotent:
substitutions that no longer match are counted as skipped.
"""

from pathlib import Path

ROOT = Path(r"D:\auto_study_guideance_c_backup\orgchem_mech")

EN_SUBS = [
    # abstract
    ("34.10 +/- 0.77% (mean +/- s.d. over three reranker seeds)", "34.46 +/- 1.87% (mean +/- s.d. over three reranker seeds)"),
    ("9.15% to 49.71 +/- 0.70%", "9.15% to 50.94 +/- 1.57%"),
    ("57.73% to 96.91 +/- 0.35%", "57.73% to 96.99 +/- 0.32%"),
    # results 2.3
    ("Top-1 reaches 34.10 +/- 0.77% and Top-4 49.71 +/- 0.70% across all 918 reactions, with the strict gate at 96.91 +/- 0.35%",
     "Top-1 reaches 34.46 +/- 1.87% and Top-4 50.94 +/- 1.57% across all 918 reactions, with the strict gate at 96.99 +/- 0.32%"),
    ("the system reaches 57.27 +/- 1.27% Top-1 and 74.39 +/- 0.96% Top-4",
     "the system reaches 56.49 +/- 3.19% Top-1 and 73.27 +/- 2.43% Top-4"),
    ("49.71% of reactions have a correct product inside the four returned candidates while 34.10% place it first, so 15.6 percentage points, and 25.8 points on Blind300 alone",
     "50.94% of reactions have a correct product inside the four returned candidates while 34.46% place it first, so 16.5 percentage points, and 16.8 points on Blind300 alone"),
    # results 2.5
    ("the system reaches 57.27% Top-1", "the system reaches 56.49% Top-1"),
    ("it reaches 33.78%", "it reaches 34.00%"),
    ("42.00%", "44.00%"),
    ("12.33% on oMe200 and 3.33% on Fukuyama120", "13.00% on oMe200 and 4.17% on Fukuyama120"),
    ("standard deviation is small overall (0.77 points on 918 reactions) but larger on the human-annotated suite (2.14 points)",
     "standard deviation is 1.87 points on 918 reactions and larger on the human-annotated suite (4.37 points)"),
    # discussion
    ("keeps 96.91% of Top-1 outputs compliant", "keeps 96.99% of Top-1 outputs compliant"),
    ("a rule baseline manages 57.73%", "a rule baseline manages 57.73%"),
    ("the pool it reorders already contains the right answer 49.71% of the time",
     "the pool it reorders already contains the right answer 50.94% of the time"),
    ("Its 15.6-point Top-4-to-Top-1 gap", "Its 16.5-point Top-4-to-Top-1 gap"),
    # table 4 row
    ('"34.10% (N = 918, sealed)"', '"34.46% (N = 918, sealed)"'),
    # table 1 R10 row
    ('["R10", "+ macro transformer, calibrated fusion", "34.10 +/- 0.77", "49.71 +/- 0.70", "96.91 +/- 0.35"]',
     '["R10", "+ macro transformer, calibrated fusion", "34.46 +/- 1.87", "50.94 +/- 1.57", "96.99 +/- 0.32"]'),
    # table 2 rows
    ('["A  Blind300", "298", "57.27 +/- 1.27", "74.39 +/- 0.96", "97.65 +/- 0.34"]',
     '["A  Blind300", "298", "56.49 +/- 3.19", "73.27 +/- 2.43", "97.88 +/- 0.20"]'),
    ('["B  Human150", "150", "33.78 +/- 2.14", "63.33 +/- 2.67", "98.00 +/- 0.00"]',
     '["B  Human150", "150", "34.00 +/- 4.37", "61.33 +/- 3.46", "98.22 +/- 0.77"]'),
    ('["C  Fukuyama120", "120", "3.33 +/- 0.00", "8.33 +/- 0.00", "93.89 +/- 1.27"]',
     '["C  Fukuyama120", "120", "4.17 +/- 0.00", "9.17 +/- 0.00", "96.11 +/- 0.96"]'),
    ('["D  oMe200", "200", "12.33 +/- 0.76", "22.00 +/- 0.50", "96.17 +/- 0.29"]',
     '["D  oMe200", "200", "13.00 +/- 0.00", "28.00 +/- 0.00", "95.33 +/- 0.29"]'),
    ('["E  SynEPD150", "150", "42.00 +/- 0.67", "57.11 +/- 0.77", "97.78 +/- 0.39"]',
     '["E  SynEPD150", "150", "44.00 +/- 1.33", "60.22 +/- 1.39", "96.89 +/- 0.38"]'),
    ('["Overall", "918", "34.10 +/- 0.77", "49.71 +/- 0.70", "96.91 +/- 0.35"]',
     '["Overall", "918", "34.46 +/- 1.87", "50.94 +/- 1.57", "96.99 +/- 0.32"]'),
    # fig1 legend
    ("R10 is mean +/- s.d. over three independently seeded reranker retrainings",
     "R10 is mean +/- s.d. over three independently seeded reranker retrainings"),
    # abstract fold increase wording (6.7-fold still ok: 34.46/5.12 = 6.73)
]

EN_WORDING = [
    # training-budget claim: add the plateau caveat with the new evidence
    ("and that adding effective depth to a model in this regime is the expensive way to buy what more data "
     "passes buy cheaply. We make no claim that this ordering survives at convergence.",
     "and that adding effective depth to a model in this regime is the expensive way to buy what more data "
     "passes buy cheaply. The ordering itself did not survive further training: extending the same model "
     "from 16,500 to 37,354 steps (2.27 to 5.10 epochs) lowered validation loss by a further 9.5% (0.0913 "
     "to 0.0826) but moved overall Top-1 by only 0.36 points, inside the 1.87-point replicate deviation. "
     "Past roughly two epochs the dominant error term shifts from generation to ranking."),
]

ZH_SUBS = [
    ("34.10 ± 0.77%", "34.46 ± 1.87%"),
    ("49.71 ± 0.70%", "50.94 ± 1.57%"),
    ("96.91 ± 0.32%", "96.99 ± 0.32%"),  # guard: old zh used 0.35
    ("96.91 ± 0.35%", "96.99 ± 0.32%"),
    ("57.27 ± 1.27% 的 Top-1 与 74.39 ± 0.96% 的 Top-4", "56.49 ± 3.19% 的 Top-1 与 73.27 ± 2.43% 的 Top-4"),
    ("Top-1 达到 34.10 ± 0.77%，Top-4 达 49.71 ± 0.70%，严格门控通过 96.91 ± 0.35%",
     "Top-1 达到 34.46 ± 1.87%，Top-4 达 50.94 ± 1.57%，严格门控通过 96.99 ± 0.32%"),
    ("系统达到 57.27% 的 Top-1", "系统达到 56.49% 的 Top-1"),
    ("它达到 33.78%", "它达到 34.00%"),
    ("42.00%。", "44.00%。"),
    ("oMe200 为 12.33%，Fukuyama120 为 3.33%", "oMe200 为 13.00%，Fukuyama120 为 4.17%"),
    ("全集合的种子间标准差很小（918 个反应上 0.77 个百分点），但在人工精标集上更大（2.14 个百分点）",
     "全集合的种子间标准差为 1.87 个百分点，在人工精标集上更大（4.37 个百分点）"),
    ("让 96.91% 的 Top-1 输出保持合规", "让 96.99% 的 Top-1 输出保持合规"),
    ("候选池里已经有 49.71% 的题含正确答案", "候选池里已经有 50.94% 的题含正确答案"),
    ("15.6 个百分点的 Top-4 到 Top-1 缺口", "16.5 个百分点的 Top-4 到 Top-1 缺口"),
    ('"34.10%（N = 918，密封）"', '"34.46%（N = 918，密封）"'),
    ('["R10", "+ 宏观 Transformer 与校准融合", "34.10 ± 0.77", "49.71 ± 0.70", "96.91 ± 0.35"]',
     '["R10", "+ 宏观 Transformer 与校准融合", "34.46 ± 1.87", "50.94 ± 1.57", "96.99 ± 0.32"]'),
    ('["A  Blind300", "298", "57.27 ± 1.27", "74.39 ± 0.96", "97.65 ± 0.34"]',
     '["A  Blind300", "298", "56.49 ± 3.19", "73.27 ± 2.43", "97.88 ± 0.20"]'),
    ('["B  Human150", "150", "33.78 ± 2.14", "63.33 ± 2.67", "98.00 ± 0.00"]',
     '["B  Human150", "150", "34.00 ± 4.37", "61.33 ± 3.46", "98.22 ± 0.77"]'),
    ('["C  Fukuyama120", "120", "3.33 ± 0.00", "8.33 ± 0.00", "93.89 ± 1.27"]',
     '["C  Fukuyama120", "120", "4.17 ± 0.00", "9.17 ± 0.00", "96.11 ± 0.96"]'),
    ('["D  oMe200", "200", "12.33 ± 0.76", "22.00 ± 0.50", "96.17 ± 0.29"]',
     '["D  oMe200", "200", "13.00 ± 0.00", "28.00 ± 0.00", "95.33 ± 0.29"]'),
    ('["E  SynEPD150", "150", "42.00 ± 0.67", "57.11 ± 0.77", "97.78 ± 0.39"]',
     '["E  SynEPD150", "150", "44.00 ± 1.33", "60.22 ± 1.39", "96.89 ± 0.38"]'),
    ('["合计", "918", "34.10 ± 0.77", "49.71 ± 0.70", "96.91 ± 0.35"]',
     '["合计", "918", "34.46 ± 1.87", "50.94 ± 1.57", "96.99 ± 0.32"]'),
]

ZH_WORDING = [
    ("我们不主张这个次序在收敛之后仍然成立。",
     "这个次序本身没有在后续训练中延续：把同一模型从 16,500 步延到 37,354 步（2.27 到 5.10 个 epoch），"
     "验证损失再降 9.5%（0.0913 到 0.0826），但整体 Top-1 只动了 0.36 个百分点，落在 1.87 个百分点的"
     "重复标准差之内。过了大约两个 epoch，主导误差项从生成转移到排序。"),
]


def apply(path: Path, subs: list, wording: list, tag: str) -> None:
    s = path.read_text(encoding="utf-8")
    ok = skip = 0
    for old, new in subs + wording:
        if old in s:
            s = s.replace(old, new)
            ok += 1
        else:
            skip += 1
            print(f"  [{tag}] no match: {old[:60]}...")
    path.write_text(s, encoding="utf-8")
    print(f"[{tag}] applied {ok}, unmatched {skip}")


apply(ROOT / "scripts" / "manuscript_nature.py", EN_SUBS, EN_WORDING, "en")
apply(ROOT / "scripts" / "manuscript_nature_zh.py", ZH_SUBS, ZH_WORDING, "zh")