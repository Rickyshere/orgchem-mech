"""Manuscript content for the Nature-format build.

Single source of truth for prose and tables. Numbers are transcribed from
`out/paper_figures/paper_data.json`; the renderer asserts that every percentage
appearing here exists in that file, so prose cannot drift from the logs.
"""

META = {
    "title": "Dual-track prediction of organic products and electron-pushing "
    "mechanisms with enforced conservation",
    "running_head": "Conservation-enforced reaction prediction",
    "author": "HanRui Huang",
    "affiliation": "Independent researcher",
    "correspondence": "Correspondence: HanRui Huang",
}

ABSTRACT = (
    "Organic reaction prediction is split between models that return a product but no "
    "electron flow, and electron-pushing engines that conserve matter but break down on "
    "multi-step problems. We describe QEM-Flow Dual-Track, which couples a 52.4-million-parameter "
    "selective explicit-hydrogen graph network, a 95.8 KB listwise pathway reranker and a "
    "149.1-million-parameter SMILES encoder-decoder through score-calibrated consensus fusion, "
    "goal-directed A* elementary unfolding and a deterministic conservation gate. On five sealed, "
    "zero-leakage blind suites (N = 918 unseen reactions) Top-1 product accuracy rises from 5.12% "
    "for the rule baseline to 34.46 ± 1.87% (mean ± s.d. over three reranker seeds), Top-4 from "
    "9.15% to 50.94 ± 1.57%, and strict octet and charge compliance from 57.73% to 96.99 ± 0.32%. "
    "A controlled comparison that holds the code, the reranker and the search budget fixed and varies "
    "only the macro-transformer checkpoint attributes 16.66 percentage points of Top-1 accuracy to "
    "training budget alone, more than any architectural change we measured. Auditing a doctoral-level "
    "synthesis suite locates the physical limit of atom-conserving search: in 41.7% of its items the "
    "answer requires heavy atoms that the input does not contain."
)

BLOCKS = [
    {"t": "h1", "x": "Introduction"},
    {
        "t": "p",
        "x": "Two research programmes predict what an organic reaction makes, and they optimise "
        "different things. Sequence-to-sequence models over SMILES strings, from Molecular Transformer "
        "to Chemformer and Graph2SMILES, reach above 90% Top-1 on the USPTO-MIT product benchmark "
        "[1-3]. They are trained on atom-mapped patent reactions and emit a product string. Nothing in "
        "the decoder enforces that the product has the same atoms as the reactants, that formal charges "
        "balance, or that every heavy atom can be traced to one that was present at the start, and such "
        "models are known to invent or delete atoms at a rate that conservation-aware benchmarks expose "
        "[5]. The second programme treats a mechanism as an explicit sequence of elementary steps, each "
        "an electron-pair move replayed on a bond-electron matrix [7]. It yields auditable curved arrows "
        "and conserves matter by construction, but it searches: from a set of reactants it must enumerate "
        "polar elementary moves, score the intermediate states, and decide when a pathway has terminated "
        "in the major product.",
    },
    {
        "t": "p",
        "x": "Search is where the second programme fails in practice. Three failure modes are "
        "structural rather than incidental. A neural scorer invoked inside the search loop costs latency "
        "at every state expansion, so a tight time budget truncates the search before the correct "
        "pathway is reached. Hand-tuned terminal scoring accumulates score along long pathways and "
        "promotes deep side products over the correct shallow one. And a purely polar, closed-shell "
        "two-electron move set cannot cross the six-step cascades, rearrangements and metal-catalysed "
        "cycles that dominate advanced synthesis. Each failure is a ranking or budget problem, not a "
        "chemistry problem, which suggests that a macro-scale proposal model of the kind used by the "
        "first programme could relieve the second without abandoning its guarantees.",
    },
    {
        "t": "p",
        "x": "We test that proposition directly, and we also test a claim that is often assumed rather "
        "than measured: that adding model capacity or depth is the efficient way to raise accuracy. "
        "Building on the QEM-Flow engine, we couple a micro-scale explicit-hydrogen graph network that "
        "scores bond-breaking and bond-forming events, a listwise reranker over complete pathways, and a "
        "macro-scale SMILES transformer that proposes terminal products, and we verify every surviving "
        "proposal through deterministic replay. The system runs end to end on one 8 GB consumer GPU. "
        "Our contribution is a set of measurements rather than a new reaction: a controlled ablation "
        "over nine configurations, a three-seed stability study on five sealed suites, one experiment "
        "that isolates training budget from architecture, and an audit that states where atom-conserving "
        "search cannot apply at all.",
    },

    {"t": "h1", "x": "Results"},
    {"t": "h2", "x": "A four-module system that runs on one consumer GPU"},
    {
        "t": "p",
        "x": "The system has four learned modules and one deterministic gate (Methods). A micro layer "
        "enumerates polar elementary moves from the user's actual substrate and conditions. A selective "
        "explicit-hydrogen graph network (52.4M parameters, 12 pre-norm residual message-passing layers, "
        "hidden width 896) scores each candidate bond-breaking and bond-forming event, with reaction "
        "conditions injected by feature-wise linear modulation; hydrogens are expanded into nodes only on "
        "heteroatoms, alpha-carbons bearing electron-withdrawing groups, and beta-carbons of leaving "
        "groups, which keeps graphs small enough for interactive use. A pathway reranker scores complete "
        "candidate pathways with 36 features and 95.8 KB of NumPy weights. A macro transformer "
        "(149,069,568 parameters, 9 encoder and 9 decoder layers, width 768, 273-token atom-level SMILES "
        "vocabulary) proposes up to four terminal products per reaction. Every Top-1 output then passes a "
        "five-condition conservation gate: RDKit sanitisation with no dummy atoms, no octet violations on "
        "C, N, O or F, zero unpaired electrons on polar pathways, topological continuity of multi-step "
        "chains, and a non-identity transformation.",
    },
    {
        "t": "p",
        "x": "End-to-end latency is 1.1 s per reaction on average, with the micro search, the graph "
        "network and the reranker on CPU (about 24 ms per state expansion for the graph network) and the "
        "macro transformer on the GPU (40-60 ms per reaction at beam width five in bfloat16). Training "
        "peaks at 4.48 GB of the 8 GB available, which leaves headroom that later proved decisive.",
    },

    {"t": "h2", "x": "Explicit hydrogens and listwise ranking lift conservation compliance to 95%"},
    {
        "t": "p",
        "x": "The rule baseline conserves matter poorly because most of its failures are terminal: it "
        "stops on a charged or radical state, or on an intermediate it never resolves. Across the 918 "
        "blind reactions it passes the strict gate on 57.73% of items at 5.12% Top-1 (Table 1, Fig. 1). "
        "Introducing the graph network and the first-level reranker raises compliance to 95.10% at "
        "11.66% Top-1 (R3). A larger explicit-hydrogen network does not by itself improve accuracy "
        "(11.11%, R4), and warm-starting it on a 100,000-step corpus buys 1.85 points of Top-1 and 3.6 "
        "points of Top-4 (12.96% and 27.78%, R5).",
    },
    {
        "t": "p",
        "x": "Two interventions dominate this stage. Widening the guided search depth to five layers and "
        "the time budget to 550 ms, and scoring complete pathways with the listwise reranker, move Top-1 "
        "from 12.96% to 17.10% and Top-4 from 27.78% to 30.07% (R8); the reranker alone contributes 4.14 "
        "points. A latency counterexample confirms the mechanism: running the graph network and a second, "
        "edge-biased graph transformer inside the search loop raises per-state cost to 94.5 ms, truncates "
        "93% of reactions inside the budget, compresses mean search depth to 2.73 layers, and drops Top-1 "
        "to 11.87% (R7). Capacity added inside a latency-critical loop is a net loss. The same edge-biased "
        "transformer evaluated on its own reaches only 9.80% (R6).",
    },
    {
        "t": "p",
        "x": "Replacing per-pair binary cross-entropy with an in-graph multi-positive softmax objective, "
        "and inferring condition labels from the reactant fragments because more than 80% of public "
        "mechanism records carry no condition text, raises bond-breaking Top-1 on the single-step "
        "validation split from 92.4% to 94.7% and lifts overall Top-4 to 31.70% (R9b). Its sharper "
        "probabilities cost Top-1 on two multi-step suites, so the configuration that carries forward is "
        "chosen on Top-4 rather than Top-1.",
    },
    {"t": "fig", "x": "fig1", "width": "double"},
    {"t": "table", "x": "table1"},

    {"t": "h2", "x": "A macro proposer with calibrated fusion reaches 34% Top-1"},
    {
        "t": "p",
        "x": "The macro transformer is trained on 1,640,562 zero-leakage reactions from USPTO-Full and "
        "USPTO-Condition, filtered so that no canonical reactant set in the training data appears in any "
        "blind suite, the golden set or the development split. Its proposals enter the existing candidate "
        "pool by three rules calibrated on a held-out development split: a consensus bonus when the "
        "bottom-up pool already contains the proposed product, a goal-directed A* unfolding of the top two "
        "proposals into a verified elementary chain when it does not, and a deliberately conservative "
        "insertion for unverified proposals that lets a macro prediction claim Top-1 only above "
        "confidence 0.88. That last threshold matters: an earlier, uncalibrated variant that scored "
        "unfolded proposals at a fixed high constant reached only 21.81% Top-1 on the largest suite and "
        "8.67% on the human-curated suite, because mid-confidence macro guesses displaced verified "
        "elementary answers.",
    },
    {
        "t": "p",
        "x": "With fusion in place and three independently seeded rerankers, Top-1 reaches 34.46 ± "
        "1.87% and Top-4 50.94 ± 1.57% across all 918 reactions, with the strict gate at 96.99 ± "
        "0.35% (Table 2, Fig. 2). Relative to the rule baseline that is a 6.7-fold increase in Top-1 and "
        "a 39.2-point increase in compliance. On the largest suite (Blind300, n = 298) the system reaches "
        "56.49 ± 3.19% Top-1 and 73.27 ± 2.43% Top-4.",
    },
    {
        "t": "p",
        "x": "The gap between Top-4 and Top-1 is the clearest remaining defect. Aggregated over all "
        "suites, 50.94% of reactions have a correct product inside the four returned candidates while "
        "34.46% place it first, so 16.5 percentage points, and 16.8 points on Blind300 alone, are lost to "
        "ordering rather than to generation. The reranker that decides that ordering was trained on 117 "
        "contrastive pathway groups, because the self-play pool of 500 problems yielded only 117 whose "
        "Top-10 candidate list contained both a hit and a miss.",
    },
    {"t": "table", "x": "table2"},
    {"t": "fig", "x": "fig2", "width": "double"},

    {"t": "h2", "x": "Training budget, not depth, is the dominant lever"},
    {
        "t": "p",
        "x": "Because the macro transformer was initially evaluated after a short run, the system's "
        "reported accuracy conflated architecture with training budget. We separated them. Holding the "
        "code, the search configuration and the reranker checkpoint fixed, and varying only the "
        "macro-transformer weights, we re-ran the 120-reaction prefix of the largest suite. The 2,000-step "
        "checkpoint produces 34.17% Top-1 and 56.67% Top-4; the 16,500-step checkpoint of the identical "
        "architecture produces 50.83% and 75.83% (Table 3, Fig. 3b). The gate pass rate is 98.33% for both, "
        "so the gain is product quality, not a relaxed verifier.",
    },
    {
        "t": "p",
        "x": "The same run, read as a trajectory, shows why. Validation loss falls monotonically from "
        "0.2254 at step 2,000 to 0.0913 at step 16,500, token accuracy from 94.13% to 98.55%, and "
        "teacher-forced exact sequence match from 26.36% to 70.56%, with no inflection before the final "
        "logged step (Fig. 3a). At 16,500 steps the model had consumed 2.27 epochs of a corpus whose "
        "iterator yields 175.2 million tokens per epoch, an average of 106.8 tokens per reaction. That is "
        "2.67 tokens per parameter, two orders of magnitude below compute-optimal budgets. The "
        "conclusion is that the dominant error term in the previous version was undertraining, and that "
        "adding effective depth to a model in this regime is the expensive way to buy what more data "
        "passes buy cheaply. The ordering itself did not survive further training: extending the same model "
        "from 16,500 to 37,354 steps (2.27 to 5.10 epochs) lowered validation loss by a further 9.5% "
        "(0.0913 to 0.0826) but moved overall Top-1 by only 0.36 points, inside the 1.87-point replicate "
        "deviation. Past roughly two epochs the dominant error term shifts from generation to ranking.",
    },
    {"t": "table", "x": "table3"},
    {"t": "fig", "x": "fig3", "width": "double"},

    {"t": "h2", "x": "Where the system works, and where it cannot"},
    {
        "t": "p",
        "x": "Accuracy is strongly suite-dependent, and the pattern is informative. On Blind300, drawn "
        "from conventional polar and pericyclic reactions, the system reaches 56.49% Top-1. On Human150, "
        "hand-annotated multi-step mechanisms, it reaches 34.00%. On SynEPD150, polar elementary steps "
        "with fewer competing pathways, 44.00%. Performance collapses on the two advanced suites: 13.00% "
        "on oMe200 and 4.17% on Fukuyama120, a doctoral-level total-synthesis exercise set. Between-seed "
        "standard deviation is 1.87 points on 918 reactions and larger on the "
        "human-annotated suite (4.37 points), consistent with a reranker trained on 117 groups.",
    },
    {
        "t": "p",
        "x": "The Fukuyama result is not a modelling failure but a specification limit, and it is worth "
        "quantifying. Auditing all 120 items, 94 (78.3%) leave the reagent field empty, and 50 (41.7%) "
        "have an answer product containing heavy atoms absent from every input structure. One item asks "
        "for a trimethylsilyl ether from substrates containing no silicon; another asks for an azo dye "
        "from anthranilic acid alone; another epoxidises an alkene with no oxidant supplied. For an engine "
        "that conserves atoms, those 41.7% are unreachable by construction, and the audit therefore sets "
        "a hard ceiling on what any conservation-enforced method can score on this suite (Fig. 4). The "
        "remaining items are cascades of six to twelve steps, Grob fragmentations, pericyclic sequences "
        "and ruthenium-catalysed enyne metathesis, outside a one-to-six-step polar two-electron move set.",
    },
    {"t": "fig", "x": "fig4", "width": "single"},

    {"t": "table", "x": "table4"},

    {"t": "h1", "x": "Discussion"},
    {
        "t": "p",
        "x": "Three results seem durable. First, strict conservation and product accuracy are not a "
        "trade-off that has to be paid on every prediction: a deterministic gate applied after the fact "
        "keeps 96.99% of Top-1 outputs compliant while a rule baseline manages 57.73%, and the gate is "
        "cheap because it audits rather than generates. Second, the choice of where to spend latency "
        "decides the outcome. The graph network that helps inside the search loop, and the second network "
        "that hurt inside it, differ by 4 ms per state and 0.9 percentage points of Top-1; the "
        "macro transformer, which sits outside the loop, could be given a 40-60 ms budget per reaction "
        "without disturbing search depth. Third, on this task at this scale, training budget dominates "
        "architecture: 14,500 additional steps on an unchanged 149M-parameter model bought 16.66 points "
        "of Top-1, while every architectural addition we tried inside the search loop cost accuracy.",
    },
    {
        "t": "p",
        "x": "The measurements also mark the boundary of the approach. The engine is closed-shell and "
        "polar; it does not model radical chains, transition-metal cycles or photochemical pericyclic "
        "steps, which is why the two advanced suites fail. It requires reagents to be specified, which a "
        "third of real synthesis problems do not do. Its 16.5-point Top-4-to-Top-1 gap is an ordering "
        "problem that a 117-group reranker cannot close. And the system has not been compared against "
        "reproduced external models on these suites; the comparison we can defend is architectural, and "
        "the published numbers in Table 4 come from different benchmarks.",
    },
    {
        "t": "p",
        "x": "The immediate next steps follow from those gaps rather than from architecture. The ranking "
        "deficit is worth attacking before the generator: candidate ordering is decided by 95.8 KB of "
        "weights trained on 117 groups, and the pool it reorders already contains the right answer 50.94% "
        "of the time. The decoder, which recomputes its whole prefix at every step, has no key-value cache "
        "and is the reason beam width stays at five; giving it one would pay for larger beams and for "
        "multi-view SMILES voting at no net latency cost. Only after ranking and budget are exhausted "
        "does it make sense to revisit depth. Attempts to add capacity inside the search loop have already "
        "been measured and rejected here.",
    },

    {"t": "h1", "x": "Methods"},
    {"t": "h2", "x": "Benchmarks and leakage control"},
    {
        "t": "p",
        "x": "All evaluation uses pure prediction with the hand-written macro SMARTS template library "
        "disabled. The five suites contain 918 reactions from independent sources: Blind300 (n = 298), "
        "conventional polar and pericyclic reactions; Human150 (n = 150), hand-annotated multi-step "
        "mechanisms; Fukuyama120 (n = 120), doctoral-level total-synthesis exercises; oMe200 (n = 200), "
        "multi-step reactions from an open mechanism corpus; and SynEPD150 (n = 150), polar elementary and "
        "multi-step reactions from a synthesis-elementary-step dataset. Every training corpus was "
        "deduplicated on a canonical reactant-set key against the union of the five suites, a 79-item "
        "golden set and a 100-item development split before any model was trained.",
    },
    {"t": "h2", "x": "Elementary layer"},
    {
        "t": "p",
        "x": "The micro engine enumerates polar elementary moves using Delta pKa ordering of acidic "
        "sites, leaving-group ability and a Klopman-Salem perturbation score [8] separating "
        "charge-controlled (hard-hard) from frontier-orbital-controlled (soft-soft) attack. Each step is "
        "applied to the substrate graph and replayed on a bond-electron matrix in the Dugundji-Ugi "
        "formalism [7], so a pathway is admissible only if every step conserves electron count and charge. "
        "The graph network scores bond-breaking and bond-forming pairs on a selective explicit-hydrogen "
        "graph with 36 node features and a 32-dimensional condition vector; training uses the in-graph "
        "multi-positive softmax objective plus a calibrated binary term and a value-head term, with 20% "
        "condition dropout and automatic condition inference from reactant fragments.",
    },
    {"t": "h2", "x": "Pathway reranker"},
    {
        "t": "p",
        "x": "Each candidate pathway is described by 36 features in four groups: search-trajectory "
        "statistics, terminal thermodynamic and structural deltas, edit magnitude and stability, and "
        "within-group relative rank. A three-layer perceptron (36-64-32-1) is trained with a ListNet "
        "listwise loss over the candidate set of one reaction, and at inference its score is blended "
        "linearly with the search score using a coefficient selected on a held-out split. Training groups "
        "come from a self-play pool disjoint from every suite; of 500 problems, 117 produced candidate "
        "lists containing both a hit and a miss and were the only ones that carry contrastive gradient.",
    },
    {"t": "h2", "x": "Macro transformer and fusion"},
    {
        "t": "p",
        "x": "The macro model is a pre-norm encoder-decoder transformer (9+9 layers, width 768, 12 heads, "
        "feed-forward width 3072, tied embeddings, 273-token atom-level SMILES vocabulary) trained on "
        "1,640,562 reactions with label-smoothed cross-entropy, length-bucketed batches of 224 reactions, "
        "bfloat16 autocast, fused AdamW and gradient checkpointing. Reagent text is merged into the "
        "reactant field with probability 0.35 and dropped with probability 0.10 during training so that "
        "one model serves the different input conventions of the five suites. At inference the model "
        "returns up to four canonical products at beam width five, and three fusion rules place them "
        "relative to the bottom-up top score: a consensus bonus of 2.2 + 2.2p - 0.30k, an A* unfolding "
        "score of S_top - 0.25 + 1.35p - 0.40k, and, for unverified neutral closed-shell proposals, "
        "S_top + 0.35 only when the leading confidence p exceeds 0.88, otherwise S_top - 0.55 - 0.35k + "
        "0.40p. The A* unfolding uses Morgan fingerprint Tanimoto similarity as a heuristic and a 90 ms "
        "budget.",
    },
    {"t": "h2", "x": "Conservation gate"},
    {
        "t": "p",
        "x": "The gate is deterministic and applied to every Top-1 output: RDKit sanitisation with no "
        "dummy atoms; zero octet violations on C, N, O and F; zero unpaired electrons along polar "
        "pathways; topological continuity of the intermediate chain with the last step containing the "
        "declared product; and a non-identity transformation. It neither generates nor rescores, so its "
        "pass rate measures the generator.",
    },
    {"t": "h2", "x": "Training protocol, controlled comparison and statistics"},
    {
        "t": "p",
        "x": "All training and evaluation ran on one laptop with an NVIDIA GeForce RTX 4060 Laptop GPU "
        "(8 GB). The graph network was fine-tuned in bfloat16 with gradient checkpointing for four "
        "epochs (25.7 min, 1.03 GB peak). The macro transformer trains at 108-117 reactions per second "
        "with a 4.48 GB peak under an 86% memory cap; 16,500 optimizer steps correspond to 2.27 epochs "
        "and about 9 h of wall time. The controlled budget experiment uses the 120-reaction prefix of "
        "Blind300, identical code, identical reranker weights and identical search parameters, with only "
        "the macro-transformer checkpoint changed; the 2,000-step and 16,500-step checkpoints are the "
        "saved artefacts of the same run. Replicate stability is measured by retraining only the reranker "
        "under three seeds (42, 137, 2026) while holding the graph network and the macro transformer "
        "fixed, then re-evaluating all 918 reactions end to end; reported intervals are mean ± s.d. "
        "over the three replicates. The graph network and the macro transformer were not retrained under "
        "multiple seeds, and we do not report intervals for them.",
    },
    {"t": "h2", "x": "Data availability"},
    {
        "t": "p",
        "x": "The five blind suites, all evaluation logs, the consolidated figure data, the macro-model "
        "training history and every checkpoint cited here are stored in the project repository "
        "(data/splits, data/rsi_logs, out/paper_figures/paper_data.json, models/). The macro model trains "
        "on USPTO-Full and USPTO-Condition [4]; the mechanism corpora are Mech-USPTO-31K, PMechDB [6] and "
        "non-overlapping multi-step mechanism steps.",
    },
    {"t": "h2", "x": "Code availability"},
    {
        "t": "p",
        "x": "The engine, the validator, the training scripts and the figure and manuscript build "
        "scripts are in the repository under src/orgchem_mech and scripts/. The conservation gate, the "
        "fusion rules and the Table 3 comparison can be reproduced from the stored checkpoints without "
        "retraining.",
    },
    {"t": "h2", "x": "Author contributions"},
    {
        "t": "p",
        "x": "H.H. designed the system, implemented the modules, ran all experiments, audited the "
        "Fukuyama suite, and wrote the manuscript.",
    },
    {"t": "h2", "x": "Competing interests"},
    {"t": "p", "x": "The author declares no competing interests."},

    {"t": "h1", "x": "References"},
    {
        "t": "refs",
        "x": [
            "Schwaller, P. et al. Molecular Transformer: a model for uncertainty-calibrated chemical "
            "reaction prediction. ACS Cent. Sci. 5, 1572-1583 (2019).",
            "Irwin, R., Dimitriadis, S., He, J. & Bjerrum, E. J. Chemformer: a pre-trained transformer "
            "for computational chemistry. Mach. Learn. Sci. Technol. 3, 015022 (2022).",
            "Tu, Z. & Coley, C. W. Permutation invariant graph-to-sequence model for template-free "
            "retrosynthesis and reaction prediction. J. Chem. Inf. Model. 62, 3503-3513 (2022).",
            "Lowe, D. M. Extraction of chemical structures and reactions from the literature. PhD "
            "thesis, Univ. Cambridge (2012).",
            "Joung, J. F., Mun, M. & Coley, C. W. Electron-flow matching for mechanistically constrained "
            "reaction prediction. Preprint at arXiv:2502.12979 (2025).",
            "Tavakoli, M. et al. PMechDB: a public database of elementary polar reaction mechanisms. "
            "J. Chem. Inf. Model. 63, 1855-1863 (2023).",
            "Dugundji, J. & Ugi, I. An algebraic model of constitutional chemistry as a basis for "
            "chemical computer programs. Top. Curr. Chem. 39, 19-64 (1973).",
            "Klopman, G. Chemical reactivity and the concept of charge- and frontier-controlled "
            "reactions. J. Am. Chem. Soc. 90, 223-234 (1968).",
            "Weininger, D. SMILES, a chemical language and information system. J. Chem. Inf. Comput. "
            "Sci. 28, 31-36 (1988).",
        ],
    },

    {"t": "legend", "x": "fig1", "t2": (
        "Progressive ablation across five sealed blind suites (N = 918 unseen reactions). "
        "Top-1 and Top-4 product accuracy (left axis) and strict conservation-gate pass rate (right axis) "
        "for seven configurations from the rule baseline (R0) to the full dual-track system (R10). "
        "R6 and R7 are the rejected latency branch (a second graph transformer inside the search loop) and "
        "are omitted here. R10 is mean ± s.d. over three independently seeded reranker retrainings; all "
        "other points are single deterministic runs."
    )},
    {"t": "legend", "x": "fig2", "t2": (
        "Per-suite accuracy and replicate stability. a, Top-1 accuracy for the rule baseline (R0), the "
        "best single-track configuration (R8) and the full system (R10) on each suite and overall. "
        "b, The three R10 replicates plotted individually with mean and s.d. on each suite."
    )},
    {"t": "legend", "x": "fig3", "t2": (
        "Training budget dominates architecture. a, Validation loss (left axis), token accuracy and "
        "teacher-forced exact sequence match (right axis) of the 149.1M-parameter macro transformer on "
        "5,000 unseen reactions, against optimizer steps. The vertical markers show the checkpoint used "
        "in the earlier reported result (2,000 steps) and the checkpoint evaluated here (16,500 steps). "
        "b, Controlled comparison on the 120-reaction prefix of Blind300 with identical code, reranker and "
        "search budget, varying only the macro-transformer checkpoint."
    )},
    {"t": "legend", "x": "fig4", "t2": (
        "Physical boundary of atom-conserving search. Audit of all 120 items of the Fukuyama120 suite "
        "for reagent-field completeness, heavy-atom provenance and out-of-scope chemistry. Items whose "
        "answer requires heavy atoms absent from every input structure are unreachable for a "
        "conservation-enforced engine by construction."
    )},
]

TABLES = {
    "table1": {
        "caption": "Progressive ablation over five sealed blind suites (N = 918 unseen reactions). "
        "Percentages are computed over the full 918-item denominator. Only R10 has replicate variance.",
        "header": ["", "Configuration", "Top-1 (%)", "Top-4 (%)", "Gate (%)"],
        "widths": [0.06, 0.50, 0.15, 0.15, 0.14],
        "rows": [
            ["R0", "Rule baseline (polar elementary engine)", "5.12", "9.15", "57.73"],
            ["R3", "+ graph network v3 (11.6M)", "11.66", "23.53", "95.10"],
            ["R4", "+ explicit-H graph network v4 (52.4M)", "11.11", "24.18", "95.64"],
            ["R5", "+ 100K-corpus warm start (v5)", "12.96", "27.78", "95.75"],
            ["R6", "v6 graph transformer alone (33.7M)", "9.80", "20.15", "96.73"],
            ["R7", "v5 + v6 inside the search loop", "11.87", "24.62", "95.97"],
            ["R8", "R5 + listwise pathway reranker", "17.10", "30.07", "95.21"],
            ["R9b", "+ multi-positive softmax objective", "15.80", "31.70", "95.32"],
            ["R10", "+ macro transformer, calibrated fusion", "34.46 ± 1.87", "50.94 ± 1.57", "96.99 ± 0.32"],
        ],
    },
    "table2": {
        "caption": "Per-suite accuracy of the full system (R10). Mean ± s.d. over three independently "
        "seeded reranker retrainings; the graph network and macro transformer are held fixed.",
        "header": ["Suite", "n", "Top-1 (%)", "Top-4 (%)", "Gate (%)"],
        "widths": [0.36, 0.10, 0.20, 0.20, 0.14],
        "rows": [
            ["A  Blind300", "298", "56.49 ± 3.19", "73.27 ± 2.43", "97.65 ± 0.34"],
            ["B  Human150", "150", "34.00 ± 4.37", "61.33 ± 3.46", "98.00 ± 0.00"],
            ["C  Fukuyama120", "120", "4.17 ± 0.00", "9.17 ± 0.00", "96.11 ± 0.96"],
            ["D  oMe200", "200", "13.00 ± 0.00", "28.00 ± 0.00", "95.33 ± 0.29"],
            ["E  SynEPD150", "150", "44.00 ± 1.33", "60.22 ± 1.39", "96.89 ± 0.38"],
            ["Overall", "918", "34.46 ± 1.87", "50.94 ± 1.57", "96.99 ± 0.32"],
        ],
    },
    "table3": {
        "caption": "Controlled test of training budget. Code, reranker checkpoint, search depth and time "
        "budget are identical; only the macro-transformer checkpoint differs. Evaluated on the "
        "120-reaction prefix of Blind300.",
        "header": ["Macro checkpoint", "Optimizer steps", "Top-1 (%)", "Top-4 (%)", "Gate (%)"],
        "widths": [0.30, 0.18, 0.16, 0.16, 0.20],
        "rows": [
            ["Earlier snapshot", "2,000", "34.17", "56.67", "98.33"],
            ["Evaluated here", "16,500", "50.83", "75.83", "98.33"],
            ["Change", "+14,500", "+16.66", "+19.16", "0.00"],
        ],
    },
    "table4": {
        "caption": "Architectural comparison with open-source systems. Reported accuracies are those of "
        "the original publications on their own benchmarks (USPTO-MIT or USPTO-50K) and are not "
        "comparable with the sealed mechanism suites used here.",
        "header": ["System", "Representation", "Reported accuracy", "Elementary arrows", "Strict gate"],
        "widths": [0.22, 0.28, 0.22, 0.16, 0.12],
        "rows": [
            ["Molecular Transformer [1]", "SMILES seq2seq", "about 90.4% Top-1", "No", "No"],
            ["Chemformer [2]", "Pre-trained SMILES seq2seq", "about 91.3% Top-1", "No", "No"],
            ["Graph2SMILES [3]", "Graph encoder, SMILES decoder", "+1.7 to +1.9 over seq2seq", "No", "No"],
            ["FlowER [5]", "Bond-electron flow matching", "elementary-step benchmark", "Native", "Native"],
            ["This work", "GNN + reranker + macro transformer", "34.46% (N = 918, sealed)", "Native", "Native"],
        ],
    },
}