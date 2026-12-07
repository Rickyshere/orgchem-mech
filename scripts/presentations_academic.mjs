import path from "node:path";
import fs from "node:fs/promises";

const C = {
  bg: "#FAF8F4",
  white: "#FFFFFF",
  ink: "#152033",
  muted: "#53627A",
  teal: "#0F766E",
  terra: "#C2410C",
  hair: "#DCE2EC",
  dark: "#101A2B",
  dark2: "#172540",
  mint: "#ECFDF8",
  peach: "#FFF3EC",
};
const font = "Microsoft YaHei";

function box(slide, text, x, y, w, h, style = {}) {
  const sh = slide.shapes.add({
    geometry: "textbox",
    name: style.name || `txt-${x}-${y}`,
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  sh.text = text;
  sh.text.style = {
    fontFamily: style.fontFamily || font,
    fontSize: style.fontSize || "18pt",
    color: style.color || C.ink,
    bold: !!style.bold,
    italic: !!style.italic,
    align: style.align || "left",
    verticalAlign: style.verticalAlign || "middle",
  };
  sh.text.insets = 0;
  return sh;
}

function rect(slide, x, y, w, h, fill, radius = 0, line = C.hair) {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    borderRadius: radius || undefined,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: { style: "solid", fill: line, width: 1 },
  });
}

function header(slide, kicker, heading, subtitle, page, dark = false) {
  box(slide, kicker, 56, 30, 1168, 22, {
    fontSize: "10.5pt",
    bold: true,
    color: dark ? "#7DD3FC" : C.teal,
  });
  box(slide, heading, 56, 56, 1168, 42, {
    fontSize: "24pt",
    bold: true,
    color: dark ? C.white : C.ink,
  });
  if (subtitle) {
    box(slide, subtitle, 56, 102, 1168, 24, {
      fontSize: "12.5pt",
      color: dark ? "#B8C4D8" : C.muted,
    });
  }
  box(slide, "QEM-FLOW DUAL-TRACK · ORGCHEM-MECH", 56, 684, 720, 18, {
    fontSize: "9pt",
    color: dark ? "#93A3BE" : C.muted,
  });
  box(slide, String(page).padStart(2, "0"), 1170, 684, 54, 18, {
    fontSize: "9pt",
    color: dark ? "#93A3BE" : C.muted,
    align: "right",
  });
}

function card(slide, x, y, w, h, fill = C.white, accent = null, border = null) {
  const bColor = border || (fill === C.dark || fill === C.dark2 ? fill : C.hair);
  rect(slide, x, y, w, h, fill, 10, bColor);
  if (accent) rect(slide, x, y, w, 5, accent, 2, accent);
}

function notes(slide, cue, source = "Internal benchmark protocol · 2026") {
  slide.speakerNotes.text = ["Notes", cue, "", "Sources", source];
}

function precisionGrid(slide, x, y, cols, rows, widths, rowH = 84) {
  const hh = 46;
  let xx = x;
  widths.forEach((w, i) => {
    rect(slide, xx, y, w, hh, C.dark, 0, C.dark);
    box(slide, cols[i], xx + 14, y + 10, w - 28, 26, {
      fontSize: "12pt",
      bold: true,
      color: C.white,
    });
    xx += w;
  });
  rows.forEach((r, ri) => {
    xx = x;
    const isLast = ri === rows.length - 1;
    r.forEach((v, i) => {
      const fill = isLast ? C.mint : ri % 2 ? C.white : C.bg;
      rect(slide, xx, y + hh + ri * rowH, widths[i], rowH, fill, 0, C.hair);
      box(slide, v, xx + 14, y + hh + ri * rowH + 10, widths[i] - 28, rowH - 20, {
        fontSize: "12pt",
        bold: isLast && i === 0,
        color: isLast && i === 0 ? C.teal : C.ink,
      });
      xx += widths[i];
    });
  });
}

export async function buildAcademicDeck(Presentation, { figDir, visualDir, coverDir }) {
  const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // Slide 1: Cover
  let s = p.slides.add();
  s.background.fill = C.dark;
  await s.images.add({
    blob: (await fs.readFile(path.join(coverDir, "cover_academic.png"))).buffer,
    contentType: "image/png",
    alt: "Academic cover",
    fit: "cover",
    position: { left: 0, top: 0, width: 1280, height: 720 },
  });
  box(s, "QEM-FLOW DUAL-TRACK · ORGCHEM-MECH", 64, 96, 560, 24, {
    name: "kicker",
    fontSize: "11.5pt",
    bold: true,
    color: "#5EEAD4",
  });
  box(s, "面向电子守恒的\n有机反应机理与产物双轨预测", 64, 152, 560, 148, {
    name: "Title",
    fontSize: "30pt",
    bold: true,
    color: C.white,
  });
  box(s, "显式活性氢图神经网络、路径级排序与目标导向 ΔBE 展开", 64, 336, 540, 52, {
    name: "Subtitle",
    fontSize: "15pt",
    color: "#C4D0E3",
  });
  rect(s, 64, 412, 112, 5, C.terra, 0, C.terra);
  box(s, "学术报告版 · Methods & Sealed Blind Evaluation · 2026", 64, 446, 560, 28, {
    name: "audience",
    fontSize: "12pt",
    color: "#9FB0C9",
  });
  notes(s, "Frame the problem as a coupled accuracy and electronic-conservation evaluation.", "out/paper/QEM_Flow_Dual_Track_Paper.md, Abstract");

  // Slide 2: Research Question
  s = p.slides.add();
  s.background.fill = C.bg;
  header(
    s,
    "1 · RESEARCH QUESTION",
    "反应产物预测与电子流机理解释的长期分裂",
    "两类范式长期各自解决一半问题：要么缺可审计过程，要么受限于搜索预算与排序。",
    2
  );
  precisionGrid(
    s,
    56,
    158,
    ["范式路线", "代表方法与核心输入", "优势能力", "关键结构性缺口"],
    [
      [
        "Sequence Translation\n宏观序列翻译",
        "Molecular Transformer · Chemformer\n端到端 SMILES/Graph 映射",
        "全局长程映射强、覆盖复杂骨架变换",
        "不输出基元弯箭头电子流，解码阶段不强制质量/电荷守恒",
      ],
      [
        "Elementary Search\n自底向上基元搜索",
        "FlowER · L2 Polar Search\n显式极性反应步逐步展开",
        "每步电子转移可追溯，物理边界可形式化审计",
        "受限于单卡搜索宽度、深度与终态错排问题",
      ],
      [
        "QEM-Flow Dual-Track\n双轨融合架构（本文）",
        "L4b + L4c + L5/RC + L6 + MechGate\n8 GB 单卡可训可推 · 零泄漏隔离",
        "宏观产物提案与微观守恒展开互补，统一经守恒门验收",
        "需通过分阶段 ΔBE 展开与就地 MechGate 杜绝旁路风险",
      ],
    ],
    [225, 340, 285, 318],
    88
  );
  card(s, 56, 514, 1168, 92, C.white, null, C.hair);
  rect(s, 56, 514, 7, 92, C.teal, 0, C.teal);
  box(s, "核心科学命题：能否在不引入大模型高显存负担的前提下，让高召回宏观预测严格还原为可审计的基元电子流链？", 88, 534, 1100, 52, {
    fontSize: "14pt",
    bold: true,
    color: C.ink,
  });
  notes(s, "Contrast sequence-level and elementary-search paradigms before introducing the dual-track design.", "out/paper/QEM_Flow_Dual_Track_Paper.md, sections 1-2");

  // Slide 3: Architecture
  s = p.slides.add();
  s.background.fill = C.white;
  header(
    s,
    "2 · ARCHITECTURE",
    "双轨协同架构：Target Proposers 必须经 ΔBE A* 与 MechGate 验收",
    "微观电子流排序轨与宏观目标提案轨分离生成，经分阶段 ΔBE A* 与 L6 校准后汇入守恒门。",
    3
  );
  card(s, 56, 152, 330, 212, C.mint, C.teal, "#B6E7DA");
  box(s, "MICRO TRACK · 微观电子流轨", 80, 174, 282, 24, { fontSize: "12pt", bold: true, color: C.teal });
  box(s, "L2  极性基元动作引擎\nL4b 52.41M 显式活性氢 GNN + FiLM\nL4c 95.8 KB ListNet 路径级重排", 80, 214, 282, 122, {
    fontSize: "13.5pt",
    color: C.ink,
  });

  card(s, 56, 392, 330, 218, C.peach, C.terra, "#F6CBB8");
  box(s, "MACRO PROPOSERS · 宏观提案轨", 80, 414, 282, 24, { fontSize: "12pt", bold: true, color: C.terra });
  box(s, "L5 149.07M Transformer · Fukuyama RC\nTier-1 Templates (is_macro_only=True)\n须经分阶段 ΔBE A* 展开还原基元链", 80, 456, 282, 130, {
    fontSize: "13pt",
    color: C.ink,
  });

  s.shapes.add({ geometry: "rightArrow", position: { left: 406, top: 244, width: 64, height: 24 }, fill: C.teal, line: { style: "solid", fill: C.teal, width: 1 } });
  box(s, "微观路径", 398, 214, 80, 22, { fontSize: "10pt", bold: true, color: C.teal, align: "center" });
  s.shapes.add({ geometry: "rightArrow", position: { left: 406, top: 488, width: 64, height: 24 }, fill: C.terra, line: { style: "solid", fill: C.terra, width: 1 } });
  box(s, "A* 展开链路", 394, 458, 88, 22, { fontSize: "10pt", bold: true, color: C.terra, align: "center" });

  card(s, 490, 232, 280, 286, C.white, C.teal, C.hair);
  box(s, "L6 POST-FUSION", 514, 256, 232, 20, { fontSize: "10.5pt", bold: true, color: C.muted });
  box(s, "Chem-Jev-Lite", 514, 284, 232, 34, { fontSize: "20pt", bold: true, color: C.teal });
  box(s, "统一池重排与置信校准\nglobal_only 校准器\n(强制 n >= 25 家族阈值)\nOOF ECE: 0.0429 → 0.0376", 514, 336, 232, 140, {
    fontSize: "13pt",
    color: C.ink,
  });

  s.shapes.add({ geometry: "rightArrow", position: { left: 790, top: 363, width: 58, height: 24 }, fill: C.dark, line: { style: "solid", fill: C.dark, width: 1 } });

  card(s, 868, 178, 356, 392, C.dark, C.dark);
  box(s, "FINAL GUARDRAIL", 900, 206, 290, 22, { fontSize: "10.5pt", bold: true, color: "#5EEAD4" });
  box(s, "MechGate", 900, 236, 290, 42, { fontSize: "26pt", bold: true, color: C.white });
  box(s, "audit_predicted_pathway\n\n· 八隅体与重原子价态合法\n· 形式电荷与双电子 ΔBE 守恒\n· 中间体拓扑首尾连续\n· 严格阻止未验证宏观旁路", 900, 298, 292, 210, {
    fontSize: "14pt",
    color: "#D9E2F0",
  });
  notes(s, "Walk left to right; emphasize Target Proposers remain is_macro_only=True unless unfolded and verified.", "out/paper/QEM_Flow_Dual_Track_Paper.md, section 2; AGENTS.md rule 1");

  // Slide 4: Core Invariants
  s = p.slides.add();
  s.background.fill = C.bg;
  header(
    s,
    "3 · CORE INVARIANTS",
    "三项核心方法与工程不变量保障物理可复核性",
    "将表示学习、目标导向搜索、8 GB 显存纪律与零泄漏防线绑定在同一工程规范中。",
    4
  );
  const invCards = [
    [
      C.teal,
      "01",
      "选择性显式氢与 FiLM",
      "仅在杂原子、α-碳与 β-碳展开活性氢节点；用条件向量进行特征线性调制，兼顾质子转移与 E2 反应表达且显存可控。",
    ],
    [
      C.terra,
      "02",
      "Target-Proposer 与 8 GB 纪律",
      "Fukuyama-RC / 模板 / L5 均严格视作目标提案器；前向默认 ORGCHEM_LLM_COND_PARSER=\"deterministic\"，防止 8 GB GPU 显存溢出。",
    ],
    [
      C.dark,
      "03",
      "三层零泄漏与校准熔断",
      "sealed_vault_v2（Tier-3）严格锁仓（audit_split_isolation leaks=0）；家族校准强制 n >= 25 且不劣化 ECE 方可启用。",
    ],
  ];
  invCards.forEach(([acc, num, headTxt, bodyTxt], i) => {
    const x = 56 + i * 398;
    card(s, x, 168, 372, 410, C.white, acc, C.hair);
    box(s, num, x + 28, 206, 80, 36, { fontSize: "22pt", bold: true, color: acc });
    box(s, headTxt, x + 28, 260, 316, 62, { fontSize: "18pt", bold: true, color: C.ink });
    rect(s, x + 28, 336, 72, 3, acc, 1, acc);
    box(s, bodyTxt, x + 28, 364, 316, 168, { fontSize: "13.5pt", color: C.muted });
  });
  notes(s, "These invariants turn learned predictions into auditable scientific outputs.", "AGENTS.md rules 1-5; models/l6_family_calibration.json");

  // Slide 5: Mechanism Evidence
  s = p.slides.add();
  s.background.fill = C.white;
  header(
    s,
    "4 · MECHANISM EVIDENCE",
    "真实机制输出：每一步弯箭头均通过 6/6 守恒门禁",
    "以 SN2 构型翻转为例：直接展示经 rdkit/MechGate 验证渲染的真实弯箭头产物。",
    5
  );
  rect(s, 56, 152, 690, 476, C.bg, 10, C.hair);
  const img5 = await fs.readFile(path.join(visualDir, "sn2_inversion.png"));
  await s.images.add({
    blob: img5.buffer,
    contentType: "image/png",
    alt: "SN2 mechanism output",
    fit: "contain",
    position: { left: 72, top: 168, width: 658, height: 444 },
  });
  card(s, 774, 152, 450, 476, C.bg, C.teal, C.hair);
  box(s, "VERIFIED · 6/6 GATES 检查项", 804, 184, 390, 28, { fontSize: "13pt", bold: true, color: C.teal });
  [
    ["01", "八隅体与价态闭合", "拒绝超价碳与孤立非法缺电子碎裂"],
    ["02", "正式电荷严格平账", "反应前后每一步净电荷保持守恒"],
    ["03", "双电子 ΔBE 守恒", "断键与成键电子总账一一抵消"],
    ["04", "拓扑连续且非恒等", "避免孤立跳变与无效原地自反"],
  ].forEach(([n, tTxt, dTxt], i) => {
    const yy = 236 + i * 94;
    rect(s, 804, yy, 390, 78, C.white, 8, C.hair);
    box(s, n, 822, yy + 14, 40, 28, { fontSize: "15pt", bold: true, color: C.teal });
    box(s, tTxt, 870, yy + 10, 305, 26, { fontSize: "14pt", bold: true, color: C.ink });
    box(s, dTxt, 870, yy + 40, 305, 24, { fontSize: "11.5pt", color: C.muted });
  });
  notes(s, "Walk through the SN2 example rendered directly by the repository's visual pipeline.", "out/visual_audit/sn2_inversion.png");

  // Slide 6: Controlled Paper Ablation M0-M7
  s = p.slides.add();
  s.background.fill = C.bg;
  header(
    s,
    "5 · CONTROLLED ABLATION",
    "Paper M0–M7 消融：ListNet 排序与宏观共识带来互补增益",
    "Paper M0–M7 受控协议 · 5 盲测集 n=918 · 3 种子 Mean ± SD（与 Phase-3 分列评估）。",
    6
  );
  card(s, 56, 152, 690, 468, C.white, null, C.hair);
  box(s, "受控消融整体 Top-1 准确率（%）", 80, 172, 420, 24, { fontSize: "12.5pt", bold: true, color: C.ink });
  s.charts.add("bar", {
    position: { left: 76, top: 204, width: 650, height: 396 },
    categories: ["M0", "M3", "M4", "M5", "M6", "M7"],
    series: [{ name: "Top-1 (%)", values: [5.12, 12.96, 11.87, 17.10, 15.80, 17.68], fill: C.teal }],
    hasLegend: false,
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: "12pt", color: C.ink, fontFamily: "Arial" } },
    xAxis: { textStyle: { fontSize: "11pt", color: C.ink, fontFamily: "Arial" } },
    yAxis: { textStyle: { fontSize: "11pt", color: C.muted, fontFamily: "Arial" }, majorGridlines: { style: "solid", fill: C.hair, width: 1 } },
  });
  [
    ["M3 → M4 (-1.09 pp)", "12.96% → 11.87%：双骨干并行致 480 ms 预算内 93% 样本提前截断", C.terra, C.white],
    ["M5 → M7 (+0.58 pp)", "17.10% → 17.68%：ListNet 排序叠加 L5 校准，Top-4 达到 30.97%", C.teal, C.white],
    ["MechGate 稳定性", "95.72 ± 0.45%：跨 3 个随机种子保持稳定高通过率", C.dark, C.dark],
  ].forEach(([hTxt, bTxt, acc, fill], i) => {
    const yy = 152 + i * 162;
    const isDark = fill === C.dark;
    card(s, 774, yy, 450, 144, fill, acc, isDark ? C.dark : C.hair);
    box(s, hTxt, 802, yy + 22, 394, 32, { fontSize: "17pt", bold: true, color: isDark ? "#5EEAD4" : C.ink });
    box(s, bTxt, 802, yy + 64, 394, 58, { fontSize: "13pt", color: isDark ? "#D9E2F0" : C.muted });
  });
  notes(s, "Explain M3->M4 compute-budget penalty vs M5->M7 ranking + macro consensus synergy.", "out/paper/QEM_Flow_Dual_Track_Paper.md, Table 1 & section 4.1");

  // Slide 7: Replicates
  s = p.slides.add();
  s.background.fill = C.white;
  header(
    s,
    "6 · SUITE REPLICATES",
    "五大密封盲测集方差分析：种子方差主要影响中间层排序",
    "Blind300 与 SynEPD150 受益明显；Fukuyama120 受限于输入缺失边界与多步外推。",
    7
  );
  rect(s, 56, 152, 700, 474, C.bg, 10, C.hair);
  const img7 = await fs.readFile(path.join(figDir, "fig2_suite_replicates_errorbars.png"));
  await s.images.add({
    blob: img7.buffer,
    contentType: "image/png",
    alt: "Suite replicate error bars",
    fit: "contain",
    position: { left: 70, top: 166, width: 672, height: 446 },
  });
  const repRows = [
    ["Blind300 (n=298)", "29.98 ± 2.61%", "48.54%"],
    ["Human150 (n=150)", "18.44 ± 1.93%", "36.00%"],
    ["Fukuyama120 (n=120)", "0.83 ± 0.00%", "4.45%"],
    ["oMe200 (n=200)", "4.50 ± 0.50%", "10.67%"],
    ["SynEPD150 (n=150)", "23.56 ± 1.39%", "39.33%"],
  ];
  const rw = [180, 148, 112];
  const rx = 784;
  ["盲测集", "Top-1 (3-seed)", "Top-4"].forEach((col, i) => {
    const xx = rx + rw.slice(0, i).reduce((a, b) => a + b, 0);
    rect(s, xx, 174, rw[i], 44, C.dark, 0, C.dark);
    box(s, col, xx + 12, 184, rw[i] - 24, 24, { fontSize: "11.5pt", bold: true, color: C.white, align: i ? "right" : "left" });
  });
  repRows.forEach((row, ri) => {
    const yy = 218 + ri * 62;
    const isBoundary = ri === 2;
    const bgRow = isBoundary ? C.peach : ri % 2 ? C.white : C.bg;
    row.forEach((val, ci) => {
      const xx = rx + rw.slice(0, ci).reduce((a, b) => a + b, 0);
      rect(s, xx, yy, rw[ci], 62, bgRow, 0, C.hair);
      box(s, val, xx + 12, yy + 16, rw[ci] - 24, 28, {
        fontSize: "11.5pt",
        bold: ci === 0 || isBoundary,
        color: isBoundary && ci > 0 ? C.terra : C.ink,
        align: ci ? "right" : "left",
      });
    });
  });
  card(s, 784, 548, 440, 78, C.bg, null, C.hair);
  box(s, "注：L4c 仅在 117 组隔离排序数据上重训，种子方差体现排序灵敏度。", 804, 564, 400, 44, { fontSize: "11.5pt", color: C.muted });
  notes(s, "Interpret cross-suite spread and highlight Fukuyama120 zero-variance boundary.", "out/paper/QEM_Flow_Dual_Track_Paper.md, section 4.2; fig2_suite_replicates_errorbars.png");

  // Slide 8: Phase-3 System Upgrade
  s = p.slides.add();
  s.background.fill = C.bg;
  header(
    s,
    "7 · PHASE-3 UPGRADE",
    "Phase-3 系统升级：总体 Top-1 跃升至 53.38%，MechGate 99.89%",
    "Phase-3 协议 (phase3_dev918_det) · deterministic 条件解析 + L6 + Fukuyama-RC · n=918。",
    8
  );
  [
    ["Top-1 准确率", "53.38% (490/918)", C.teal],
    ["Top-4 命中率", "69.72% (640/918)", C.teal],
    ["候选池召回 Pool", "73.75% (677/918)", C.teal],
    ["MechGate 通过率", "99.89% (0 误拒)", C.dark],
  ].forEach(([lbl, val, acc], i) => {
    const x = 56 + i * 296;
    card(s, x, 146, 278, 94, C.white, acc, C.hair);
    box(s, lbl, x + 20, 166, 238, 22, { fontSize: "11.5pt", bold: true, color: C.muted });
    box(s, val, x + 20, 194, 240, 32, { fontSize: "17pt", bold: true, color: acc === C.dark ? C.ink : C.teal });
  });
  card(s, 56, 256, 1168, 368, C.white, null, C.hair);
  box(s, "各反应家族 Top-1 准确率对比（% · Phase-3 dev918）", 82, 272, 620, 24, { fontSize: "12.5pt", bold: true, color: C.ink });
  s.charts.add("bar", {
    position: { left: 76, top: 300, width: 1128, height: 310 },
    categories: ["SN", "Acyl", "NucAdd", "Elim", "Rearr", "Thiol", "Cyc", "Multi", "Coup"],
    series: [{ name: "Top-1 (%)", values: [66.7, 65.8, 64.7, 57.3, 45.8, 39.5, 27.7, 16.4, 16.0], fill: C.teal }],
    hasLegend: false,
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: "11.5pt", color: C.ink, fontFamily: "Arial" } },
    xAxis: { textStyle: { fontSize: "11pt", color: C.ink, fontFamily: "Arial" } },
    yAxis: { textStyle: { fontSize: "11pt", color: C.muted, fontFamily: "Arial" }, majorGridlines: { style: "solid", fill: C.hair, width: 1 } },
  });
  notes(s, "Phase-3 yields 53.38% Top-1 with 917/918 MechGate pass and zero false rejects; multistep & cross-coupling remain main opportunities.", "data/rsi_logs/error_analysis_phase3_dev918_det.md");

  // Slide 9: L5 Scaling
  s = p.slides.add();
  s.background.fill = C.white;
  header(
    s,
    "8 · L5 SCALING",
    "宏观候选随训练步数持续提升，显存约束下仍有空间",
    "在受控验证集（n=120）上持续观察到单调增益，同时保持 8 GB 单卡推理延迟约 1.1 s。",
    9
  );
  rect(s, 56, 152, 740, 474, C.bg, 10, C.hair);
  const img9 = await fs.readFile(path.join(figDir, "fig3_l5_curve_and_opensource_positioning.png"));
  await s.images.add({
    blob: img9.buffer,
    contentType: "image/png",
    alt: "L5 scaling curve",
    fit: "contain",
    position: { left: 68, top: 164, width: 716, height: 450 },
  });
  card(s, 820, 152, 404, 474, C.dark, C.terra);
  box(s, "CONTROLLED SCALE CHECK", 854, 184, 336, 22, { fontSize: "10.5pt", bold: true, color: "#FDBA74" });
  box(s, "L5 TOP-1 ACCURACY", 854, 228, 336, 20, { fontSize: "10.5pt", bold: true, color: "#5EEAD4" });
  box(s, "34.17% → 50.83%", 854, 252, 340, 40, { fontSize: "24pt", bold: true, color: C.white });
  box(s, "L5 TOP-4 COVERAGE", 854, 318, 336, 20, { fontSize: "10.5pt", bold: true, color: "#FDBA74" });
  box(s, "56.67% → 75.83%", 854, 342, 340, 40, { fontSize: "24pt", bold: true, color: C.white });
  rect(s, 854, 412, 336, 1, "#2A3957", 0, "#2A3957");
  box(s, "· 受控测试集 n = 120\n· 优化步数 2,000 → 16,500\n· 8 GB RTX 4060 单次平均推理 ~1.1 s", 854, 438, 336, 120, {
    fontSize: "13.5pt",
    color: "#C4D0E3",
  });
  notes(s, "Keep scaling claims scoped explicitly to the controlled n=120 run.", "out/paper/QEM_Flow_Dual_Track_Paper.md, sections 3.3 & 4.3; fig3");

  // Slide 10: Boundary Audit
  s = p.slides.add();
  s.background.fill = C.bg;
  header(
    s,
    "9 · BOUNDARY AUDIT",
    "Fukuyama-120 边界审计与条件恢复：缺失原子不可凭空守恒",
    "严格质量与电子守恒拒绝“无中生有”；补齐确定性反应条件后性能即获得可观回升。",
    10
  );
  rect(s, 56, 152, 690, 474, C.white, 10, C.hair);
  const img10 = await fs.readFile(path.join(figDir, "fig4_fukuyama_boundary_and_mechgate.png"));
  await s.images.add({
    blob: img10.buffer,
    contentType: "image/png",
    alt: "Fukuyama boundary audit",
    fit: "contain",
    position: { left: 70, top: 166, width: 662, height: 446 },
  });
  card(s, 774, 152, 450, 224, C.peach, C.terra, "#F6CBB8");
  box(s, "物理输入缺口审计（原始集）", 804, 178, 390, 22, { fontSize: "11.5pt", bold: true, color: C.terra });
  box(s, "94 / 120 (78.3%)", 804, 212, 390, 38, { fontSize: "23pt", bold: true, color: C.terra });
  box(s, "样本试剂字段完全为空\n50 / 120 (41.7%) 参考产物含输入外重原子", 804, 266, 390, 76, { fontSize: "13.5pt", color: C.ink });

  card(s, 774, 402, 450, 224, C.mint, C.teal, "#B6E7DA");
  box(s, "条件恢复对比 · fukuyama120_with_cond", 804, 428, 390, 24, { fontSize: "12pt", bold: true, color: C.teal });
  box(s, "Top-1:  0.83% → 10.00% (12/120)\nTop-4:  4.45% → 17.50% (21/120)\nPool:    19.17%  ·  MechGate: 100.00%", 804, 472, 390, 118, {
    fontSize: "14pt",
    bold: true,
    color: C.ink,
  });
  notes(s, "Separate data-defined physical bounds from model capacity.", "data/rsi_logs/error_analysis_phase3_fukuyama120_det.md; fig4");

  // Slide 11: Takeaways & Roadmap
  s = p.slides.add();
  s.background.fill = C.dark;
  header(
    s,
    "10 · TAKEAWAYS & ROADMAP",
    "双轨引擎将准确率、可解释性与物理守恒放进同一评测链",
    "可信有机反应建模的关键不在于单模型堆参，而在于“提案 + 展开 + 门禁”的工程闭环。",
    11,
    true
  );
  [
    ["01", "双轨互补", "微观电子流排序与宏观提案在严格盲测下同步推高 Top-1 与 Top-4"],
    ["02", "可审计电子流", "选择性显式氢与 ListNet 让每一步断成键可追踪、可复核"],
    ["03", "零绕过门禁", "Target Proposer 永不直接绕过分阶段 ΔBE A* 展开与 MechGate"],
    ["04", "边界与零泄漏", "Tier-3 密封零泄漏与边界审计让低分原因有据可查"],
  ].forEach(([num, tag, txt], i) => {
    const yy = 150 + i * 86;
    box(s, num, 66, yy + 6, 62, 34, { fontSize: "18pt", bold: true, color: "#5EEAD4" });
    box(s, tag, 146, yy + 6, 170, 34, { fontSize: "16pt", bold: true, color: C.white });
    box(s, txt, 332, yy + 6, 880, 34, { fontSize: "15pt", color: "#D1DCF0" });
    if (i < 3) rect(s, 146, yy + 62, 1070, 1, "#253554", 0, "#253554");
  });
  card(s, 56, 514, 1168, 120, C.dark2, null, "#2B3D60");
  rect(s, 56, 514, 7, 120, C.terra, 0, C.terra);
  box(s, "NEXT ENGINEERING PRIORITIES", 88, 530, 380, 22, { fontSize: "11pt", bold: true, color: "#FDBA74" });
  box(s, "· 在 _admit_target_proposal_with_astar 清零 is_macro_only 前就地接入 audit_predicted_pathway\n· 扩展 _unfold_staged_macro_pathway_to_elementary_chain 遍历完整 (step_sequence, interms) 多阶段预算，补强多步串联与偶联族", 88, 560, 1110, 62, {
    fontSize: "13.5pt",
    color: C.white,
  });
  notes(s, "Close with verified takeaways and next concrete engineering steps identified in review.", "out/paper/QEM_Flow_Dual_Track_Paper.md; neon-astra review");

  return p;
}
