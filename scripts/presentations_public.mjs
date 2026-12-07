import path from "node:path";
import fs from "node:fs/promises";

const C = {
  cream: "#FBF7F0",
  white: "#FFFFFF",
  dark: "#0F172A",
  darkCard: "#17233B",
  coral: "#E85D3F",
  coralTint: "#FFF1EC",
  coralBorder: "#F5CFC3",
  blue: "#2563EB",
  blueTint: "#EEF4FF",
  blueBorder: "#CADBFF",
  green: "#059669",
  greenTint: "#E7F8F2",
  greenBorder: "#BCE9D8",
  ink: "#0F172A",
  muted: "#57534E",
  border: "#E7DFD3",
};

function t(s, v, x, y, w, h, o = {}) {
  const q = s.shapes.add({
    geometry: "textbox",
    name: o.name || `t${x}-${y}`,
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  q.text = v;
  q.text.style = {
    fontFamily: o.fontFamily || "Microsoft YaHei",
    fontSize: o.size || "18pt",
    color: o.color || C.ink,
    bold: !!o.bold,
    align: o.align || "left",
    verticalAlign: o.verticalAlign || "middle",
  };
  q.text.insets = 0;
  return q;
}

function r(s, x, y, w, h, f, rad = 12, border = null) {
  const b = border || (f === C.dark || f === C.darkCard ? f : C.border);
  return s.shapes.add({
    geometry: rad ? "roundRect" : "rect",
    borderRadius: rad || undefined,
    position: { left: x, top: y, width: w, height: h },
    fill: f,
    line: { style: "solid", fill: b, width: 1 },
  });
}

function accentBar(s, x, y, w, h, col) {
  return s.shapes.add({
    geometry: "roundRect",
    borderRadius: 3,
    position: { left: x, top: y, width: w, height: h },
    fill: col,
    line: { style: "solid", fill: col, width: 0 },
  });
}

function head(s, k, h, sub, n, d = false) {
  t(s, k, 56, 30, 1168, 22, { size: "11pt", bold: true, color: d ? "#FB923C" : C.coral });
  t(s, h, 56, 56, 1168, 44, { size: "25.5pt", bold: true, color: d ? C.white : C.ink });
  if (sub) {
    t(s, sub, 56, 104, 1168, 24, { size: "13pt", color: d ? "#B8C4D8" : C.muted });
  }
  t(s, "ORGCHEM-MECH · 科普导览", 56, 684, 700, 18, { size: "9pt", color: d ? "#94A3B8" : C.muted });
  t(s, String(n).padStart(2, "0"), 1170, 684, 54, 18, { size: "9pt", color: d ? "#94A3B8" : C.muted, align: "right" });
}

export async function buildPublicDeck(Presentation, { figDir, visualDir, coverDir }) {
  const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // Slide 1: Cover
  let s = p.slides.add();
  s.background.fill = C.dark;
  await s.images.add({
    blob: (await fs.readFile(path.join(coverDir, "cover_public.png"))).buffer,
    contentType: "image/png",
    alt: "Public cover",
    fit: "cover",
    position: { left: 0, top: 0, width: 1280, height: 720 },
  });
  t(s, "ORGCHEM-MECH · 科普导览", 64, 96, 560, 25, { name: "kicker", size: "12.5pt", bold: true, color: "#FF8468" });
  t(s, "让 AI 不仅猜对产物，\n更讲清每一步电子去哪了", 64, 148, 560, 134, {
    name: "Title",
    size: "31pt",
    bold: true,
    color: C.white,
  });
  t(s, "双轨反应机理引擎：用物理学底线管住大模型想象力", 64, 326, 550, 52, {
    name: "Subtitle",
    size: "15.5pt",
    color: "#C4D0E3",
  });
  accentBar(s, 64, 404, 114, 6, C.coral);
  t(s, "面向大众的项目介绍 · 2026", 64, 442, 560, 28, { name: "audience", size: "12pt", color: "#9FB0C9" });
  s.speakerNotes.text = ["Notes", "从一个直观痛点切入：AI 不仅要答对化合物，还要给出物理成立的电子流步骤。", "", "Sources", "out/paper/QEM_Flow_Dual_Track_Paper.md"];

  // Slide 2: Core Dilemma
  s = p.slides.add();
  s.background.fill = C.cream;
  head(s, "01 · 核心痛点", "为什么化学 AI 常像“只写答案不写过程的学生”？", "化学界长期卡在两种思路之间：一个只会猜终点，一个在复杂题上容易步子迈不开。", 2);

  r(s, 56, 158, 556, 444, C.white, 16, C.border);
  accentBar(s, 56, 158, 556, 6, C.blue);
  t(s, "宏观“黑盒翻译”模型", 92, 198, 480, 34, { size: "21pt", bold: true, color: C.blue });
  t(s, "直接从反应物猜最终产物，大分子也能猜个八九不离十。", 92, 256, 480, 74, { size: "17pt", color: C.ink });
  t(s, "但你追问“电子怎么移动、中间经历什么状态”时，它答不上来，也经常不守恒。", 92, 346, 480, 96, { size: "15.5pt", color: C.muted });
  r(s, 92, 496, 480, 62, C.blueTint, 10, C.blueBorder);
  t(s, "像只交最终答案、不写解题步骤的考生", 114, 510, 436, 34, { size: "14pt", bold: true, color: C.blue });

  r(s, 668, 158, 556, 444, C.coralTint, 16, C.coralBorder);
  accentBar(s, 668, 158, 556, 6, C.coral);
  t(s, "传统“规则搜索”程序", 704, 198, 480, 34, { size: "21pt", bold: true, color: C.coral });
  t(s, "严格按化学规则一步步画弯箭头，质量、电荷清清楚楚。", 704, 256, 480, 74, { size: "17pt", color: C.ink });
  t(s, "但面对复杂全合成与多步反应，组合太多容易超出计算预算或遗漏正确路线。", 704, 346, 480, 96, { size: "15.5pt", color: C.muted });
  r(s, 704, 496, 480, 62, C.white, 10, C.coralBorder);
  t(s, "像步骤工整、但遇到压轴难题容易卡壳的考生", 726, 510, 436, 34, { size: "14pt", bold: true, color: C.coral });

  // Slide 3: Real Mechanism Visual
  s = p.slides.add();
  s.background.fill = C.white;
  head(s, "02 · 看得见的机理", "不只是给一个分子式，而是画出能验收的弯箭头", "系统输出的真实图谱：用可视化箭头标明每一对电子从哪里出发、落在哪个原子上。", 3);
  r(s, 56, 154, 670, 472, C.cream, 14, C.border);
  const im = await fs.readFile(path.join(visualDir, "sn2_inversion.png"));
  await s.images.add({
    blob: im.buffer,
    contentType: "image/png",
    alt: "SN2",
    fit: "contain",
    position: { left: 72, top: 170, width: 638, height: 440 },
  });
  r(s, 756, 154, 468, 138, C.blueTint, 14, C.blueBorder);
  t(s, "蓝色弯箭头 = 电子真实流向", 788, 178, 404, 30, { size: "18pt", bold: true, color: C.blue });
  t(s, "清楚指明孤对电子与成键电子在分子间的转移起点与落点。", 788, 218, 404, 52, { size: "14pt", color: C.muted });

  r(s, 756, 316, 468, 138, C.cream, 14, C.border);
  t(s, "空间立体化学也对齐", 788, 340, 404, 30, { size: "18pt", bold: true, color: C.ink });
  t(s, "亲核试剂从背面进攻，产物随之发生经典的构型翻转。", 788, 380, 404, 52, { size: "14pt", color: C.muted });

  r(s, 756, 478, 468, 148, C.greenTint, 14, C.greenBorder);
  t(s, "VERIFIED · 6/6 GATES", 788, 502, 404, 32, { size: "19pt", bold: true, color: C.green });
  t(s, "右上角绿色印章代表：所有物理守恒与拓扑规则全部现场验收通过。", 788, 544, 404, 56, { size: "14pt", color: C.ink });

  // Slide 4: Dual-Track Flow (Converging Layout)
  s = p.slides.add();
  s.background.fill = C.cream;
  head(s, "03 · 双轨怎么配合", "“化学侦探”搭档“资深合成师”，最后过“物理裁判”", "一条轨道负责步步严密推理，一条轨道负责提出大胆候选并倒推拆解，双双汇入同一裁判。", 4);

  r(s, 56, 158, 430, 198, C.blue, 16, C.blue);
  t(s, "微观轨 · 化学侦探", 90, 186, 360, 32, { size: "20pt", bold: true, color: C.white });
  t(s, "从分子图出发，逐步推理断键、成键与质子转移，保证步步可追溯。", 90, 232, 360, 96, { size: "14.5pt", color: "#E0EAFF" });

  r(s, 56, 392, 430, 198, C.coral, 16, C.coral);
  t(s, "宏观轨 · 资深合成师", 90, 420, 360, 32, { size: "20pt", bold: true, color: C.white });
  t(s, "大模型与反应中心模板提出高潜产物后，必须经 A* 搜索倒推成基元步骤。", 90, 466, 360, 96, { size: "14.5pt", color: "#FFF0EB" });

  s.shapes.add({ geometry: "rightArrow", position: { left: 516, top: 245, width: 108, height: 26 }, fill: C.blue, line: { style: "solid", fill: C.blue, width: 1 } });
  t(s, "电子流路径", 506, 212, 128, 24, { size: "11.5pt", bold: true, color: C.blue, align: "center" });

  s.shapes.add({ geometry: "rightArrow", position: { left: 516, top: 479, width: 108, height: 26 }, fill: C.coral, line: { style: "solid", fill: C.coral, width: 1 } });
  t(s, "候选 + 拆解", 506, 446, 128, 24, { size: "11.5pt", bold: true, color: C.coral, align: "center" });

  r(s, 656, 158, 568, 432, C.dark, 20, C.dark);
  accentBar(s, 696, 202, 76, 5, C.green);
  t(s, "物理裁判 · MechGate", 696, 224, 480, 42, { size: "26pt", bold: true, color: C.white });
  t(s, "所有候选无论来自侦探还是合成师，都要先过硬核物理审计：\n\n· 原子与重原子数是否平账\n· 电子数与净电荷是否守恒\n· 中间体能否首尾相接成完整机理链", 696, 286, 488, 250, {
    size: "16pt",
    color: "#D5E0F2",
  });

  // Slide 5: Three Steps Behind the Scenes
  s = p.slides.add();
  s.background.fill = C.dark;
  head(s, "04 · 幕后三步", "每分析一个反应，系统在 1 秒多里完成三件事", "把复杂的有机化学直觉拆解成快速、可复核的三步标准流水线。", 5, true);
  [
    ["01", "读懂配方条件", "自动分辨谁是主反应物、谁是溶剂或催化剂，提取真实参与反应条件。", C.blue],
    ["02", "双轨并发推演", "图网络与极性发动机搜索电子流，同时把宏观联想产物展开成弯箭头。", C.coral],
    ["03", "守恒把关排序", "守恒门剔除物理谬误，再由排序器结合置信校准给出最终最优答案。", C.green],
  ].forEach(([num, heading, body, acc], i) => {
    const x = 56 + i * 398;
    r(s, x, 166, 372, 336, C.darkCard, 16, "#253453");
    accentBar(s, x, 166, 372, 6, acc);
    t(s, num, x + 32, 200, 308, 54, { size: "36pt", bold: true, color: acc });
    t(s, heading, x + 32, 274, 308, 36, { size: "20pt", bold: true, color: C.white });
    t(s, body, x + 32, 332, 308, 120, { size: "14pt", color: "#B8C4D8" });
  });
  r(s, 56, 536, 1168, 72, C.coral, 14, C.coral);
  t(s, "平均 1.1 秒完成推理，且交出来的每一步都能被人类化学家逐帧复查。", 90, 550, 1100, 44, {
    size: "18pt",
    bold: true,
    color: C.white,
  });

  // Slide 6: Blind-Test Evolution
  s = p.slides.add();
  s.background.fill = C.white;
  head(
    s,
    "05 · 实打实的进步",
    "盲测准确率从 5.12% 进化到 53.38%，严守题库零泄题",
    "明确区分评测代际：纯规则基线 → 论文双轨 M7 → 最新 Phase-3 引擎（918 道未见盲测题）。",
    6
  );
  r(s, 56, 154, 740, 466, C.cream, 14, C.border);
  t(s, "盲测准确率与候选覆盖率演进（%）", 84, 174, 460, 26, { size: "13pt", bold: true, color: C.ink });
  s.charts.add("bar", {
    position: { left: 76, top: 206, width: 700, height: 396 },
    categories: ["规则基线", "论文 M7", "Phase-3 Top-1", "Phase-3 Top-4", "Phase-3 候选池"],
    series: [{ name: "准确率 (%)", values: [5.12, 17.68, 53.38, 69.72, 73.75], fill: C.coral }],
    hasLegend: false,
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: "12.5pt", color: C.ink, fontFamily: "Arial" } },
    xAxis: { textStyle: { fontSize: "11pt", color: C.ink, fontFamily: "Microsoft YaHei" } },
    yAxis: { textStyle: { fontSize: "11pt", color: C.muted, fontFamily: "Arial" }, majorGridlines: { style: "solid", fill: C.border, width: 1 } },
  });
  r(s, 824, 154, 400, 466, C.dark, 18, C.dark);
  accentBar(s, 862, 198, 72, 5, C.coral);
  t(s, "+10×", 862, 224, 320, 68, { size: "44pt", bold: true, color: C.coral });
  t(s, "Top-1 准确率相对纯规则基线跃升", 862, 304, 324, 48, { size: "15.5pt", bold: true, color: C.white });
  r(s, 862, 386, 324, 1, "#253453", 0, "#253453");
  t(s, "· 73.75% 反应在候选池命中真实答案\n· sealed_vault_v2 密封考场零泄漏\n· 训练与评测严格物理隔离", 862, 412, 324, 140, {
    size: "14pt",
    color: "#C4D0E3",
  });

  // Slide 7: Reliability
  s = p.slides.add();
  s.background.fill = C.cream;
  head(s, "06 · 物理裁判有多稳", "守恒门不是摆设：99.89% 物理通关，0 次误杀正确答案", "把不遵守化学常识的“胡思乱想”统统拦下，只留下物理上站得住脚的机理。", 7);
  r(s, 56, 158, 512, 434, C.dark, 20, C.dark);
  accentBar(s, 96, 204, 72, 5, C.green);
  t(s, "从规则基线 57.73% → 论文 M7 95.72% 演进至", 96, 228, 436, 30, { size: "13.5pt", color: "#B8C4D8" });
  t(s, "99.89%", 96, 272, 436, 78, { size: "52pt", bold: true, color: C.white });
  t(s, "917 / 918", 96, 372, 436, 48, { size: "28pt", bold: true, color: C.coral });
  t(s, "Phase-3 盲测物理通关率 · 0 次误拒", 96, 444, 436, 38, { size: "15pt", bold: true, color: "#D5E0F2" });

  [
    ["原子不凭空出现", "产物里的每个原子都能在反应物里找到来源"],
    ["电荷前后平账", "正负离子与孤对电子转移总账必须严格相等"],
    ["步骤首尾相连", "上一步的中间产物正是下一步反应的起点"],
    ["拒绝原地踏步", "过滤无效死循环，确保每步都推动实际成断键"],
  ].forEach(([ruleHead, ruleSub], i) => {
    const yy = 158 + i * 112;
    r(s, 608, yy, 616, 94, C.white, 14, C.border);
    r(s, 632, yy + 27, 40, 40, C.greenTint, 20, C.greenBorder);
    t(s, "✓", 643, yy + 31, 24, 30, { size: "16pt", bold: true, color: C.green });
    t(s, ruleHead, 696, yy + 14, 490, 28, { size: "17pt", bold: true, color: C.ink });
    t(s, ruleSub, 696, yy + 48, 490, 26, { size: "13pt", color: C.muted });
  });

  // Slide 8: Honest Boundaries
  s = p.slides.add();
  s.background.fill = C.white;
  head(s, "07 · 诚实的边界", "最难的题目，往往难在“巧妇难为无米之炊”", "如果题目压根没给必需的反应试剂或元素，守恒引擎会诚实报错，而不是硬猜答案。", 8);
  r(s, 56, 154, 680, 470, C.cream, 14, C.border);
  const b = await fs.readFile(path.join(figDir, "fig4_fukuyama_boundary_and_mechgate.png"));
  await s.images.add({
    blob: b.buffer,
    contentType: "image/png",
    alt: "Boundary",
    fit: "contain",
    position: { left: 70, top: 168, width: 652, height: 442 },
  });
  r(s, 772, 154, 452, 222, C.coralTint, 16, C.coralBorder);
  accentBar(s, 772, 154, 452, 5, C.coral);
  t(s, "为什么原始全合成题难做？", 804, 184, 388, 28, { size: "15pt", bold: true, color: C.coral });
  t(s, "78.3% 题目缺少试剂输入\n41.7% 目标产物含未提供的元素", 804, 232, 388, 100, { size: "19pt", bold: true, color: C.ink });

  r(s, 772, 402, 452, 222, C.greenTint, 16, C.greenBorder);
  accentBar(s, 772, 402, 452, 5, C.green);
  t(s, "把反应条件补齐之后", 804, 432, 388, 28, { size: "15pt", bold: true, color: C.green });
  t(s, "高难全合成题 Top-1：0.83% → 10.00%\nTop-4 命中率同步升至 17.50%", 804, 480, 388, 100, { size: "19pt", bold: true, color: C.ink });

  // Slide 9: Closing
  s = p.slides.add();
  s.background.fill = C.dark;
  head(s, "08 · 跑在本地笔记本上", "不依赖云端巨无霸，8 GB 显存笔记本就能跑通", "整套训练与可验证机理推理，都在一台常见游戏本显卡上完成。", 9, true);
  [
    ["164 万", "训练反应语料"],
    ["2.02 亿", "全系统参数规模"],
    ["8 GB", "RTX 4060 本地运行"],
    ["99.89%", "物理守恒通过率"],
  ].forEach(([val, lbl], i) => {
    const x = 56 + i * 296;
    r(s, x, 174, 276, 214, C.darkCard, 16, "#253453");
    accentBar(s, x, 174, 276, 5, i % 2 ? C.blue : C.coral);
    t(s, val, x + 28, 222, 220, 62, { size: "32pt", bold: true, color: i % 2 ? "#60A5FA" : C.coral });
    t(s, lbl, x + 28, 312, 220, 36, { size: "15pt", color: C.white });
  });
  r(s, 56, 462, 1168, 126, "#142038", 16, "#253453");
  accentBar(s, 56, 462, 8, 126, C.coral);
  t(s, "把“猜得准”、“讲得清”与“物理守恒底线”，装进一台普通电脑。", 94, 496, 1080, 56, {
    size: "23pt",
    bold: true,
    color: C.white,
  });

  const cues = [
    ["", ""],
    ["对比宏观黑盒模型与规则程序的互补短板。", "out/paper/QEM_Flow_Dual_Track_Paper.md sections 1-2"],
    ["展示真实渲染出的 SN2 弯箭头与 6/6 物理门禁徽章。", "out/visual_audit/sn2_inversion.png"],
    ["用侦探-合成师-裁判比喻讲清双轨汇入守恒门的过程。", "out/paper/QEM_Flow_Dual_Track_Paper.md section 2"],
    ["拆解系统在约 1.1 秒内完成的三道工序。", "out/paper/QEM_Flow_Dual_Track_Paper.md sections 2.1-2.4"],
    ["区分规则基线、论文 M7 与 Phase-3 评测演进。", "data/rsi_logs/error_analysis_phase3_dev918_det.md"],
    ["强调 MechGate 99.89% 通过率与 0 次误拒。", "data/rsi_logs/error_analysis_phase3_dev918_det.md"],
    ["说明 Fukuyama-120 的输入边界与条件恢复提升。", "fig4_fukuyama_boundary_and_mechgate.png; error_analysis_phase3_fukuyama120_det.md"],
    ["收束于 RTX 4060 8 GB 本地可运行成果。", "README.md; out/paper/QEM_Flow_Dual_Track_Paper.md"],
  ];
  p.slides.items.forEach((sl, idx) => {
    if (idx > 0 && cues[idx]) {
      sl.speakerNotes.text = ["Notes", cues[idx][0], "", "Sources", cues[idx][1]];
    }
  });

  return p;
}
