import { useState } from "react";
import {
  ArrowRight,
  BookOpen,
  Check,
  Compass,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import { expandSynthesisStepStream, planSynthesisStream } from "../api";
import type {
  ProgressStage,
  SynthesisPlanResponse,
  SynthesisStep,
} from "../types";
import { downloadPngFromSvg, downloadSvgFile } from "../utils/exportSvg";
import { MechanismViewer } from "./MechanismViewer";
import { MoleculeInputField } from "./MoleculeInputField";
import { ProgressBanner } from "./ProgressBanner";

const CONSTRAINT_CHIPS = [
  { id: "avoid_rearrangement", label: "避免碳正离子重排" },
  { id: "anti_markovnikov", label: "反马氏取向" },
  { id: "sn2_inversion", label: "构型翻转 (SN2)" },
  { id: "mild_conditions", label: "温和条件优先" },
  { id: "textbook_only", label: "仅用陆涛第9版教材试剂" },
];

const SYNTHESIS_EXAMPLES: Array<{
  start: string;
  target: string;
  constraints: string[];
  label: string;
  maxSteps?: number;
  freeText?: string;
}> = [
  { start: "苯", target: "间溴硝基苯", constraints: ["textbook_only"], label: "苯 → 间溴硝基苯", maxSteps: 3 },
  { start: "苯", target: "对溴硝基苯", constraints: ["textbook_only"], label: "苯 → 对溴硝基苯", maxSteps: 3 },
  {
    start: "丙烯",
    target: "1-丙醇",
    constraints: ["avoid_rearrangement", "anti_markovnikov"],
    label: "丙烯 → 1-丙醇（反马氏）",
    maxSteps: 3,
  },
  { start: "苯酚", target: "阿司匹林", constraints: ["textbook_only"], label: "苯酚 → 阿司匹林", maxSteps: 4 },
  {
    start: "甘油",
    target: "喹啉",
    constraints: ["textbook_only"],
    label: "甘油 → 喹啉（Skraup 4 步）",
    maxSteps: 5,
  },
  {
    start: "甲苯",
    target: "邻溴甲苯",
    constraints: ["textbook_only"],
    label: "甲苯 → 邻溴甲苯（磺酸基占位）",
    maxSteps: 4,
    freeText: "产物中不能混有对位异构体",
  },
  {
    start: "乙炔",
    target: "内消旋-2,3-二溴丁烷",
    constraints: ["textbook_only"],
    label: "乙炔 → 内消旋-2,3-二溴丁烷",
    maxSteps: 5,
  },
  {
    start: "丙烯",
    target: "2-甲基-2-戊醇",
    constraints: ["textbook_only"],
    label: "丙烯 → 2-甲基-2-戊醇（唯一有机原料）",
    maxSteps: 6,
    freeText: "以丙烯为唯一有机原料合成",
  },
];

function isLinearChain(steps: SynthesisStep[]): boolean {
  if (steps.length <= 1) return true;
  for (let i = 1; i < steps.length; i++) {
    const prevProd = steps[i - 1].product_smiles.trim();
    const curReact = steps[i].reactant_smiles.trim();
    const curParts = curReact.split(".").map((s) => s.trim());
    if (curReact !== prevProd && !curParts.includes(prevProd)) {
      return false;
    }
  }
  return true;
}

export function SynthesisPlannerView() {
  const [startMat, setStartMat] = useState("苯");
  const [targetProd, setTargetProd] = useState("间溴硝基苯");
  const [maxSteps, setMaxSteps] = useState(4);
  const [selectedConstraints, setSelectedConstraints] = useState<string[]>(["textbook_only"]);
  const [freeText, setFreeText] = useState("");

  const [loading, setLoading] = useState(false);
  const [planProgress, setPlanProgress] = useState<ProgressStage | null>(null);
  const [result, setResult] = useState<SynthesisPlanResponse | null>(null);

  // Unified mechanism presentation: continuous full view (default) vs focused single-step viewer
  const [mechViewMode, setMechViewMode] = useState<"full" | "focus">("full");
  const [focusedStepIdx, setFocusedStepIdx] = useState<number>(0);
  const [retryingStepIdx, setRetryingStepIdx] = useState<number | null>(null);

  function toggleConstraint(id: string) {
    setSelectedConstraints((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  async function handlePlan(
    overrideStart?: string,
    overrideTarget?: string,
    overrideConstraints?: string[],
    forceLlm = false,
    overrideMaxSteps?: number,
    overrideFreeText?: string
  ) {
    const s = (overrideStart ?? startMat).trim();
    const t = (overrideTarget ?? targetProd).trim();
    const cs = overrideConstraints ?? selectedConstraints;
    const ms = overrideMaxSteps ?? maxSteps;
    const ft = (overrideFreeText ?? freeText).trim();
    if (!s || !t) return;

    setLoading(true);
    setPlanProgress(null);
    setFocusedStepIdx(0);
    setMechViewMode("full");
    try {
      const res = await planSynthesisStream(
        {
          starting_material: s,
          target_product: t,
          max_steps: ms,
          constraints: cs,
          free_text_constraints: ft,
          force_llm: forceLlm,
          include_mechanisms: true,
        },
        (p) => setPlanProgress(p)
      );
      setResult(res);
    } catch (err) {
      setResult({
        found: false,
        error_zh: err instanceof Error ? err.message : "合成路径请求失败，请检查后端服务是否运行。",
      });
    } finally {
      setLoading(false);
      setPlanProgress(null);
    }
  }

  async function handleRetrySingleStep(step: SynthesisStep) {
    if (!result?.steps) return;
    setRetryingStepIdx(step.step_index);
    try {
      const res = await expandSynthesisStepStream({
        title_zh: step.title_zh,
        reactant_smiles: step.reactant_smiles,
        product_smiles: step.product_smiles,
        reagents: step.reagents,
        conditions: step.conditions,
        mechanism_id: step.mechanism_id,
        force_llm: true,
      });
      setResult((prev) => {
        if (!prev?.steps) return prev;
        return {
          ...prev,
          steps: prev.steps.map((s) =>
            s.step_index === step.step_index
              ? {
                  ...s,
                  mechanism: res.matched ? (res.mechanism ?? null) : s.mechanism,
                  mechanism_error_zh: res.matched ? null : (res.message_zh || "重新推导失败，请稍后重试。"),
                }
              : s
          ),
        };
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "重新推导失败，请稍后重试。";
      setResult((prev) => {
        if (!prev?.steps) return prev;
        return {
          ...prev,
          steps: prev.steps.map((s) =>
            s.step_index === step.step_index ? { ...s, mechanism_error_zh: msg } : s
          ),
        };
      });
    } finally {
      setRetryingStepIdx(null);
    }
  }

  function jumpToStepMechanism(stepZeroIdx: number, stepNum: number) {
    setFocusedStepIdx(stepZeroIdx);
    if (mechViewMode === "full") {
      const el = document.getElementById(`route-mech-step-${stepNum}`);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } else {
      const el = document.getElementById("route-mechanisms-section");
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  const steps = result?.steps ?? [];
  const linear = isLinearChain(steps);
  const focusedStep = steps[Math.min(focusedStepIdx, Math.max(0, steps.length - 1))];

  return (
    <div className="space-y-6">
      {/* Input Card: Starting Material + Target Product + Constraints */}
      <section className="rounded-xl border border-paper-rule bg-paper-card p-6 shadow-editorial">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="font-serif text-xl font-semibold text-ink">有机合成路径规划</h2>
            <p className="mt-1 text-sm text-ink-secondary">
              输入起始反应物、目标产物与限制条件，按独立单元转化（A → A₁ → … → B）规划合成路线，并一次性生成全路线电子推动机理与解说。
            </p>
          </div>
        </div>

        {/* Two-column Molecule Inputs */}
        <div className="grid items-start gap-5 md:grid-cols-[1fr_auto_1fr]">
          <MoleculeInputField
            label="起始反应物"
            placeholder="例如：苯、丙烯、甘油、CCO…"
            value={startMat}
            onChange={setStartMat}
          />
          <div className="hidden items-center justify-center pt-20 text-ink-muted md:flex">
            <ArrowRight className="h-5 w-5" />
          </div>
          <MoleculeInputField
            label="目标产物"
            placeholder="例如：间溴硝基苯、喹啉、阿司匹林…"
            value={targetProd}
            onChange={setTargetProd}
          />
        </div>

        {/* Constraints Bar */}
        <div className="mt-6 border-t border-paper-rule pt-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-sm font-semibold text-ink">限制条件</span>
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-ink-secondary">
              <span>最大步数：</span>
              {[2, 3, 4, 5, 6, 7].map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setMaxSteps(n)}
                  className={`rounded-md border px-2.5 py-1 font-medium tabular-nums transition ${
                    maxSteps === n
                      ? "border-indigoChem bg-indigoChem-soft text-indigoChem"
                      : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
                  }`}
                >
                  ≤ {n} 步
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            {CONSTRAINT_CHIPS.map((chip) => {
              const active = selectedConstraints.includes(chip.id);
              return (
                <button
                  key={chip.id}
                  type="button"
                  onClick={() => toggleConstraint(chip.id)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "border-indigoChem bg-indigoChem-soft text-indigoChem"
                      : "border-paper-rule bg-paper text-ink-secondary hover:border-ink/25 hover:text-ink"
                  }`}
                >
                  {active && <Check className="h-3 w-3" />}
                  {chip.label}
                </button>
              );
            })}
          </div>

          <div className="mt-3.5 flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              value={freeText}
              onChange={(e) => setFreeText(e.target.value)}
              placeholder="补充限制条件（可选），例如：禁止使用重铬酸钾、需保留双键、以丙烯为唯一有机原料…"
              className="flex-1 rounded-lg border border-paper-rule bg-paper px-3.5 py-2 text-sm text-ink placeholder:text-ink-muted/75 transition focus:border-indigoChem focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigoChem/15"
            />
            <button
              type="button"
              onClick={() => handlePlan()}
              disabled={loading || !startMat.trim() || !targetProd.trim()}
              className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-indigoChem px-5 py-2 text-sm font-medium text-white transition hover:bg-indigoChem-hover disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Compass className="h-4 w-4" />}
              规划路线并生成机理
            </button>
          </div>
        </div>

        {/* Classic Textbook Synthesis Examples */}
        <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-paper-rule/70 pt-4">
          <span className="text-xs text-ink-muted">经典例题：</span>
          {SYNTHESIS_EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              onClick={() => {
                const nextSteps = ex.maxSteps ?? 4;
                const nextFree = ex.freeText ?? "";
                setStartMat(ex.start);
                setTargetProd(ex.target);
                setSelectedConstraints(ex.constraints);
                setMaxSteps(nextSteps);
                setFreeText(nextFree);
                handlePlan(ex.start, ex.target, ex.constraints, false, nextSteps, nextFree);
              }}
              className="rounded-full border border-paper-rule bg-paper px-3 py-1 text-xs text-ink-secondary transition hover:border-indigoChem/40 hover:bg-indigoChem-soft hover:text-indigoChem"
            >
              {ex.label}
            </button>
          ))}
        </div>
      </section>

      {/* Unified Progress Banner (Route Planning + Batch Mechanism Generation) */}
      {loading && (
        <ProgressBanner
          progress={planProgress}
          fallbackText="正在规划合成路线并一次性生成全部步骤机理…"
        />
      )}

      {/* Result Section */}
      {!loading && result && (
        <>
          {!result.found ? (
            <section className="rounded-xl border border-paper-rule bg-paper-card p-6 shadow-editorial">
              <div className="space-y-4">
                <div className="rounded-lg border border-vermilion/25 bg-vermilion-soft px-4 py-3.5 text-sm leading-relaxed text-vermilion">
                  {result.error_zh}
                </div>
                {result.examples && result.examples.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {result.examples.map((ex) => (
                      <button
                        key={ex.label}
                        type="button"
                        onClick={() => {
                          setStartMat(ex.start);
                          setTargetProd(ex.target);
                          handlePlan(ex.start, ex.target, selectedConstraints, false);
                        }}
                        className="rounded-lg border border-paper-rule bg-paper px-3 py-1.5 text-xs text-ink-secondary hover:border-indigoChem/40 hover:text-indigoChem"
                      >
                        试试：{ex.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </section>
          ) : (
            <div className="space-y-6">
              {/* PART 1: Clean Synthesis Route Overview (No Per-Step Inline Accordions) */}
              <section className="rounded-xl border border-paper-rule bg-paper-card p-6 shadow-editorial">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-paper-rule pb-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2.5">
                      <h3 className="font-serif text-lg font-semibold text-ink">
                        推荐合成路线：{result.starting?.name_zh} → {result.target?.name_zh}
                      </h3>
                      <span className="rounded-full bg-indigoChem-soft px-2.5 py-0.5 text-xs font-semibold tabular-nums text-indigoChem">
                        共 {steps.length} 步
                      </span>
                      {!linear && steps.length > 1 && (
                        <span className="rounded-full bg-paper-subtle px-2.5 py-0.5 text-xs font-medium text-ink-secondary">
                          汇聚分支路线
                        </span>
                      )}
                    </div>
                    <p className="mt-1.5 max-w-[74ch] text-sm leading-relaxed text-ink-secondary">
                      {result.summary_zh}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {result.applied_constraints?.map((c, i) => (
                      <span
                        key={i}
                        className="rounded-full bg-paper-subtle px-2.5 py-1 text-xs font-medium text-ink-secondary"
                      >
                        {c}
                      </span>
                    ))}
                    {result.source === "llm_verified" ? (
                      <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700">
                        RDKit 结构与化学规则已核验
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => handlePlan(startMat, targetProd, selectedConstraints, true)}
                        className="rounded-full border border-indigoChem/30 bg-indigoChem-soft/60 px-3 py-1 text-xs font-medium text-indigoChem transition hover:bg-indigoChem-soft"
                      >
                        用大模型探索其他路线
                      </button>
                    )}
                  </div>
                </div>

                {/* Step-Chain Skeleton Ribbon: A --(1)--> A1 --(2)--> A2 --(3)--> B */}
                {steps.length > 0 && (
                  <div className="mt-4 rounded-lg border border-paper-rule/80 bg-paper/70 px-4 py-3">
                    <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
                      路线骨架链（点击任一步骤跳转至下方对应机理）
                    </div>
                    {linear ? (
                      <div className="flex flex-wrap items-center gap-y-2 text-xs">
                        <span className="rounded-md border border-paper-rule bg-white px-2.5 py-1 font-medium text-ink">
                          {steps[0].reactant_name_zh}
                        </span>
                        {steps.map((st, idx) => (
                          <div key={st.step_index} className="inline-flex items-center">
                            <button
                              type="button"
                              onClick={() => jumpToStepMechanism(idx, st.step_index)}
                              className="group mx-1.5 inline-flex items-center gap-1 rounded-full border border-indigoChem/25 bg-indigoChem-soft/70 px-2.5 py-0.5 text-[11px] font-semibold text-indigoChem transition hover:bg-indigoChem hover:text-white"
                              title={`定位到第 ${st.step_index} 步机理：${st.title_zh}`}
                            >
                              <span>第 {st.step_index} 步</span>
                              <ArrowRight className="h-3 w-3" />
                            </button>
                            <span className="rounded-md border border-paper-rule bg-white px-2.5 py-1 font-medium text-ink">
                              {st.product_name_zh}
                            </span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="flex flex-wrap gap-2 text-xs">
                        {steps.map((st, idx) => (
                          <button
                            key={st.step_index}
                            type="button"
                            onClick={() => jumpToStepMechanism(idx, st.step_index)}
                            className="inline-flex items-center gap-1.5 rounded-md border border-paper-rule bg-white px-2.5 py-1 text-ink transition hover:border-indigoChem/50 hover:text-indigoChem"
                          >
                            <span className="rounded bg-indigoChem-soft px-1.5 py-0.5 text-[11px] font-semibold tabular-nums text-indigoChem">
                              第 {st.step_index} 步
                            </span>
                            <span className="max-w-[16rem] truncate">
                              {st.reactant_name_zh} → {st.product_name_zh}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Compact Route Steps Table / Grid */}
                <div className="mt-5 divide-y divide-paper-rule/80 rounded-xl border border-paper-rule bg-paper/35">
                  {steps.map((st, idx) => (
                    <div
                      key={st.step_index}
                      onClick={() => jumpToStepMechanism(idx, st.step_index)}
                      className="cursor-pointer p-4 transition hover:bg-indigoChem-soft/15"
                    >
                      <div className="grid items-center gap-4 md:grid-cols-[1fr_minmax(175px,230px)_1fr]">
                        <div className="flex flex-col items-center rounded-lg border border-paper-rule/70 bg-white px-3 py-2">
                          <div
                            className="svg-preview flex h-24 w-full items-center justify-center"
                            dangerouslySetInnerHTML={{ __html: st.reactant_svg }}
                          />
                          <span className="mt-1 text-xs font-medium text-ink">
                            {st.reactant_name_zh}
                          </span>
                        </div>

                        <div className="flex flex-col items-center justify-center px-2 text-center">
                          <span className="rounded-full bg-indigoChem-soft px-2.5 py-0.5 text-xs font-semibold tabular-nums text-indigoChem">
                            第 {st.step_index} 步
                          </span>
                          <div className="mt-1.5 text-xs font-semibold text-ink">{st.reagents}</div>
                          <div className="my-1.5 flex w-full items-center justify-center">
                            <div className="h-px flex-1 bg-ink/40" />
                            <ArrowRight className="h-4 w-4 text-ink/70" />
                          </div>
                          {st.conditions && (
                            <div className="text-[11px] text-ink-muted">{st.conditions}</div>
                          )}
                        </div>

                        <div className="flex flex-col items-center rounded-lg border border-paper-rule/70 bg-white px-3 py-2">
                          <div
                            className="svg-preview flex h-24 w-full items-center justify-center"
                            dangerouslySetInnerHTML={{ __html: st.product_svg }}
                          />
                          <span className="mt-1 text-xs font-medium text-ink">
                            {st.product_name_zh}
                          </span>
                        </div>
                      </div>

                      <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2 text-xs">
                        <div className="min-w-0">
                          <span className="font-semibold text-ink">{st.title_zh}</span>
                          {st.rationale_zh && (
                            <span className="ml-2 text-ink-secondary">{st.rationale_zh}</span>
                          )}
                        </div>
                        <span className="shrink-0 text-[11px] font-medium text-indigoChem/80">
                          定位机理 ↓
                        </span>
                      </div>
                    </div>
                  ))}
                </div>

                {result.notes_zh && (
                  <div className="mt-5 rounded-lg border border-paper-rule bg-paper px-4 py-3 text-xs leading-relaxed text-ink-secondary">
                    <strong className="font-semibold text-ink">合成设计提示：</strong>
                    {result.notes_zh}
                  </div>
                )}
              </section>

              {/* PART 2: Unified Full-Route Mechanisms & Explanations (Pre-generated All At Once) */}
              <section
                id="route-mechanisms-section"
                className="rounded-xl border border-paper-rule bg-paper-card shadow-editorial"
              >
                {/* Section Header & View Mode Switcher */}
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-paper-rule px-6 py-5">
                  <div>
                    <div className="flex items-center gap-2">
                      <BookOpen className="h-4 w-4 text-indigoChem" />
                      <h3 className="font-serif text-lg font-semibold text-ink">
                        全路线电子推动机理与解说
                      </h3>
                    </div>
                    <p className="mt-1 text-xs text-ink-secondary">
                      全部 {steps.length} 步反应的基元步弯箭头与中文解说已一次性生成完毕，按合成顺序统一呈现。
                    </p>
                  </div>

                  <div
                    className="inline-flex rounded-lg border border-paper-rule bg-paper p-0.5 text-xs font-medium"
                    role="tablist"
                    aria-label="全路线机理阅读模式"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={mechViewMode === "full"}
                      onClick={() => setMechViewMode("full")}
                      className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                        mechViewMode === "full"
                          ? "bg-paper-card text-indigoChem shadow-sm"
                          : "text-ink-secondary hover:text-ink"
                      }`}
                    >
                      <Layers className="h-3.5 w-3.5" />
                      连续全文
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={mechViewMode === "focus"}
                      onClick={() => setMechViewMode("focus")}
                      className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                        mechViewMode === "focus"
                          ? "bg-paper-card text-indigoChem shadow-sm"
                          : "text-ink-secondary hover:text-ink"
                      }`}
                    >
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      按步精读
                    </button>
                  </div>
                </div>

                {mechViewMode === "full" ? (
                  /* Continuous Editorial Document View — Clean, Orderly, Zero Accordion Clutter */
                  <div className="divide-y divide-paper-rule">
                    {steps.map((st) => {
                      const mech = st.mechanism;
                      const isRetrying = retryingStepIdx === st.step_index;
                      return (
                        <article
                          key={st.step_index}
                          id={`route-mech-step-${st.step_index}`}
                          className="scroll-mt-20 px-6 py-6"
                        >
                          {/* Clean Step Chapter Heading */}
                          <div className="flex flex-wrap items-start justify-between gap-3">
                            <div>
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="inline-flex items-center rounded-md bg-indigoChem px-2 py-0.5 text-xs font-semibold tabular-nums text-white">
                                  第 {st.step_index} 步
                                </span>
                                <h4 className="font-serif text-base font-semibold text-ink">
                                  {st.title_zh}
                                </h4>
                              </div>
                              <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-ink-secondary">
                                <span>
                                  {st.reactant_name_zh} → {st.product_name_zh}
                                </span>
                                {st.reagents && (
                                  <span>
                                    试剂：<strong className="font-medium text-ink">{st.reagents}</strong>
                                  </span>
                                )}
                                {mech && mech.steps.length > 0 && (
                                  <span className="rounded bg-paper-subtle px-2 py-0.5 text-[11px] font-medium text-ink-secondary">
                                    共 {mech.steps.length} 个基元步
                                  </span>
                                )}
                              </div>
                            </div>

                            {mech && (
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() =>
                                    downloadSvgFile(
                                      mech.overview_svg,
                                      `第${st.step_index}步_${st.title_zh}_机理`
                                    )
                                  }
                                  className="inline-flex items-center gap-1 rounded-md border border-paper-rule bg-paper px-2 py-1 text-[11px] font-medium text-ink-secondary transition hover:border-ink/25 hover:text-ink"
                                  title="导出本步机理 SVG"
                                >
                                  <Download className="h-3 w-3" />
                                  SVG
                                </button>
                                <button
                                  type="button"
                                  onClick={() =>
                                    downloadPngFromSvg(
                                      mech.overview_svg,
                                      `第${st.step_index}步_${st.title_zh}_机理`
                                    )
                                  }
                                  className="inline-flex items-center gap-1 rounded-md border border-paper-rule bg-paper px-2 py-1 text-[11px] font-medium text-ink-secondary transition hover:border-ink/25 hover:text-ink"
                                  title="导出本步机理 PNG"
                                >
                                  <ImageIcon className="h-3 w-3" />
                                  PNG
                                </button>
                              </div>
                            )}
                          </div>

                          {/* Step Mechanism Body */}
                          {isRetrying ? (
                            <div className="mt-4 flex items-center gap-2 rounded-lg border border-paper-rule bg-paper px-4 py-3 text-xs text-ink-secondary">
                              <Loader2 className="h-4 w-4 animate-spin text-indigoChem" />
                              正在重新推演第 {st.step_index} 步的电子推动机理…
                            </div>
                          ) : mech && mech.steps.length > 0 ? (
                            <div className="mt-4 space-y-4">
                              {mech.degraded && mech.degraded_notice_zh && (
                                <div className="rounded-lg border border-vermilion/25 bg-vermilion-soft px-3.5 py-2 text-xs leading-relaxed text-vermilion">
                                  {mech.degraded_notice_zh}
                                </div>
                              )}
                              {mech.steps.map((ms, eIdx) => (
                                <div
                                  key={ms.step_index}
                                  className="overflow-hidden rounded-lg border border-paper-rule/90 bg-white"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-paper-rule/60 bg-paper/55 px-4 py-2">
                                    <div className="flex items-center gap-2">
                                      <span className="rounded bg-indigoChem-soft px-2 py-0.5 text-[11px] font-semibold tabular-nums text-indigoChem">
                                        {st.step_index}.{eIdx + 1}
                                      </span>
                                      <span className="text-xs font-semibold text-ink">
                                        {ms.title}
                                      </span>
                                    </div>
                                    {ms.conditions && (
                                      <span className="text-[11px] text-ink-muted">
                                        {ms.conditions}
                                      </span>
                                    )}
                                  </div>

                                  <div
                                    className="svg-stage flex min-h-[190px] items-center justify-center overflow-x-auto bg-white px-4 py-4"
                                    dangerouslySetInnerHTML={{ __html: ms.svg }}
                                  />

                                  {ms.explanation_zh && (
                                    <div className="border-t border-paper-rule/60 bg-paper/45 px-4 py-3 text-sm leading-relaxed text-ink">
                                      {ms.explanation_zh}
                                    </div>
                                  )}
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-paper-rule bg-paper px-4 py-3 text-xs text-ink-secondary">
                              <span>{st.mechanism_error_zh || "暂未生成本步电子推动机理。"}</span>
                              <button
                                type="button"
                                onClick={() => handleRetrySingleStep(st)}
                                className="inline-flex items-center gap-1.5 rounded-md border border-indigoChem/35 bg-paper-card px-3 py-1 text-xs font-medium text-indigoChem transition hover:bg-indigoChem-soft"
                              >
                                <RefreshCw className="h-3 w-3" />
                                重新生成本步
                              </button>
                            </div>
                          )}
                        </article>
                      );
                    })}
                  </div>
                ) : (
                  /* Focused Step-by-Step Interactive Deck (Zero Latency Tab Switching) */
                  <div className="p-6">
                    <div className="mb-5 flex flex-wrap gap-2">
                      {steps.map((st, idx) => {
                        const active = idx === focusedStepIdx;
                        return (
                          <button
                            key={st.step_index}
                            type="button"
                            onClick={() => setFocusedStepIdx(idx)}
                            className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs transition ${
                              active
                                ? "border-indigoChem bg-indigoChem text-white font-semibold"
                                : "border-paper-rule bg-paper text-ink-secondary hover:border-ink/25 hover:text-ink"
                            }`}
                          >
                            <span className="tabular-nums opacity-85">第 {st.step_index} 步</span>
                            <span className="max-w-[12rem] truncate">{st.title_zh}</span>
                          </button>
                        );
                      })}
                    </div>

                    {focusedStep && (
                      focusedStep.mechanism ? (
                        <MechanismViewer
                          mechanism={focusedStep.mechanism}
                          compact
                        />
                      ) : (
                        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-paper-rule bg-paper px-4 py-4 text-sm text-ink-secondary">
                          <span>
                            {focusedStep.mechanism_error_zh || "暂未生成该步电子推动机理。"}
                          </span>
                          <button
                            type="button"
                            onClick={() => handleRetrySingleStep(focusedStep)}
                            disabled={retryingStepIdx === focusedStep.step_index}
                            className="inline-flex items-center gap-1.5 rounded-md border border-indigoChem/35 bg-paper-card px-3 py-1.5 text-xs font-medium text-indigoChem transition hover:bg-indigoChem-soft disabled:opacity-50"
                          >
                            {retryingStepIdx === focusedStep.step_index ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <RefreshCw className="h-3.5 w-3.5" />
                            )}
                            重新生成本步
                          </button>
                        </div>
                      )
                    )}
                  </div>
                )}
              </section>
            </div>
          )}
        </>
      )}
    </div>
  );
}
