import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  FlaskConical,
  Loader2,
  PencilRuler,
  Search,
  Sparkles,
} from "lucide-react";
import { fetchMechanism, queryMechanismStream } from "../api";
import type {
  MechanismDetail,
  PredictedPathwayView,
  PredictionMode,
  ProgressStage,
  ReactionPredictionSummary,
  SuggestionItem,
} from "../types";
import { KetcherModal } from "./KetcherModal";
import { MechanismViewer } from "./MechanismViewer";
import { MoleculeInputField } from "./MoleculeInputField";
import { ProgressBanner } from "./ProgressBanner";

const CONDITION_CHIPS = [
  { label: "干燥 HBr", value: "干燥 HBr" },
  { label: "HBr / ROOR, hν", value: "HBr / ROOR，hν" },
  { label: "① BH₃·THF ② H₂O₂/NaOH", value: "① BH₃·THF ② H₂O₂ / NaOH" },
  { label: "Br₂ / CCl₄", value: "Br₂ / CCl₄" },
  { label: "m-CPBA", value: "m-CPBA / CH₂Cl₂" },
  { label: "KOH / 乙醇, △", value: "KOH / 乙醇，加热" },
  { label: "t-BuOK, △", value: "t-BuOK / t-BuOH，加热" },
  { label: "NaOH / H₂O", value: "NaOH / H₂O" },
  { label: "CH₃ONa / CH₃OH", value: "CH₃ONa / CH₃OH" },
  { label: "CH₃OH / H⁺", value: "CH₃OH / H⁺" },
  { label: "NaBH₄ / CH₃OH", value: "NaBH₄ / CH₃OH" },
  { label: "浓 HNO₃ + 浓 H₂SO₄", value: "浓 HNO₃ + 浓 H₂SO₄" },
  { label: "浓 H₂SO₄, 170 ℃", value: "浓 H₂SO₄，170 ℃" },
  { label: "PBr₃", value: "PBr₃" },
];

const PREDICTION_PRESETS: Array<{
  label: string;
  reactant: string;
  conditions: string;
}> = [
  { label: "1-甲基环己烯 + HBr/ROOR", reactant: "1-甲基环己烯", conditions: "HBr / ROOR，hν" },
  { label: "3-甲基-1-丁烯 + HBr", reactant: "3-甲基-1-丁烯", conditions: "干燥 HBr" },
  { label: "环氧丙烷 + CH₃ONa", reactant: "环氧丙烷", conditions: "CH₃ONa / CH₃OH" },
  { label: "2-溴丁烷 + KOH/乙醇", reactant: "2-溴丁烷", conditions: "KOH / 乙醇，加热" },
  { label: "2-甲基环己酮 + m-CPBA", reactant: "2-甲基环己酮", conditions: "m-CPBA / CH₂Cl₂" },
  { label: "甲苯 + 混酸硝化", reactant: "甲苯", conditions: "浓 HNO₃ + 浓 H₂SO₄" },
  { label: "环戊酮肟 + 浓 H₂SO₄", reactant: "环戊酮肟", conditions: "浓 H₂SO₄，加热" },
  { label: "丙醛 + 稀 NaOH", reactant: "丙醛", conditions: "稀 NaOH，加热" },
];

interface MechanismQueryViewProps {
  initialMechanismId?: string | null;
}

export function MechanismQueryView({ initialMechanismId }: MechanismQueryViewProps) {
  const [predictionMode, setPredictionMode] = useState<PredictionMode>("curated");
  const [inputMode, setInputMode] = useState<"structured" | "quick">("structured");
  const [reactant, setReactant] = useState("1-甲基环己烯");
  const [conditions, setConditions] = useState("HBr / ROOR，hν");
  const [freeQuery, setFreeQuery] = useState("");
  const [showConditionsDrawer, setShowConditionsDrawer] = useState(false);
  const [showPresetsDrawer, setShowPresetsDrawer] = useState(false);

  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<ProgressStage | null>(null);
  const [prediction, setPrediction] = useState<ReactionPredictionSummary | null>(null);
  const [activePathwayIdx, setActivePathwayIdx] = useState(0);
  const [mechanism, setMechanism] = useState<MechanismDetail | null>(null);
  const [notice, setNotice] = useState("");
  const [suggestions, setSuggestions] = useState<SuggestionItem[]>([]);
  const [sketcherOpen, setSketcherOpen] = useState(false);

  useEffect(() => {
    if (initialMechanismId) {
      setLoading(true);
      setNotice("");
      fetchMechanism(initialMechanismId)
        .then((res) => {
          setMechanism(res);
          setPrediction(null);
          setSuggestions([]);
        })
        .catch(() => {})
        .finally(() => setLoading(false));
      return;
    }
    runStructuredPrediction("1-甲基环己烯", "HBr / ROOR，hν", "curated", false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialMechanismId]);

  async function runStructuredPrediction(
    rctText: string,
    condText: string,
    mode: PredictionMode = predictionMode,
    forceLlm = false
  ) {
    const r = rctText.trim();
    const c = condText.trim();
    if (!r) return;
    setLoading(true);
    setProgress(null);
    setNotice("");
    try {
      const combined = c ? `${r} + ${c}` : r;
      const res = await queryMechanismStream(combined, {
        reactant: r,
        conditions: c,
        prediction_mode: mode,
        force_llm: forceLlm,
        onProgress: (p) => setProgress(p),
      });
      if (res.matched && res.mechanism) {
        setPrediction(res.prediction ?? null);
        setActivePathwayIdx(0);
        setMechanism(res.mechanism);
        setSuggestions(res.suggestions || []);
      } else {
        setPrediction(null);
        setMechanism(null);
        setNotice(res.message_zh || "未能完成该反应物与条件的机理预测。");
        setSuggestions(res.suggestions || []);
      }
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "预测请求失败，请确认本地后端服务正在运行。");
    } finally {
      setLoading(false);
      setProgress(null);
    }
  }

  async function runQuickQuery(
    text: string,
    mode: PredictionMode = predictionMode,
    forceLlm = false
  ) {
    const q = text.trim();
    if (!q) return;
    setLoading(true);
    setProgress(null);
    setNotice("");
    try {
      const res = await queryMechanismStream(q, {
        prediction_mode: mode,
        force_llm: forceLlm,
        onProgress: (p) => setProgress(p),
      });
      if (res.matched && res.mechanism) {
        setPrediction(res.prediction ?? null);
        setActivePathwayIdx(0);
        setMechanism(res.mechanism);
        setSuggestions(res.suggestions || []);
      } else {
        setPrediction(null);
        setMechanism(null);
        setNotice(res.message_zh || "未找到匹配的反应机理。");
        setSuggestions(res.suggestions || []);
      }
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "查询失败，请确认本地后端服务正在运行。");
    } finally {
      setLoading(false);
      setProgress(null);
    }
  }

  async function selectById(id: string) {
    setLoading(true);
    setProgress(null);
    setNotice("");
    try {
      const res = await fetchMechanism(id);
      setPrediction(null);
      setMechanism(res);
      setFreeQuery(res.name_zh);
      setSuggestions([]);
    } catch {
      setNotice("加载该反应机理失败，请稍后重试。");
    } finally {
      setLoading(false);
    }
  }

  function handleSelectPathway(pw: PredictedPathwayView, idx: number) {
    setActivePathwayIdx(idx);
    setMechanism(pw.mechanism);
    setPrediction((prev) =>
      prev
        ? {
            ...prev,
            major_product: pw.major_product,
            byproducts: pw.byproducts,
            selectivity_type: pw.selectivity_type,
            selectivity_rationale_zh: pw.selectivity_rationale_zh,
          }
        : prev
    );
  }

  function handleModeChange(nextMode: PredictionMode) {
    setPredictionMode(nextMode);
    if (nextMode === "pure_predict" && inputMode === "quick" && !freeQuery.trim()) {
      setInputMode("structured");
    }
  }

  return (
    <div className="space-y-5">
      {/* Minimalist Workbench */}
      <section className="rounded-2xl border border-paper-rule/90 bg-paper-card p-5 shadow-editorial">
        {/* Compact Mode & Input Toolbar */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          {/* Curated vs Pure Predict Mode Switch */}
          <div
            className="inline-flex rounded-lg border border-paper-rule bg-paper p-0.5 text-xs font-medium"
            role="radiogroup"
            aria-label="预测引擎模式"
          >
            <button
              type="button"
              role="radio"
              aria-checked={predictionMode === "curated"}
              onClick={() => handleModeChange("curated")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                predictionMode === "curated"
                  ? "bg-paper-card text-indigoChem shadow-sm"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5" />
              手工维护库
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={predictionMode === "pure_predict"}
              onClick={() => handleModeChange("pure_predict")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                predictionMode === "pure_predict"
                  ? "bg-amber-50 text-amber-800 shadow-sm ring-1 ring-amber-300/70"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              纯预测
            </button>
          </div>

          {/* Right-side compact controls */}
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setInputMode(inputMode === "structured" ? "quick" : "structured")}
              className="rounded-md px-2.5 py-1 text-ink-secondary transition hover:bg-paper-subtle hover:text-ink"
            >
              {inputMode === "structured" ? "切换一句话查询" : "切换底物+条件"}
            </button>
          </div>
        </div>

        {/* Mandatory Clear Warning Banner for Pure Predict Mode */}
        {predictionMode === "pure_predict" && (
          <div
            role="alert"
            className="mb-4 flex items-start gap-2.5 rounded-xl border border-amber-300/80 bg-amber-50/90 px-3.5 py-2.5 text-xs leading-relaxed text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <span className="font-semibold">纯预测模式（实验性）：</span>
              完全基于基元电子流束搜索 + GFN2-xTB + 本地神经网络自底向上推演，不依赖手工规则库。
              <strong className="font-semibold">
                由于技术限制，当前正确率较低，不建议用于考试以及作业。
              </strong>
            </div>
          </div>
        )}

        {inputMode === "structured" ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runStructuredPrediction(reactant, conditions, predictionMode, false);
            }}
            className="space-y-3.5"
          >
            <div className="grid items-start gap-4 md:grid-cols-[1.1fr_1fr]">
              <MoleculeInputField
                label="反应物"
                placeholder="中文名、SMILES 或右侧绘图"
                value={reactant}
                onChange={setReactant}
              />

              <div className="flex flex-col gap-2.5">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-ink-secondary">试剂与条件</label>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setShowConditionsDrawer((v) => !v);
                        setShowPresetsDrawer(false);
                      }}
                      className="inline-flex items-center gap-0.5 text-xs text-ink-muted transition hover:text-indigoChem"
                    >
                      常用条件
                      <ChevronDown
                        className={`h-3 w-3 transition-transform ${showConditionsDrawer ? "rotate-180" : ""}`}
                      />
                    </button>
                    <span className="text-paper-rule">|</span>
                    <button
                      type="button"
                      onClick={() => {
                        setShowPresetsDrawer((v) => !v);
                        setShowConditionsDrawer(false);
                      }}
                      className="inline-flex items-center gap-0.5 text-xs text-ink-muted transition hover:text-indigoChem"
                    >
                      示例
                      <ChevronDown
                        className={`h-3 w-3 transition-transform ${showPresetsDrawer ? "rotate-180" : ""}`}
                      />
                    </button>
                  </div>
                </div>

                <input
                  type="text"
                  value={conditions}
                  onChange={(e) => setConditions(e.target.value)}
                  placeholder="例如：HBr / ROOR，hν、KOH / 乙醇，加热（可留空）"
                  className="w-full rounded-lg border border-paper-rule bg-paper px-3.5 py-2.5 text-sm text-ink placeholder:text-ink-muted/70 transition focus:border-indigoChem focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigoChem/15"
                />

                {showConditionsDrawer && (
                  <div className="flex flex-wrap gap-1.5 rounded-lg border border-paper-rule/80 bg-paper p-2.5">
                    {CONDITION_CHIPS.map((chip) => {
                      const active = conditions.trim() === chip.value;
                      return (
                        <button
                          key={chip.value}
                          type="button"
                          onClick={() => {
                            setConditions(chip.value);
                            setShowConditionsDrawer(false);
                          }}
                          className={`rounded-md border px-2 py-1 text-xs transition ${
                            active
                              ? "border-indigoChem bg-indigoChem-soft font-medium text-indigoChem"
                              : "border-paper-rule bg-paper-card text-ink-secondary hover:border-indigoChem/40 hover:text-indigoChem"
                          }`}
                        >
                          {chip.label}
                        </button>
                      );
                    })}
                  </div>
                )}

                {showPresetsDrawer && (
                  <div className="flex flex-wrap gap-1.5 rounded-lg border border-paper-rule/80 bg-paper p-2.5">
                    {PREDICTION_PRESETS.map((ex) => (
                      <button
                        key={ex.label}
                        type="button"
                        onClick={() => {
                          setReactant(ex.reactant);
                          setConditions(ex.conditions);
                          setShowPresetsDrawer(false);
                          runStructuredPrediction(ex.reactant, ex.conditions, predictionMode, false);
                        }}
                        className="rounded-md border border-paper-rule bg-paper-card px-2 py-1 text-xs text-ink-secondary transition hover:border-indigoChem/40 hover:text-indigoChem"
                      >
                        {ex.label}
                      </button>
                    ))}
                  </div>
                )}

                <div className="pt-1">
                  <button
                    type="submit"
                    disabled={loading || !reactant.trim()}
                    className={`inline-flex w-full items-center justify-center gap-1.5 rounded-lg px-4 py-2.5 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      predictionMode === "pure_predict"
                        ? "bg-amber-600 hover:bg-amber-700"
                        : "bg-indigoChem hover:bg-indigoChem-hover"
                    }`}
                  >
                    {loading ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : predictionMode === "pure_predict" ? (
                      <Sparkles className="h-4 w-4" />
                    ) : (
                      <FlaskConical className="h-4 w-4" />
                    )}
                    {predictionMode === "pure_predict" ? "纯预测推演" : "预测机理与产物"}
                  </button>
                </div>
              </div>
            </div>
          </form>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runQuickQuery(freeQuery, predictionMode, false);
            }}
            className="flex flex-col gap-2.5 sm:flex-row"
          >
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
              <input
                type="text"
                value={freeQuery}
                onChange={(e) => setFreeQuery(e.target.value)}
                placeholder="输入反应式（如：1-甲基环己烯 + HBr/ROOR）或人名反应（如：Wittig 反应）"
                className="w-full rounded-lg border border-paper-rule bg-paper py-2.5 pl-10 pr-4 text-sm text-ink placeholder:text-ink-muted/75 transition focus:border-indigoChem focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigoChem/15"
              />
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setSketcherOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-paper-rule bg-paper-card px-3 py-2.5 text-sm text-ink-secondary transition hover:border-indigoChem/40 hover:text-indigoChem"
              >
                <PencilRuler className="h-4 w-4" />
                画结构
              </button>
              <button
                type="submit"
                disabled={loading || !freeQuery.trim()}
                className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2.5 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-50 ${
                  predictionMode === "pure_predict"
                    ? "bg-amber-600 hover:bg-amber-700"
                    : "bg-indigoChem hover:bg-indigoChem-hover"
                }`}
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                预测
              </button>
            </div>
          </form>
        )}

        {notice && (
          <div className="mt-3.5 rounded-lg border border-vermilion/25 bg-vermilion-soft px-3.5 py-2.5 text-xs text-vermilion">
            {notice}
          </div>
        )}

        {suggestions.length > 0 && (
          <div className="mt-3.5 flex flex-wrap items-center gap-2 border-t border-paper-rule/70 pt-3">
            <span className="text-xs text-ink-muted">相关参考：</span>
            {suggestions.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => selectById(s.id)}
                className="rounded-md border border-paper-rule bg-paper px-2.5 py-1 text-xs text-ink-secondary transition hover:border-indigoChem/40 hover:text-indigoChem"
              >
                {s.name_zh}
              </button>
            ))}
          </div>
        )}
      </section>

      {/* Clean Outcome Summary */}
      {!loading && prediction && (
        <section className="rounded-2xl border border-paper-rule/90 bg-paper-card p-5 shadow-editorial">
          <div className="grid items-center gap-4 md:grid-cols-[1fr_auto_1fr]">
            <div className="flex flex-col items-center rounded-xl border border-paper-rule/70 bg-white p-3">
              {prediction.reactant.svg && (
                <div
                  className="flex h-24 items-center justify-center"
                  dangerouslySetInnerHTML={{ __html: prediction.reactant.svg }}
                />
              )}
              <div className="mt-1 flex w-full items-center justify-between gap-2 border-t border-paper-rule/50 pt-1.5 text-xs">
                <span className="truncate font-medium text-ink">{prediction.reactant.name_zh}</span>
                <span className="truncate font-mono text-[11px] text-ink-muted">
                  {prediction.reactant.smiles}
                </span>
              </div>
            </div>

            <div className="flex flex-col items-center justify-center px-2 text-center">
              <span className="mb-1 max-w-[12rem] truncate text-xs font-medium text-ink-secondary">
                {prediction.conditions || "标准条件"}
              </span>
              <div className="flex items-center text-indigoChem">
                <div className="h-[1.5px] w-14 bg-indigoChem" />
                <ArrowRight className="-ml-1.5 h-4 w-4" />
              </div>
              <span className="mt-1 text-[11px] text-ink-muted">{prediction.selectivity_type}</span>
            </div>

            <div className="flex flex-col items-center rounded-xl border border-indigoChem/30 bg-white p-3">
              {prediction.major_product.svg && (
                <div
                  className="flex h-24 items-center justify-center"
                  dangerouslySetInnerHTML={{ __html: prediction.major_product.svg }}
                />
              )}
              <div className="mt-1 flex w-full items-center justify-between gap-2 border-t border-paper-rule/50 pt-1.5 text-xs">
                <span className="truncate font-medium text-indigoChem">
                  {prediction.major_product.name_zh}
                </span>
                <span className="truncate font-mono text-[11px] text-ink-muted">
                  {prediction.major_product.smiles}
                </span>
              </div>
            </div>
          </div>

          {prediction.pathways && prediction.pathways.length > 1 && (
            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-paper-rule/70 pt-3.5">
              <span className="text-xs text-ink-muted">候选通道：</span>
              {prediction.pathways.map((pw, idx) => {
                const selected = idx === activePathwayIdx;
                return (
                  <button
                    key={pw.pathway_id}
                    type="button"
                    onClick={() => handleSelectPathway(pw, idx)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
                      selected
                        ? "border-indigoChem bg-indigoChem-soft font-medium text-indigoChem"
                        : "border-paper-rule bg-paper text-ink-secondary hover:border-indigoChem/40 hover:text-ink"
                    }`}
                  >
                    <span className="opacity-70">{idx === 0 ? "主" : `#${idx + 1}`}</span>
                    <span>{pw.reaction_name_zh}</span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Stage Progress OR Step-by-Step Mechanism Viewer */}
      {loading && progress ? (
        <ProgressBanner progress={progress} />
      ) : loading && !mechanism ? (
        <ProgressBanner progress={null} fallbackText="正在推演反应机理与产物…" />
      ) : mechanism ? (
        <MechanismViewer
          mechanism={mechanism}
          onCustomRederive={(customPrompt) => {
            setInputMode("quick");
            setFreeQuery(customPrompt);
            runQuickQuery(customPrompt, predictionMode, true);
          }}
        />
      ) : null}

      <KetcherModal
        open={sketcherOpen}
        title="绘制反应或分子结构"
        onClose={() => setSketcherOpen(false)}
        onConfirm={(smiles) => {
          setFreeQuery(smiles);
          runQuickQuery(smiles, predictionMode, false);
        }}
      />
    </div>
  );
}
