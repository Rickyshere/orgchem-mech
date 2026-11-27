import { useEffect, useState } from "react";
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Download,
  Image as ImageIcon,
  Layers,
  Pause,
  Play,
  SlidersHorizontal,
} from "lucide-react";
import type { MechanismDetail } from "../types";
import { downloadPngFromSvg, downloadSvgFile } from "../utils/exportSvg";

interface MechanismViewerProps {
  mechanism: MechanismDetail;
  compact?: boolean;
  onCustomRederive?: (customPrompt: string) => void;
}

export function MechanismViewer({
  mechanism,
  compact = false,
}: MechanismViewerProps) {
  const [viewMode, setViewMode] = useState<"step" | "overview">("step");
  const [activeStepIdx, setActiveStepIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  const steps = mechanism.steps;
  const totalSteps = steps.length;
  const currentStep = steps[Math.min(activeStepIdx, Math.max(0, totalSteps - 1))];

  // Reset step index whenever mechanism changes
  useEffect(() => {
    setActiveStepIdx(0);
    setPlaying(false);
    setViewMode("step");
  }, [mechanism.id]);

  // Auto-play timer
  useEffect(() => {
    if (!playing || viewMode !== "step" || totalSteps <= 1) return;
    const timer = window.setInterval(() => {
      setActiveStepIdx((prev) => {
        if (prev + 1 >= totalSteps) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 2800);
    return () => window.clearInterval(timer);
  }, [playing, viewMode, totalSteps]);

  // Keyboard arrow navigation when in step mode
  useEffect(() => {
    if (viewMode !== "step" || totalSteps <= 1) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.key === "ArrowRight") {
        setPlaying(false);
        setActiveStepIdx((i) => Math.min(totalSteps - 1, i + 1));
      } else if (e.key === "ArrowLeft") {
        setPlaying(false);
        setActiveStepIdx((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [viewMode, totalSteps]);

  const exportSvgSource =
    viewMode === "overview" || !currentStep ? mechanism.overview_svg : currentStep.svg;
  const exportFilename =
    viewMode === "overview"
      ? `${mechanism.name_zh}_全景机理`
      : `${mechanism.name_zh}_第${activeStepIdx + 1}步`;

  return (
    <section className="rounded-xl border border-paper-rule bg-paper-card shadow-editorial">
      {/* Clean Academic Editorial Header */}
      <div className="flex flex-col gap-4 border-b border-paper-rule px-6 py-5 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h2
              className={`font-serif font-semibold tracking-tight text-ink ${
                compact ? "text-lg" : "text-2xl"
              }`}
            >
              {mechanism.name_zh}
            </h2>
            {mechanism.name_en && (
              <span className="text-sm font-normal text-ink-muted">{mechanism.name_en}</span>
            )}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-secondary">
            {mechanism.chapter && (
              <span>
                {mechanism.chapter}
                {mechanism.code ? ` · ${mechanism.code}` : ""}
              </span>
            )}
            {mechanism.family && (
              <span className="rounded bg-paper-subtle px-2 py-0.5 font-medium text-ink-secondary">
                {mechanism.family}
              </span>
            )}
            {mechanism.reagents && (
              <span className="text-ink-secondary">
                条件：<strong className="font-medium text-ink">{mechanism.reagents}</strong>
              </span>
            )}
          </div>
          {mechanism.summary_zh && (
            <p className="mt-2.5 max-w-[68ch] text-sm leading-relaxed text-ink-secondary">
              {mechanism.summary_zh}
            </p>
          )}
          {mechanism.degraded && mechanism.degraded_notice_zh && (
            <div className="mt-3 rounded-lg border border-vermilion/25 bg-vermilion-soft px-3.5 py-2 text-xs leading-relaxed text-vermilion">
              {mechanism.degraded_notice_zh}
            </div>
          )}
        </div>

        {/* Mode toggle + SVG/PNG export */}
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <div
            className="inline-flex rounded-lg border border-paper-rule bg-paper p-0.5 text-xs font-medium"
            role="tablist"
            aria-label="机理视图模式"
          >
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "step"}
              onClick={() => setViewMode("step")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                viewMode === "step"
                  ? "bg-paper-card text-indigoChem shadow-sm"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              分步演示
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "overview"}
              onClick={() => {
                setPlaying(false);
                setViewMode("overview");
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                viewMode === "overview"
                  ? "bg-paper-card text-indigoChem shadow-sm"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              全景总览
            </button>
          </div>

          <button
            type="button"
            onClick={() => downloadSvgFile(exportSvgSource, exportFilename)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-paper-rule bg-paper-card px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:border-ink/25 hover:text-ink"
            title="导出矢量 SVG"
          >
            <Download className="h-3.5 w-3.5" />
            SVG
          </button>
          <button
            type="button"
            onClick={() => downloadPngFromSvg(exportSvgSource, exportFilename)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-paper-rule bg-paper-card px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:border-ink/25 hover:text-ink"
            title="导出高清 PNG"
          >
            <ImageIcon className="h-3.5 w-3.5" />
            PNG
          </button>
        </div>
      </div>

      {/* Main Reaction Stage */}
      {viewMode === "step" && currentStep ? (
        <div className="px-6 py-6">
          {/* Step Progress Header */}
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <span className="inline-flex h-6 min-w-[2.25rem] items-center justify-center rounded-full bg-indigoChem-soft px-2.5 text-xs font-semibold tabular-nums text-indigoChem">
                {activeStepIdx + 1} / {totalSteps}
              </span>
              <h3 className="text-base font-semibold text-ink">{currentStep.title}</h3>
            </div>

            {totalSteps > 1 && (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setActiveStepIdx((i) => Math.max(0, i - 1));
                  }}
                  disabled={activeStepIdx === 0}
                  className="inline-flex items-center gap-1 rounded-lg border border-paper-rule bg-paper-card px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:bg-paper-subtle hover:text-ink disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  上一步
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (playing) {
                      setPlaying(false);
                    } else {
                      if (activeStepIdx >= totalSteps - 1) setActiveStepIdx(0);
                      setPlaying(true);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-indigoChem/30 bg-indigoChem-soft px-3 py-1.5 text-xs font-medium text-indigoChem transition hover:bg-indigoChem/15"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? "暂停" : "自动演示"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setActiveStepIdx((i) => Math.min(totalSteps - 1, i + 1));
                  }}
                  disabled={activeStepIdx >= totalSteps - 1}
                  className="inline-flex items-center gap-1 rounded-lg border border-paper-rule bg-paper-card px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:bg-paper-subtle hover:text-ink disabled:cursor-not-allowed disabled:opacity-40"
                >
                  下一步
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>

          {/* Pure White Centered SVG Stage */}
          <div
            key={`${mechanism.id}-${currentStep.step_index}`}
            className="animate-step-reveal svg-stage flex min-h-[250px] items-center justify-center overflow-x-auto rounded-lg border border-paper-rule/80 bg-white px-4 py-6"
            dangerouslySetInnerHTML={{ __html: currentStep.svg }}
          />

          {/* Step-by-Step Chinese Explanation */}
          <div className="mt-5 rounded-lg border border-paper-rule bg-paper px-5 py-4">
            <div className="text-xs font-semibold text-indigoChem">本步机理解说</div>
            <p className="mt-1.5 max-w-[72ch] text-sm leading-7 text-ink">
              {currentStep.explanation_zh}
            </p>
          </div>

          {/* Clickable Step Timeline */}
          {totalSteps > 1 && (
            <div className="mt-5 flex flex-wrap items-center gap-2">
              {steps.map((st, idx) => {
                const active = idx === activeStepIdx;
                return (
                  <button
                    key={st.step_index}
                    type="button"
                    onClick={() => {
                      setPlaying(false);
                      setActiveStepIdx(idx);
                    }}
                    className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-left text-xs transition ${
                      active
                        ? "border-indigoChem bg-indigoChem-soft font-semibold text-indigoChem"
                        : "border-paper-rule bg-paper-card text-ink-secondary hover:border-ink/25 hover:text-ink"
                    }`}
                  >
                    <span className="tabular-nums opacity-75">Step {idx + 1}</span>
                    <span className="max-w-[14rem] truncate">{st.title}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        <div className="px-6 py-6">
          <div
            className="svg-stage overflow-x-auto rounded-lg border border-paper-rule/80 bg-white p-4"
            dangerouslySetInnerHTML={{ __html: mechanism.overview_svg }}
          />
        </div>
      )}

      {/* Textbook Key Points Footer */}
      {mechanism.key_points.length > 0 && (
        <div className="border-t border-paper-rule bg-paper/60 px-6 py-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-ink">
            <BookOpen className="h-3.5 w-3.5 text-indigoChem" />
            <span>教材核心要点</span>
          </div>
          <ul className="mt-2.5 grid gap-2 text-sm text-ink-secondary sm:grid-cols-2">
            {mechanism.key_points.map((pt, i) => (
              <li key={i} className="flex items-start gap-2 leading-relaxed">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-indigoChem/65" />
                <span>{pt}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
