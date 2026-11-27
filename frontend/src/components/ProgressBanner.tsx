import { Loader2 } from "lucide-react";
import type { ProgressStage } from "../types";

interface ProgressBannerProps {
  progress: ProgressStage | null;
  fallbackText?: string;
}

export function ProgressBanner({
  progress,
  fallbackText = "正在推演反应机理与化学结构…",
}: ProgressBannerProps) {
  const pct =
    progress && progress.total > 0
      ? Math.min(95, Math.max(18, Math.round((progress.step / progress.total) * 100)))
      : 35;

  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-paper-rule bg-paper-card px-6 py-14 text-center shadow-editorial">
      <div className="flex items-center gap-2.5 text-sm font-medium text-ink">
        <Loader2 className="h-4 w-4 animate-spin text-indigoChem" />
        <span>{progress?.stage || fallbackText}</span>
      </div>
      <div className="mt-4 h-1.5 w-64 overflow-hidden rounded-full bg-paper-subtle">
        <div
          className="h-full rounded-full bg-indigoChem transition-all duration-500 ease-out"
          style={{ width: `${pct}%` }}
        />
      </div>
      {progress && (
        <div className="mt-2 text-xs tabular-nums text-ink-muted">
          阶段 {progress.step} / {progress.total}
        </div>
      )}
    </div>
  );
}
