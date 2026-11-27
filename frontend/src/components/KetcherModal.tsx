import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Check, Loader2, X } from "lucide-react";

const LazyKetcherEditor = lazy(() => import("./KetcherEditorInner"));

interface KetcherModalProps {
  open: boolean;
  title: string;
  initialSmiles?: string;
  onClose: () => void;
  onConfirm: (smiles: string) => void;
}

export function KetcherModal({
  open,
  title,
  initialSmiles,
  onClose,
  onConfirm,
}: KetcherModalProps) {
  const apiRef = useRef<{
    getSmiles: () => Promise<string>;
    setMolecule: (s: string) => Promise<void>;
  } | null>(null);
  const [ready, setReady] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (!open) {
      setErrorMsg("");
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  async function handleConfirm() {
    if (!apiRef.current) return;
    setExtracting(true);
    setErrorMsg("");
    try {
      const smiles = (await apiRef.current.getSmiles()).trim();
      if (!smiles) {
        setErrorMsg("请先在画板中绘制分子结构再确认。");
        return;
      }
      onConfirm(smiles);
      onClose();
    } catch {
      setErrorMsg("读取画板结构失败，请检查所绘化学键是否完整。");
    } finally {
      setExtracting(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/45 p-4"
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div className="flex h-[84vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl border border-paper-rule bg-paper-card shadow-2xl">
        <div className="flex items-center justify-between border-b border-paper-rule bg-paper px-5 py-3.5">
          <div>
            <h3 className="font-serif text-base font-semibold text-ink">{title}</h3>
            <p className="text-xs text-ink-muted">
              使用 Ketcher 绘制分子或选择右侧环系模板，完成后点击“确认填入”自动同步 SMILES
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleConfirm}
              disabled={!ready || extracting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigoChem px-3.5 py-2 text-sm font-medium text-white transition hover:bg-indigoChem-hover disabled:cursor-not-allowed disabled:opacity-50"
            >
              {extracting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
              确认填入
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-paper-rule bg-paper-card p-2 text-ink-secondary transition hover:bg-paper-subtle hover:text-ink"
              aria-label="关闭画板"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="border-b border-vermilion/20 bg-vermilion-soft px-5 py-2 text-xs text-vermilion">
            {errorMsg}
          </div>
        )}

        <div className="relative flex-1 bg-white">
          <Suspense
            fallback={
              <div className="flex h-full flex-col items-center justify-center gap-3 text-ink-secondary">
                <Loader2 className="h-6 w-6 animate-spin text-indigoChem" />
                <p className="text-sm">正在加载 Ketcher 化学结构画板…</p>
              </div>
            }
          >
            <LazyKetcherEditor
              initialSmiles={initialSmiles}
              onReady={(api) => {
                apiRef.current = api;
                setReady(true);
              }}
            />
          </Suspense>
        </div>
      </div>
    </div>
  );
}
