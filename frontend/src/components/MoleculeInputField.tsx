import { useEffect, useRef, useState } from "react";
import { PencilRuler, X } from "lucide-react";
import { previewMolecule, suggestCompounds } from "../api";
import type { CompoundSuggestion, MoleculePreview } from "../types";
import { KetcherModal } from "./KetcherModal";

interface MoleculeInputFieldProps {
  label: string;
  placeholder: string;
  value: string;
  onChange: (val: string) => void;
}

export function MoleculeInputField({
  label,
  placeholder,
  value,
  onChange,
}: MoleculeInputFieldProps) {
  const [preview, setPreview] = useState<MoleculePreview | null>(null);
  const [suggestions, setSuggestions] = useState<CompoundSuggestion[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [sketcherOpen, setSketcherOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const trimmed = value.trim();
    if (!trimmed) {
      setPreview(null);
      return;
    }
    const timer = window.setTimeout(() => {
      previewMolecule(trimmed)
        .then((res) => setPreview(res.found ? res : null))
        .catch(() => setPreview(null));
    }, 220);
    return () => window.clearTimeout(timer);
  }, [value]);

  useEffect(() => {
    if (!dropdownOpen) return;
    const timer = window.setTimeout(() => {
      suggestCompounds(value.trim())
        .then(setSuggestions)
        .catch(() => setSuggestions([]));
    }, 120);
    return () => window.clearTimeout(timer);
  }, [value, dropdownOpen]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  return (
    <div ref={containerRef} className="flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <label className="text-xs font-semibold text-ink-secondary">{label}</label>
        <button
          type="button"
          onClick={() => setSketcherOpen(true)}
          className="inline-flex items-center gap-1 text-xs text-ink-muted transition hover:text-indigoChem"
        >
          <PencilRuler className="h-3.5 w-3.5" />
          画结构
        </button>
      </div>

      <div className="relative">
        <input
          type="text"
          value={value}
          onFocus={() => setDropdownOpen(true)}
          onChange={(e) => {
            onChange(e.target.value);
            setDropdownOpen(true);
          }}
          placeholder={placeholder}
          className="w-full rounded-lg border border-paper-rule bg-paper-card px-3.5 py-2.5 pr-9 text-sm text-ink placeholder:text-ink-muted/75 transition focus:border-indigoChem focus:outline-none focus:ring-2 focus:ring-indigoChem/15"
        />
        {value && (
          <button
            type="button"
            onClick={() => {
              onChange("");
              setPreview(null);
            }}
            className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-1 text-ink-muted hover:text-ink"
            aria-label="清空"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}

        {dropdownOpen && suggestions.length > 0 && (
          <div className="absolute left-0 right-0 top-full z-20 mt-1.5 max-h-56 overflow-y-auto rounded-lg border border-paper-rule bg-paper-card py-1 shadow-editorial">
            {suggestions.map((item) => (
              <button
                key={`${item.name_zh}-${item.smiles}`}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  onChange(item.name_zh);
                  setDropdownOpen(false);
                }}
                className="flex w-full items-center justify-between px-3.5 py-2 text-left text-sm transition hover:bg-paper-subtle"
              >
                <span className="font-medium text-ink">
                  {item.name_zh}
                  <span className="ml-2 text-xs font-normal text-ink-muted">{item.name_en}</span>
                </span>
                <span className="font-mono text-xs text-ink-muted">{item.smiles}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Live RDKit 2D structure preview */}
      <div className="flex h-28 flex-col items-center justify-center rounded-lg border border-paper-rule/75 bg-white px-3 py-1.5">
        {preview?.svg ? (
          <>
            <div
              className="svg-preview flex flex-1 items-center justify-center overflow-hidden"
              dangerouslySetInnerHTML={{ __html: preview.svg }}
            />
            <div className="mt-0.5 flex w-full items-center justify-between border-t border-paper-rule/50 pt-1 text-[11px] text-ink-muted">
              <span className="truncate font-medium text-ink-secondary">{preview.name_zh}</span>
              <span className="font-mono">{preview.formula}</span>
            </div>
          </>
        ) : (
          <span className="text-xs text-ink-muted">实时二维结构预览</span>
        )}
      </div>

      <KetcherModal
        open={sketcherOpen}
        title={`绘制${label}`}
        initialSmiles={preview?.smiles || ""}
        onClose={() => setSketcherOpen(false)}
        onConfirm={(smiles) => onChange(smiles)}
      />
    </div>
  );
}
