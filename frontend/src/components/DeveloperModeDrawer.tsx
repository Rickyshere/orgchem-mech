import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Check,
  Copy,
  Maximize2,
  Minimize2,
  RefreshCw,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { clearDevTraces, fetchDevTraces } from "../api";
import type { DevTraceEntry } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
}

type InspectorTab = "input" | "raw" | "parsed" | "diagnostics";
type FilterKind = "all" | "quantum" | "llm" | "api" | "verify";

const KIND_META: Record<string, { label: string; color: string; group: FilterKind }> = {
  quantum_eht: { label: "3D EHT 量子", color: "bg-fuchsia-500/20 text-fuchsia-300 border-fuchsia-400/30", group: "quantum" },
  llm_mechanism: { label: "LLM 机理", color: "bg-indigo-500/20 text-indigo-300 border-indigo-400/30", group: "llm" },
  llm_synthesis: { label: "LLM 合成", color: "bg-violet-500/20 text-violet-300 border-violet-400/30", group: "llm" },
  llm_call: { label: "LLM 请求", color: "bg-sky-500/20 text-sky-300 border-sky-400/30", group: "llm" },
  gate_verification: { label: "6-Gate 校验", color: "bg-amber-500/20 text-amber-300 border-amber-400/30", group: "verify" },
  synthesis_check: { label: "合成校验", color: "bg-amber-500/20 text-amber-300 border-amber-400/30", group: "verify" },
  api_mechanism: { label: "API 预测", color: "bg-emerald-500/20 text-emerald-300 border-emerald-400/30", group: "api" },
  api_synthesis: { label: "API 合成", color: "bg-teal-500/20 text-teal-300 border-teal-400/30", group: "api" },
  api_step_expand: { label: "API 展开", color: "bg-cyan-500/20 text-cyan-300 border-cyan-400/30", group: "api" },
};

const STATUS_META: Record<string, { label: string; cls: string }> = {
  ok: { label: "OK", cls: "bg-emerald-500/20 text-emerald-300" },
  verified: { label: "PASS", cls: "bg-emerald-500/25 text-emerald-200" },
  retry: { label: "RETRY", cls: "bg-amber-500/25 text-amber-200" },
  degraded: { label: "DEGRADED", cls: "bg-amber-500/25 text-amber-200" },
  unmatched: { label: "MISS", cls: "bg-slate-600/50 text-slate-300" },
  parse_error: { label: "PARSE ERR", cls: "bg-rose-500/25 text-rose-200" },
  error: { label: "ERROR", cls: "bg-rose-500/30 text-rose-200" },
};

function prettyJson(val: unknown): string {
  if (val === null || val === undefined) return "（无数据）";
  if (typeof val === "string") return val;
  try {
    return JSON.stringify(val, null, 2);
  } catch {
    return String(val);
  }
}

interface ChatMessageItem {
  role: string;
  content: string;
}

function extractMessages(inputPayload: unknown): { messages: ChatMessageItem[]; params?: Record<string, unknown> } | null {
  if (!inputPayload || typeof inputPayload !== "object") return null;
  const rec = inputPayload as Record<string, unknown>;
  if (!Array.isArray(rec.messages)) return null;
  const msgs: ChatMessageItem[] = [];
  for (const m of rec.messages) {
    if (m && typeof m === "object") {
      const mr = m as Record<string, unknown>;
      msgs.push({
        role: String(mr.role ?? "unknown"),
        content: typeof mr.content === "string" ? mr.content : prettyJson(mr.content),
      });
    }
  }
  const params = rec.params && typeof rec.params === "object" ? (rec.params as Record<string, unknown>) : undefined;
  return { messages: msgs, params };
}

export function DeveloperModeDrawer({ open, onClose }: Props) {
  const [traces, setTraces] = useState<DevTraceEntry[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tab, setTab] = useState<InspectorTab>("input");
  const [filter, setFilter] = useState<FilterKind>("all");
  const [autoPoll, setAutoPoll] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const [showReasoning, setShowReasoning] = useState(false);

  const loadTraces = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const items = await fetchDevTraces(60);
      setTraces(items);
      setSelectedId((prev) => {
        if (prev && items.some((t) => t.id === prev)) return prev;
        return items[0]?.id ?? null;
      });
    } catch {
      // ignore transient network errors while server restarts
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    loadTraces(false);
  }, [open, loadTraces]);

  useEffect(() => {
    if (!open || !autoPoll) return;
    const timer = window.setInterval(() => {
      loadTraces(true);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [open, autoPoll, loadTraces]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const filteredTraces = useMemo(() => {
    if (filter === "all") return traces;
    return traces.filter((t) => (KIND_META[t.kind]?.group ?? "api") === filter);
  }, [traces, filter]);

  const selected = useMemo(
    () => filteredTraces.find((t) => t.id === selectedId) ?? filteredTraces[0] ?? null,
    [filteredTraces, selectedId]
  );

  const handleClear = async () => {
    await clearDevTraces();
    setTraces([]);
    setSelectedId(null);
  };

  const handleCopy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard blocked
    }
  };

  if (!open) return null;

  const rawObj =
    selected?.raw_output && typeof selected.raw_output === "object"
      ? (selected.raw_output as Record<string, unknown>)
      : null;
  const chatInput = selected ? extractMessages(selected.input_payload) : null;

  const copyPayloadText = (() => {
    if (!selected) return "";
    if (tab === "input") return prettyJson(selected.input_payload);
    if (tab === "raw") return prettyJson(selected.raw_output);
    if (tab === "parsed") return prettyJson(selected.parsed_output);
    return prettyJson(selected.diagnostics);
  })();

  return (
    <div
      className={`fixed inset-x-0 bottom-0 z-50 flex flex-col border-t border-slate-700 bg-[#0F141B] text-slate-100 shadow-2xl transition-[height] duration-150 ${
        expanded ? "h-[88vh]" : "h-[60vh]"
      }`}
      role="region"
      aria-label="开发者模式面板"
    >
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-[#151B24] px-4 py-2">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
            <Terminal className="h-4 w-4" />
            <span>开发者模式 · 后端输入与输出追踪</span>
            <kbd className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              Ctrl + 1
            </kbd>
          </div>

          <div className="hidden items-center gap-1 rounded-md border border-slate-800 bg-[#0F141B] p-0.5 text-[11px] sm:flex">
            {(
              [
                ["all", `全部 (${traces.length})`],
                ["quantum", "3D 量子轨道"],
                ["llm", "AI 请求"],
                ["api", "后端 API"],
                ["verify", "校验诊断"],
              ] as [FilterKind, string][]
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setFilter(k)}
                className={`rounded px-2 py-0.5 transition ${
                  filter === k ? "bg-slate-700 text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-slate-700/80 bg-slate-800/60 px-2 py-1 text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={autoPoll}
              onChange={(e) => setAutoPoll(e.target.checked)}
              className="h-3 w-3 accent-emerald-400"
            />
            <span>实时轮询</span>
          </label>

          <button
            type="button"
            onClick={() => loadTraces(false)}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
            title="立即刷新"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>刷新</span>
          </button>

          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:border-rose-500/50 hover:text-rose-300"
            title="清空记录"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>清空</span>
          </button>

          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
            title={expanded ? "还原高度" : "展开高度"}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>

          <button
            type="button"
            onClick={onClose}
            className="rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:bg-slate-700 hover:text-white"
            title="关闭开发者模式 (Ctrl + 1 / Esc)"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Main Split Pane */}
      <div className="flex min-h-0 flex-1">
        {/* Left: Chronological Trace List */}
        <aside className="w-80 shrink-0 overflow-y-auto border-r border-slate-800 bg-[#121821]">
          {filteredTraces.length === 0 ? (
            <div className="p-6 text-center text-xs leading-relaxed text-slate-400">
              暂无后端输入/输出记录。
              <br />
              发起一次机理查询或合成规划后，这里会自动展示完整的后端输入、标准化 AI Prompt、AI 原始输出与校验结果。
            </div>
          ) : (
            <ul className="divide-y divide-slate-800/80">
              {filteredTraces.map((item) => {
                const km = KIND_META[item.kind] ?? {
                  label: item.kind,
                  color: "bg-slate-700 text-slate-200 border-slate-600",
                  group: "api",
                };
                const sm = STATUS_META[item.status] ?? {
                  label: item.status.toUpperCase(),
                  cls: "bg-slate-700 text-slate-200",
                };
                const active = selected?.id === item.id;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedId(item.id);
                        setShowReasoning(false);
                      }}
                      className={`w-full px-3 py-2.5 text-left transition ${
                        active ? "bg-slate-800/90 ring-1 ring-inset ring-emerald-500/40" : "hover:bg-slate-800/40"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${km.color}`}>
                          {km.label}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${sm.cls}`}>
                            {sm.label}
                          </span>
                          <span className="font-mono text-[10px] text-slate-500">{item.timestamp}</span>
                        </div>
                      </div>
                      <div className="mt-1.5 truncate text-xs font-medium text-slate-100">{item.title}</div>
                      <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] text-slate-400">
                        <span className="truncate">{item.model || item.endpoint || "local"}</span>
                        {item.latency_ms !== null && (
                          <span className="shrink-0 text-slate-400">{item.latency_ms} ms</span>
                        )}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        {/* Right: Detailed Inspector */}
        <section className="flex min-w-0 flex-1 flex-col bg-[#0F141B]">
          {!selected ? (
            <div className="flex flex-1 items-center justify-center text-xs text-slate-500">
              从左侧选择一条记录以查看后端输入与输出详情
            </div>
          ) : (
            <>
              {/* Metadata Bar & Tabs */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-[#131922] px-4 py-2">
                <div className="flex items-center gap-1">
                  {(
                    [
                      ["input", "后端输入 / AI Prompt"],
                      ["raw", "AI 原始输出"],
                      ["parsed", "解析与后端输出"],
                      [
                        "diagnostics",
                        selected.diagnostics.length > 0
                          ? `校验诊断 (${selected.diagnostics.length})`
                          : "校验诊断",
                      ],
                    ] as [InspectorTab, string][]
                  ).map(([tKey, label]) => (
                    <button
                      key={tKey}
                      type="button"
                      onClick={() => setTab(tKey)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                        tab === tKey
                          ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                          : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleCopy(copyPayloadText)}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                  >
                    {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                    <span>{copied ? "已复制" : "复制本页"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleCopy(prettyJson(selected))}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-700"
                  >
                    <span>复制整条 JSON</span>
                  </button>
                </div>
              </div>

              {/* Sub-header info */}
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-slate-800/80 bg-[#0D1219] px-4 py-1.5 font-mono text-[11px] text-slate-400">
                <span>ID: {selected.id}</span>
                {selected.endpoint && <span className="truncate">Endpoint: {selected.endpoint}</span>}
                {selected.model && <span>Model: {selected.model}</span>}
                {selected.latency_ms !== null && <span>Latency: {selected.latency_ms} ms</span>}
                {Object.keys(selected.meta || {}).length > 0 && (
                  <span>Meta: {JSON.stringify(selected.meta)}</span>
                )}
              </div>

              {/* Inspector Body */}
              <div className="min-h-0 flex-1 overflow-y-auto p-4">
                {tab === "input" && (
                  <div className="space-y-3">
                    {chatInput ? (
                      <>
                        {chatInput.params && (
                          <div className="rounded-md border border-slate-800 bg-[#131922] p-2.5">
                            <div className="mb-1 text-[11px] font-semibold text-slate-400">请求参数</div>
                            <pre className="whitespace-pre-wrap break-words font-mono text-xs text-sky-300">
                              {prettyJson(chatInput.params)}
                            </pre>
                          </div>
                        )}
                        {chatInput.messages.map((m, idx) => (
                          <div key={idx} className="rounded-md border border-slate-800 bg-[#131922]">
                            <div className="flex items-center justify-between border-b border-slate-800 px-3 py-1.5">
                              <span
                                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                                  m.role === "system"
                                    ? "bg-indigo-500/20 text-indigo-300"
                                    : m.role === "user"
                                    ? "bg-emerald-500/20 text-emerald-300"
                                    : "bg-amber-500/20 text-amber-300"
                                }`}
                              >
                                {m.role} #{idx + 1}
                              </span>
                              <span className="font-mono text-[10px] text-slate-500">{m.content.length} chars</span>
                            </div>
                            <pre className="max-h-[420px] overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-xs leading-relaxed text-slate-200">
                              {m.content}
                            </pre>
                          </div>
                        ))}
                      </>
                    ) : (
                      <pre className="whitespace-pre-wrap break-words rounded-md border border-slate-800 bg-[#131922] p-3 font-mono text-xs leading-relaxed text-slate-200">
                        {prettyJson(selected.input_payload)}
                      </pre>
                    )}
                  </div>
                )}

                {tab === "raw" && (
                  <div className="space-y-3">
                    {rawObj && Array.isArray(rawObj.quantum_profiles) ? (
                      <div className="space-y-4">
                        {(rawObj.quantum_profiles as Array<Record<string, unknown>>).map((qp, qIdx) => {
                          const atoms = Array.isArray(qp.atoms)
                            ? (qp.atoms as Array<Record<string, unknown>>)
                            : [];
                          return (
                            <div key={qIdx} className="rounded-md border border-slate-800 bg-[#131922] p-3">
                              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                                <span className="font-mono text-xs font-semibold text-fuchsia-300">
                                  {String(qp.method)} · SMILES: {String(qp.canonical_smiles)} ({String(qp.formula)})
                                </span>
                                <span className="font-mono text-[11px] text-slate-400">
                                  耗时: {String(qp.computation_ms)} ms · 轨道数: {String(qp.num_orbitals)} · 价电子: {String(qp.num_electrons)}
                                </span>
                              </div>
                              <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono text-xs sm:grid-cols-5">
                                <div className="rounded bg-slate-900/90 p-2">
                                  <div className="text-[10px] text-slate-400">E_HOMO</div>
                                  <div className="font-semibold text-emerald-300">{String(qp.homo_energy_ev)} eV</div>
                                </div>
                                <div className="rounded bg-slate-900/90 p-2">
                                  <div className="text-[10px] text-slate-400">E_LUMO</div>
                                  <div className="font-semibold text-sky-300">{String(qp.lumo_energy_ev)} eV</div>
                                </div>
                                <div className="rounded bg-slate-900/90 p-2">
                                  <div className="text-[10px] text-slate-400">ΔE_gap</div>
                                  <div className="font-semibold text-amber-300">{String(qp.homo_lumo_gap_ev)} eV</div>
                                </div>
                                <div className="rounded bg-slate-900/90 p-2">
                                  <div className="text-[10px] text-slate-400">化学硬度 η</div>
                                  <div className="font-semibold text-slate-200">{String(qp.chemical_hardness_ev)} eV</div>
                                </div>
                                <div className="rounded bg-slate-900/90 p-2">
                                  <div className="text-[10px] text-slate-400">全局亲电指数 ω</div>
                                  <div className="font-semibold text-fuchsia-300">{String(qp.electrophilicity_index)} eV</div>
                                </div>
                              </div>

                              {atoms.length > 0 && (
                                <div className="mt-3 overflow-x-auto">
                                  <table className="w-full border-collapse text-left font-mono text-[11px]">
                                    <thead>
                                      <tr className="border-b border-slate-800 text-slate-400">
                                        <th className="px-2 py-1">位点</th>
                                        <th className="px-2 py-1">杂化</th>
                                        <th className="px-2 py-1">EHT电荷</th>
                                        <th className="px-2 py-1">有效电荷 q</th>
                                        <th className="px-2 py-1 text-emerald-300">f⁻ (亲核HOMO)</th>
                                        <th className="px-2 py-1 text-sky-300">f⁺ (亲电LUMO)</th>
                                        <th className="px-2 py-1 text-amber-300">f⁰ (自由基)</th>
                                        <th className="px-2 py-1">Δf (双描述符)</th>
                                        <th className="px-2 py-1">位阻暴露 S</th>
                                      </tr>
                                    </thead>
                                    <tbody className="divide-y divide-slate-800/60">
                                      {atoms.map((at, aIdx) => (
                                        <tr key={aIdx} className="hover:bg-slate-800/40">
                                          <td className="px-2 py-1 font-semibold text-slate-100">{String(at.symbol)}</td>
                                          <td className="px-2 py-1 text-slate-400">{String(at.hybridization)}</td>
                                          <td className="px-2 py-1 text-slate-300">{String(at.eht_charge)}</td>
                                          <td className="px-2 py-1 text-slate-200">{String(at.effective_charge)}</td>
                                          <td className="px-2 py-1 text-emerald-300">{String(at.fukui_minus)}</td>
                                          <td className="px-2 py-1 text-sky-300">{String(at.fukui_plus)}</td>
                                          <td className="px-2 py-1 text-amber-300">{String(at.fukui_radical)}</td>
                                          <td className="px-2 py-1 text-fuchsia-300">{String(at.dual_descriptor)}</td>
                                          <td className="px-2 py-1 text-slate-300">{String(at.steric_accessibility)}</td>
                                        </tr>
                                      ))}
                                    </tbody>
                                  </table>
                                </div>
                              )}
                            </div>
                          );
                        })}
                        <pre className="whitespace-pre-wrap break-words rounded-md border border-slate-800 bg-[#131922] p-3 font-mono text-xs leading-relaxed text-slate-300">
                          {prettyJson(selected.raw_output)}
                        </pre>
                      </div>
                    ) : rawObj && typeof rawObj.content === "string" ? (
                      <>
                        <div className="flex flex-wrap items-center gap-3 rounded-md border border-slate-800 bg-[#131922] px-3 py-2 font-mono text-[11px] text-slate-300">
                          {rawObj.http_status !== undefined && <span>HTTP: {String(rawObj.http_status)}</span>}
                          {rawObj.finish_reason !== undefined && (
                            <span>finish_reason: {String(rawObj.finish_reason)}</span>
                          )}
                          {rawObj.content_len !== undefined && (
                            <span>content_len: {String(rawObj.content_len)}</span>
                          )}
                          {rawObj.reasoning_len !== undefined && (
                            <span>reasoning_len: {String(rawObj.reasoning_len)}</span>
                          )}
                        </div>

                        <div className="rounded-md border border-slate-800 bg-[#131922]">
                          <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-semibold text-emerald-300">
                            AI 原始正文 (content)
                          </div>
                          <pre className="max-h-[420px] overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-xs leading-relaxed text-slate-100">
                            {rawObj.content || "（content 为空）"}
                          </pre>
                        </div>

                        {typeof rawObj.reasoning_content === "string" && rawObj.reasoning_content.length > 0 && (
                          <div className="rounded-md border border-slate-800 bg-[#131922]">
                            <button
                              type="button"
                              onClick={() => setShowReasoning((v) => !v)}
                              className="flex w-full items-center justify-between border-b border-slate-800 px-3 py-1.5 text-left text-[11px] font-semibold text-amber-300 hover:bg-slate-800/40"
                            >
                              <span>模型内部思考链 (reasoning_content · {String(rawObj.reasoning_len ?? rawObj.reasoning_content.length)} chars)</span>
                              <span className="font-mono text-[10px] text-slate-400">
                                {showReasoning ? "点击折叠" : "点击展开"}
                              </span>
                            </button>
                            {showReasoning && (
                              <pre className="max-h-[360px] overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-xs leading-relaxed text-slate-300">
                                {rawObj.reasoning_content}
                              </pre>
                            )}
                          </div>
                        )}
                      </>
                    ) : (
                      <pre className="whitespace-pre-wrap break-words rounded-md border border-slate-800 bg-[#131922] p-3 font-mono text-xs leading-relaxed text-slate-200">
                        {prettyJson(selected.raw_output)}
                      </pre>
                    )}
                  </div>
                )}

                {tab === "parsed" && (
                  <pre className="whitespace-pre-wrap break-words rounded-md border border-slate-800 bg-[#131922] p-3 font-mono text-xs leading-relaxed text-emerald-200">
                    {prettyJson(selected.parsed_output)}
                  </pre>
                )}

                {tab === "diagnostics" && (
                  <div className="space-y-2">
                    {selected.diagnostics.length === 0 ? (
                      <div className="rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-300">
                        无校验错误或异常诊断。
                      </div>
                    ) : (
                      selected.diagnostics.map((d, i) => (
                        <div
                          key={i}
                          className="rounded-md border border-rose-500/30 bg-rose-500/10 p-3 font-mono text-xs leading-relaxed text-rose-200"
                        >
                          {d}
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
