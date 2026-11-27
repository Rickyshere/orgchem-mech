import { useEffect, useState } from "react";
import { Check, Loader2, RefreshCw, ShieldCheck, Wifi, X } from "lucide-react";
import {
  fetchProviderModels,
  getProviderConfig,
  testProviderConnectivity,
  updateProviderConfig,
} from "../api";
import type { ConnectivityTestResult, ProviderConfig } from "../types";

const VENDOR_PRESETS = [
  {
    name: "Magpie · GLM-5.3",
    baseUrl: "http://127.0.0.1:3425/v1",
    modelPlaceholder: "zcode/GLM-5.3 或 zcode/GLM-5.3-Flash",
    defaultModel: "zcode/GLM-5.3",
  },
  {
    name: "Magpie · GLM-5.3-Flash",
    baseUrl: "http://127.0.0.1:3425/v1",
    modelPlaceholder: "zcode/GLM-5.3-Flash 或 auto/glm-5.3-flash",
    defaultModel: "zcode/GLM-5.3-Flash",
  },
  {
    name: "DeepSeek",
    baseUrl: "https://api.deepseek.com/v1",
    modelPlaceholder: "deepseek-chat 或 deepseek-reasoner",
    defaultModel: "deepseek-chat",
  },
  {
    name: "通义千问",
    baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    modelPlaceholder: "qwen-plus 或 qwen-max",
    defaultModel: "qwen-plus",
  },
  {
    name: "智谱 GLM",
    baseUrl: "https://open.bigmodel.cn/api/paas/v4",
    modelPlaceholder: "glm-4-plus",
    defaultModel: "glm-4-plus",
  },
  {
    name: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    modelPlaceholder: "gpt-4o",
    defaultModel: "gpt-4o",
  },
  {
    name: "Gemini 兼容",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    modelPlaceholder: "gemini-2.5-pro",
    defaultModel: "gemini-2.5-pro",
  },
  {
    name: "本地 Ollama",
    baseUrl: "http://127.0.0.1:11434/v1",
    modelPlaceholder: "qwen2.5:14b",
    defaultModel: "qwen2.5:14b",
  },
];

interface ProviderSettingsModalProps {
  open: boolean;
  onClose: () => void;
  onSaved?: (cfg: ProviderConfig) => void;
}

export function ProviderSettingsModal({ open, onClose, onSaved }: ProviderSettingsModalProps) {
  const [config, setConfig] = useState<ProviderConfig | null>(null);
  const [mode, setMode] = useState<"local" | "llm_hybrid">("local");
  const [providerName, setProviderName] = useState("Magpie 本地网关");
  const [baseUrl, setBaseUrl] = useState("http://127.0.0.1:3425/v1");
  const [model, setModel] = useState("");
  const [apiKey, setApiKey] = useState("");

  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [fetchingModels, setFetchingModels] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ConnectivityTestResult | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    if (!open) return;
    setSavedNotice(false);
    setTestResult(null);
    getProviderConfig()
      .then((cfg) => {
        setConfig(cfg);
        setMode(cfg.mode);
        if (cfg.provider_name) setProviderName(cfg.provider_name);
        if (cfg.base_url) setBaseUrl(cfg.base_url);
        setModel(cfg.model || "");
      })
      .catch(() => {});
  }, [open]);

  if (!open) return null;

  async function handleFetchModels() {
    setFetchingModels(true);
    setTestResult(null);
    try {
      const list = await fetchProviderModels({
        base_url: baseUrl,
        api_key: apiKey || undefined,
      });
      setAvailableModels(list);
      if (list.length === 0) {
        setTestResult({
          ok: false,
          message_zh: "未从 /v1/models 获取到模型列表，请检查网关地址与 Token，或手动输入模型名。",
        });
      }
    } finally {
      setFetchingModels(false);
    }
  }

  async function handleTest() {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await testProviderConnectivity({
        base_url: baseUrl,
        model,
        api_key: apiKey || undefined,
      });
      setTestResult(res);
      if (res.available_models && res.available_models.length > 0) {
        setAvailableModels(res.available_models);
      }
    } catch {
      setTestResult({ ok: false, message_zh: "连通性测试请求失败，请检查本地后端服务。" });
    } finally {
      setTesting(false);
    }
  }

  async function handleSave() {
    setSaving(true);
    setSavedNotice(false);
    try {
      const updated = await updateProviderConfig({
        mode,
        provider_name:
          mode === "local" ? "本地确定性引擎（陆涛第9版规则库）" : providerName || "OpenAI 兼容大模型",
        base_url: baseUrl,
        model,
        api_key: apiKey || undefined,
      });
      setConfig(updated);
      setApiKey("");
      setSavedNotice(true);
      onSaved?.(updated);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/45 p-4"
      role="dialog"
      aria-modal="true"
      aria-label="大模型与 Magpie 路由设置"
    >
      <div className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-xl border border-paper-rule bg-paper-card shadow-2xl">
        <div className="flex items-center justify-between border-b border-paper-rule px-5 py-4">
          <h3 className="font-serif text-base font-semibold text-ink">
            大语言模型与 Magpie 路由设置
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-ink-muted hover:bg-paper-subtle hover:text-ink"
            aria-label="关闭设置"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5 text-sm">
          {/* Mode Selector */}
          <div className="grid grid-cols-2 gap-2.5">
            <button
              type="button"
              onClick={() => setMode("local")}
              className={`rounded-lg border p-3 text-left transition ${
                mode === "local"
                  ? "border-indigoChem bg-indigoChem-soft/60 text-indigoChem"
                  : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
              }`}
            >
              <div className="font-semibold">纯本地教材引擎</div>
              <div className="mt-1 text-xs opacity-80">167 套陆涛第 9 版机理，完全离线秒开</div>
            </button>
            <button
              type="button"
              onClick={() => setMode("llm_hybrid")}
              className={`rounded-lg border p-3 text-left transition ${
                mode === "llm_hybrid"
                  ? "border-indigoChem bg-indigoChem-soft/60 text-indigoChem"
                  : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
              }`}
            >
              <div className="font-semibold">本地优先 + 大模型扩展</div>
              <div className="mt-1 text-xs opacity-80">适配 Magpie / OpenAI 兼容路由，支持任意底物与合成</div>
            </button>
          </div>

          {mode === "llm_hybrid" && (
            <div className="space-y-3.5 rounded-lg border border-paper-rule bg-paper p-4">
              {/* Vendor Quick Templates */}
              <div>
                <div className="mb-2 text-xs font-medium text-ink-secondary">快速填充常用接口</div>
                <div className="flex flex-wrap gap-1.5">
                  {VENDOR_PRESETS.map((v) => (
                    <button
                      key={v.name}
                      type="button"
                      onClick={() => {
                        setProviderName(v.name);
                        setBaseUrl(v.baseUrl);
                        if (v.defaultModel) setModel(v.defaultModel);
                        setTestResult(null);
                      }}
                      className={`rounded-md border px-2.5 py-1 text-xs transition ${
                        baseUrl === v.baseUrl
                          ? "border-indigoChem bg-indigoChem-soft font-medium text-indigoChem"
                          : "border-paper-rule bg-white text-ink-secondary hover:border-ink/25 hover:text-ink"
                      }`}
                    >
                      {v.name}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="text-xs font-medium text-ink-secondary">
                  API Base URL（Magpie 本地网关默认 http://127.0.0.1:3425/v1）
                </label>
                <input
                  type="text"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="http://127.0.0.1:3425/v1"
                  className="mt-1 w-full rounded-lg border border-paper-rule bg-white px-3 py-2 font-mono text-xs text-ink focus:border-indigoChem focus:outline-none"
                />
              </div>

              <div>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-ink-secondary">
                    模型名称 / Magpie 路由 ID
                  </label>
                  <button
                    type="button"
                    onClick={handleFetchModels}
                    disabled={fetchingModels || !baseUrl.trim()}
                    className="inline-flex items-center gap-1 text-xs font-medium text-indigoChem hover:underline disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3 w-3 ${fetchingModels ? "animate-spin" : ""}`} />
                    从网关拉取模型列表
                  </button>
                </div>
                <input
                  type="text"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="例如：deepseek/deepseek-chat、openai/gpt-4o、deepseek-chat"
                  className="mt-1 w-full rounded-lg border border-paper-rule bg-white px-3 py-2 font-mono text-xs text-ink focus:border-indigoChem focus:outline-none"
                />
                {availableModels.length > 0 && (
                  <div className="mt-2 flex max-h-28 flex-wrap gap-1.5 overflow-y-auto rounded-md border border-paper-rule/70 bg-white p-2">
                    {availableModels.map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setModel(m)}
                        className={`rounded border px-2 py-0.5 font-mono text-[11px] transition ${
                          model === m
                            ? "border-indigoChem bg-indigoChem-soft text-indigoChem"
                            : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-ink-secondary">
                    API Key / Magpie 网关 Token
                  </label>
                  {config?.api_key_set && (
                    <span className="font-mono text-[11px] text-indigoChem">
                      .env 已配置 ({config.api_key_hint})
                    </span>
                  )}
                </div>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={
                    config?.api_key_set
                      ? "留空则继续使用 .env 中已保存的密钥"
                      : "输入 API Key 或 Magpie Token（仅写入本地 .env）"
                  }
                  className="mt-1 w-full rounded-lg border border-paper-rule bg-white px-3 py-2 font-mono text-xs text-ink focus:border-indigoChem focus:outline-none"
                />
              </div>

              {/* Strict .env security notice */}
              <div className="flex items-start gap-2 rounded-md border border-paper-rule bg-white/80 px-3 py-2 text-[11px] leading-relaxed text-ink-secondary">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigoChem" />
                <span>
                  安全说明：密钥严格仅保存在本地项目根目录 <code className="font-mono">.env</code> 文件中（已加入{" "}
                  <code className="font-mono">.gitignore</code>），不会写入浏览器存储，任何接口均不回传明文 Key。您也可以直接手动编辑{" "}
                  <code className="font-mono">.env</code> 文件。
                </span>
              </div>

              {/* Connectivity Test */}
              <div className="flex items-center justify-between pt-1">
                <button
                  type="button"
                  onClick={handleTest}
                  disabled={testing || !baseUrl.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-paper-rule bg-white px-3 py-1.5 text-xs font-medium text-ink-secondary transition hover:border-indigoChem/40 hover:text-indigoChem disabled:opacity-50"
                >
                  {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Wifi className="h-3.5 w-3.5" />}
                  测试连通性
                </button>
              </div>

              {testResult && (
                <div
                  className={`rounded-md border px-3 py-2 text-xs leading-relaxed ${
                    testResult.ok
                      ? "border-indigoChem/25 bg-indigoChem-soft/60 text-indigoChem"
                      : "border-vermilion/25 bg-vermilion-soft text-vermilion"
                  }`}
                >
                  {testResult.message_zh}
                </div>
              )}
            </div>
          )}

          {savedNotice && (
            <div className="inline-flex items-center gap-1.5 text-xs font-medium text-indigoChem">
              <Check className="h-3.5 w-3.5" />
              配置已安全保存至本地 .env
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-paper-rule bg-paper/60 px-5 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-paper-rule bg-paper-card px-4 py-1.5 text-sm text-ink-secondary hover:text-ink"
          >
            关闭
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigoChem px-4 py-1.5 text-sm font-medium text-white hover:bg-indigoChem-hover disabled:opacity-50"
          >
            {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            保存到 .env
          </button>
        </div>
      </div>
    </div>
  );
}
