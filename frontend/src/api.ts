import type {
  CatalogResponse,
  CompoundSuggestion,
  ConnectivityTestResult,
  DevTraceEntry,
  MechanismDetail,
  MechanismQueryResponse,
  MoleculePreview,
  PredictionMode,
  ProgressStage,
  ProviderConfig,
  SynthesisPlanResponse,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `请求失败 (${res.status})`);
  }
  return res.json() as Promise<T>;
}

async function streamSsePost<T>(
  url: string,
  body: Record<string, unknown>,
  onProgress?: (p: ProgressStage) => void
): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `请求失败 (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: T | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx: number;
    while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
      const rawBlock = buffer.slice(0, sepIdx).trim();
      buffer = buffer.slice(sepIdx + 2);
      if (!rawBlock) continue;

      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;
      const parsed = JSON.parse(dataLines.join("\n"));

      if (eventName === "progress" && onProgress) {
        onProgress(parsed as ProgressStage);
      } else if (eventName === "result") {
        finalResult = parsed as T;
      } else if (eventName === "error") {
        throw new Error(parsed.message_zh || "服务处理异常，请稍后重试。");
      }
    }
  }

  if (finalResult === null) {
    throw new Error("未收到完整响应结果，请重试。");
  }
  return finalResult;
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return jsonFetch<CatalogResponse>("./api/catalog");
}

export function fetchMechanism(mechId: string): Promise<MechanismDetail> {
  return jsonFetch<MechanismDetail>(`./api/mechanisms/${encodeURIComponent(mechId)}`);
}

export function queryMechanismStream(
  query: string,
  options?: {
    reactant?: string;
    conditions?: string;
    prediction_mode?: PredictionMode;
    force_llm?: boolean;
    onProgress?: (p: ProgressStage) => void;
  }
): Promise<MechanismQueryResponse> {
  return streamSsePost<MechanismQueryResponse>(
    "./api/mechanism/query/stream",
    {
      query,
      reactant: options?.reactant ?? "",
      conditions: options?.conditions ?? "",
      prediction_mode: options?.prediction_mode ?? "curated",
      force_llm: Boolean(options?.force_llm),
    },
    options?.onProgress
  );
}

export function planSynthesisStream(
  payload: {
    starting_material: string;
    target_product: string;
    max_steps: number;
    constraints: string[];
    free_text_constraints: string;
    force_llm?: boolean;
    include_mechanisms?: boolean;
  },
  onProgress?: (p: ProgressStage) => void
): Promise<SynthesisPlanResponse> {
  return streamSsePost<SynthesisPlanResponse>("./api/synthesis/plan/stream", payload, onProgress);
}

export function expandSynthesisStepStream(
  payload: {
    title_zh: string;
    reactant_smiles: string;
    product_smiles: string;
    reagents: string;
    conditions: string;
    mechanism_id: string | null;
    force_llm?: boolean;
  },
  onProgress?: (p: ProgressStage) => void
): Promise<{ matched: boolean; mechanism?: MechanismDetail; message_zh?: string }> {
  return streamSsePost("./api/synthesis/step-mechanism/stream", payload, onProgress);
}

export function previewMolecule(query: string): Promise<MoleculePreview> {
  return jsonFetch<MoleculePreview>("./api/molecule/preview", {
    method: "POST",
    body: JSON.stringify({ query }),
  });
}

export async function suggestCompounds(query: string): Promise<CompoundSuggestion[]> {
  const res = await jsonFetch<{ items: CompoundSuggestion[] }>(
    `./api/compounds/suggest?q=${encodeURIComponent(query)}`
  );
  return res.items;
}

export function getProviderConfig(): Promise<ProviderConfig> {
  return jsonFetch<ProviderConfig>("./api/provider/config");
}

export function updateProviderConfig(payload: {
  mode: "local" | "llm_hybrid";
  provider_name: string;
  base_url: string;
  model: string;
  api_key?: string;
  clear_api_key?: boolean;
}): Promise<ProviderConfig> {
  return jsonFetch<ProviderConfig>("./api/provider/config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function testProviderConnectivity(payload: {
  base_url?: string;
  model?: string;
  api_key?: string;
}): Promise<ConnectivityTestResult> {
  return jsonFetch<ConnectivityTestResult>("./api/provider/test", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchProviderModels(payload: {
  base_url?: string;
  api_key?: string;
}): Promise<string[]> {
  const res = await jsonFetch<{ models: string[] }>("./api/provider/models", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return res.models || [];
}

export async function fetchDevTraces(limit = 50): Promise<DevTraceEntry[]> {
  const res = await jsonFetch<{ traces: DevTraceEntry[] }>(`./api/dev/traces?limit=${limit}`);
  return res.traces || [];
}

export async function clearDevTraces(): Promise<void> {
  await jsonFetch<{ ok: boolean }>("./api/dev/traces", { method: "DELETE" });
}
