export interface ChapterMeta {
  chapter_num: number;
  title: string;
  subtitle: string;
}

export interface CatalogReactionSummary {
  id: string;
  code: string;
  chapter_num: number;
  chapter_title: string;
  family: string;
  name_zh: string;
  name_en: string;
  reagents: string;
  summary_zh: string;
  key_points: string[];
  is_named: boolean;
  step_count: number;
}

export interface CatalogResponse {
  chapters: ChapterMeta[];
  families: string[];
  reactions: CatalogReactionSummary[];
}

export interface MechanismStepView {
  step_index: number;
  title: string;
  conditions: string;
  explanation_zh: string;
  svg: string;
}

export interface MechanismDetail {
  id: string;
  code: string;
  name_zh: string;
  name_en: string;
  chapter: string;
  family: string;
  reagents: string;
  summary_zh: string;
  key_points: string[];
  steps: MechanismStepView[];
  overview_svg: string;
  source?: string;
  degraded?: boolean;
  degraded_notice_zh?: string;
}

export interface SuggestionItem {
  id: string;
  code: string;
  name_zh: string;
  name_en: string;
  reagents: string;
}

export interface PredictedPathwayView {
  pathway_id: string;
  is_primary: boolean;
  reaction_name_zh: string;
  reaction_name_en: string;
  chapter: string;
  family: string;
  reagents: string;
  klopman_salem_score: number;
  selectivity_type: string;
  selectivity_rationale_zh: string;
  major_product: {
    smiles: string;
    name_zh: string;
    formula: string;
    svg: string;
  };
  byproducts: string[];
  quantum_score_breakdown?: Record<string, number>;
  mechanism: MechanismDetail;
}

export type PredictionMode = "curated" | "pure_predict";

export interface ReactionPredictionSummary {
  prediction_mode?: PredictionMode;
  mode_warning_zh?: string;
  reactant: {
    smiles: string;
    name_zh: string;
    formula: string;
    svg: string;
  };
  conditions: string;
  major_product: {
    smiles: string;
    name_zh: string;
    formula: string;
    svg: string;
  };
  byproducts: string[];
  selectivity_type: string;
  selectivity_rationale_zh: string;
  pathways: PredictedPathwayView[];
}

export interface MechanismQueryResponse {
  matched: boolean;
  prediction_mode?: PredictionMode;
  mode_warning_zh?: string;
  prediction?: ReactionPredictionSummary | null;
  mechanism?: MechanismDetail;
  message_zh?: string;
  suggestions: SuggestionItem[];
}

export interface MoleculePreview {
  found: boolean;
  smiles: string;
  name_zh: string;
  formula: string;
  svg: string;
}

export interface CompoundSuggestion {
  name_zh: string;
  name_en: string;
  smiles: string;
}

export interface SynthesisStep {
  step_index: number;
  title_zh: string;
  reactant_smiles: string;
  reactant_name_zh: string;
  reactant_svg: string;
  product_smiles: string;
  product_name_zh: string;
  product_svg: string;
  reagents: string;
  conditions: string;
  rationale_zh: string;
  mechanism_id: string | null;
  can_expand_mechanism?: boolean;
  mechanism?: MechanismDetail | null;
  mechanism_error_zh?: string | null;
  tags: string[];
}

export interface SynthesisPlanResponse {
  found: boolean;
  source?: string;
  mechanisms_ready?: boolean;
  starting?: {
    smiles: string;
    name_zh: string;
    formula: string;
    svg: string;
  };
  target?: {
    smiles: string;
    name_zh: string;
    formula: string;
    svg: string;
  };
  summary_zh?: string;
  notes_zh?: string;
  applied_constraints?: string[];
  steps?: SynthesisStep[];
  error_zh?: string;
  examples?: { start: string; target: string; label: string }[];
}

export interface ProviderConfig {
  mode: "local" | "llm_hybrid";
  provider_name: string;
  base_url: string;
  model: string;
  api_key_set: boolean;
  api_key_hint: string;
  env_file: string;
}

export interface ConnectivityTestResult {
  ok: boolean;
  message_zh: string;
  latency_ms?: number | null;
  available_models?: string[];
}

export interface ProgressStage {
  stage: string;
  step: number;
  total: number;
}

export interface DevTraceEntry {
  id: string;
  timestamp: string;
  kind: string;
  title: string;
  status: string;
  latency_ms: number | null;
  endpoint: string;
  model: string;
  input_payload: unknown;
  raw_output: unknown;
  parsed_output: unknown;
  diagnostics: string[];
  meta: Record<string, unknown>;
}
