// Typed client for the IntelliRoute FastAPI backend (reached through the Vite proxy at /api).

export type Complexity = 'low' | 'medium' | 'high';
export type Preference = 'balanced' | 'cost' | 'quality' | 'speed' | 'tokens';

export interface Candidate {
  model_id: string;
  display_name: string;
  provider: string;
  tier: number;
  local: boolean;
  available: boolean;
  unavailable_reason: string;
  expected_quality: number;
  est_input_tokens: number;
  est_output_tokens: number;
  est_cost_usd: number;
  est_latency_ms: number;
  latency_source: string;
  score: number | null;
  eligible: boolean;
  status: string;
}

export interface Routing {
  recommended_model: string | null;
  complexity: Complexity;
  preference: Preference;
  weights: { quality: number; cost: number; latency: number };
  min_quality: number;
  reason: string;
  candidates: Candidate[];
  routing_ms?: number;
  ideal_model?: string | null;
  ideal_unavailable_reason?: string;
}

export interface CacheHit {
  kind: 'exact' | 'semantic';
  similarity: number;
  source_prompt_id: number;
  source_response_id: number;
  source_prompt: string;
  model_id: string;
  age_minutes: number;
  preview: string;
}

export interface Analysis {
  prompt_id: number;
  input_mode: 'text' | 'voice';
  original_text: string;
  english_text: string;
  language: { code: string; name: string; detection_method: string };
  translation: { applied: boolean; model: string | null };
  complexity: {
    label: Complexity;
    confidence: number;
    probabilities: Record<Complexity, number>;
    classifier: string;
  };
  timings: Record<string, number>;
  warnings: string[];
  routing: Routing;
  cache: CacheHit | null;
}

export interface ModelSummary {
  id: string;
  display_name: string;
  provider: string;
  local: boolean;
  tier: number;
  available: boolean;
  unavailable_reason: string;
}

export interface Answer {
  response_id: number;
  prompt_id: number;
  attempt_no: number;
  model: ModelSummary;
  route_reason: string;
  was_recommended: boolean;
  text: string;
  response_language: string;
  translated_text: string | null;
  finish_reason: string | null;
  usage: {
    input_tokens: number;
    output_tokens: number;
    cost_usd: number;
    baseline_cost_usd: number;
    latency_ms: number;
    translation_ms: number | null;
  };
  cache?: { source_response_id: number; similarity: number; avoided_cost_usd: number };
  failed_attempts: { model_id: string; display_name: string; error: string }[];
  warnings: string[];
}

export interface FeedbackResult {
  response_id: number;
  feedback: 'satisfied' | 'not_satisfied';
  next_model: ModelSummary | null;
  alternatives: ModelSummary[];
}

export interface Budget {
  spent_usd: number;
  limit_usd: number;
  fraction: number;
  alert_fraction: number;
  status: 'ok' | 'warning' | 'exceeded' | 'unlimited' | string;
}

export interface Health {
  status: string;
  sarvam_configured: boolean;
  budget: Budget;
  cache_enabled: boolean;
  models: { id: string; display_name: string; available: boolean; reason: string }[];
}

export interface Language {
  code: string;
  name: string;
}

export interface Transcript {
  transcript: string;
  language_code: string | null;
  language_name: string | null;
  latency_ms: number;
}

export interface AnalyticsRequest {
  response_id: number;
  prompt_id: number;
  created_at: string;
  attempt_no: number;
  model_id: string;
  provider: string;
  route_reason: string;
  status: string;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  baseline_cost_usd: number | null;
  latency_ms: number | null;
  feedback: string | null;
  error: string | null;
  complexity: Complexity;
  language_code: string;
  input_mode: string;
  preference: string;
  original_text: string;
}

export interface Analytics {
  summary: {
    prompts: number;
    answered_prompts: number;
    model_calls: number;
    failed_calls: number;
    fallbacks: number;
    cache_hits: number;
    cache_hit_rate: number | null;
    total_cost_usd: number;
    baseline_cost_usd: number;
    cost_saving: number | null;
    input_tokens: number;
    output_tokens: number;
    avg_latency_ms: number | null;
    p95_latency_ms: number | null;
    satisfaction_rate: number | null;
    rated_answers: number;
    escalation_rate: number | null;
    override_rate: number | null;
    avg_classification_ms: number | null;
    avg_routing_ms: number | null;
    max_decision_ms: number | null;
  };
  budget: Budget;
  by_model: {
    model_id: string;
    calls: number;
    failures: number;
    cost_usd: number;
    input_tokens: number;
    output_tokens: number;
    satisfied: number;
    not_satisfied: number;
    cache_hits: number;
    avg_latency_ms: number | null;
    p95_latency_ms: number | null;
  }[];
  by_complexity: Record<Complexity, number>;
  timeline: { prompt_id: number; time: string; intelliroute_usd: number; baseline_usd: number }[];
  requests: AnalyticsRequest[];
}

export interface HistoryResponse {
  id: number;
  attempt_no: number;
  model_id: string;
  route_reason: string;
  status: string;
  response_text: string | null;
  translated_text: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  latency_ms: number | null;
  feedback: string | null;
  error: string | null;
  created_at: string;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  input_mode: string;
  original_text: string;
  language_code: string;
  english_text: string;
  complexity: Complexity;
  confidence: number;
  recommended_model: string | null;
  preference: string;
  routing: Routing;
  responses: HistoryResponse[];
}

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError('Cannot reach the IntelliRoute backend. Is it running?');
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    if (res.status === 502 && detail.startsWith('502')) {
      detail = 'Cannot reach the IntelliRoute backend. Is it running?';
    }
    throw new ApiError(detail);
  }
  return res.json() as Promise<T>;
}

const post = <T>(path: string, body: unknown) =>
  request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

export const api = {
  health: () => request<Health>('/health'),
  languages: () => request<{ default: string; languages: Language[] }>('/languages'),
  analyze: (text: string, sourceLanguage: string, preference: Preference, inputMode: 'text' | 'voice') =>
    post<Analysis>('/analyze/text', {
      text,
      source_language: sourceLanguage,
      preference,
      input_mode: inputMode,
    }),
  transcribe: (audio: Blob, languageCode: string) => {
    const form = new FormData();
    form.append('file', audio, 'prompt.wav');
    form.append('language_code', languageCode);
    return request<Transcript>('/transcribe', { method: 'POST', body: form });
  },
  reroute: (promptId: number, preference: Preference) =>
    post<{ prompt_id: number; routing: Routing }>(`/prompts/${promptId}/route`, { preference }),
  generate: (promptId: number, modelId: string, responseLanguage: string, routeReason?: string) =>
    post<Answer>('/generate', {
      prompt_id: promptId,
      model_id: modelId,
      response_language: responseLanguage,
      ...(routeReason ? { route_reason: routeReason } : {}),
    }),
  useCache: (promptId: number, hit: CacheHit, responseLanguage: string) =>
    post<Answer>('/cache/use', {
      prompt_id: promptId,
      source_response_id: hit.source_response_id,
      similarity: hit.similarity,
      response_language: responseLanguage,
    }),
  feedback: (responseId: number, satisfied: boolean, comment: string) =>
    post<FeedbackResult>(`/responses/${responseId}/feedback`, { satisfied, comment: comment || null }),
  analytics: () => request<Analytics>('/analytics'),
  history: (params: { q?: string; complexity?: string; model_id?: string; feedback?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') qs.set(k, String(v));
    });
    return request<{ results: HistoryItem[] }>(`/history?${qs.toString()}`);
  },
};
