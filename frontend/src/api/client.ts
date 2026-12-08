import type {
  DetectionRecord,
  FrameAnalysisResponse,
  HealthResponse,
  HistoryQueryFilters,
  PredictFrameOptions,
  RuntimeConfig,
  SampleFrameItem,
} from "./types";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export function getApiBaseUrl(): string {
  const envUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (envUrl && envUrl.trim().replace(/\/+$/, "")) || DEFAULT_API_BASE;
}

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Keep status text fallback
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(baseUrl = getApiBaseUrl()): Promise<HealthResponse> {
  const resp = await fetch(`${baseUrl}/health`);
  return parseJsonOrThrow<HealthResponse>(resp);
}

export async function fetchConfig(baseUrl = getApiBaseUrl()): Promise<RuntimeConfig> {
  const resp = await fetch(`${baseUrl}/config`);
  return parseJsonOrThrow<RuntimeConfig>(resp);
}

export async function updateConfig(
  payload: RuntimeConfig,
  baseUrl = getApiBaseUrl(),
): Promise<RuntimeConfig> {
  const resp = await fetch(`${baseUrl}/config`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<RuntimeConfig>(resp);
}

export async function resetMonitor(baseUrl = getApiBaseUrl()): Promise<void> {
  const resp = await fetch(`${baseUrl}/monitor/reset`, { method: "POST" });
  await parseJsonOrThrow<{ status: string }>(resp);
}

export async function fetchHistory(
  filters: HistoryQueryFilters = {},
  baseUrl = getApiBaseUrl(),
): Promise<DetectionRecord[]> {
  const params = new URLSearchParams();
  if (filters.priorityOnly) params.set("priority_only", "true");
  if (filters.label) params.set("label", filters.label);
  if (filters.status) params.set("status", filters.status);
  if (filters.search) params.set("search", filters.search);
  if (filters.limit) params.set("limit", String(filters.limit));

  const qs = params.toString();
  const resp = await fetch(`${baseUrl}/history${qs ? `?${qs}` : ""}`);
  return parseJsonOrThrow<DetectionRecord[]>(resp);
}

export async function clearHistory(baseUrl = getApiBaseUrl()): Promise<void> {
  const resp = await fetch(`${baseUrl}/history`, { method: "DELETE" });
  await parseJsonOrThrow<{ status: string }>(resp);
}

export function getHistoryExportUrl(
  filters: HistoryQueryFilters = {},
  baseUrl = getApiBaseUrl(),
): string {
  const params = new URLSearchParams();
  if (filters.priorityOnly) params.set("priority_only", "true");
  if (filters.label) params.set("label", filters.label);
  if (filters.status) params.set("status", filters.status);
  if (filters.search) params.set("search", filters.search);
  const qs = params.toString();
  return `${baseUrl}/history/export${qs ? `?${qs}` : ""}`;
}

export async function fetchSamples(baseUrl = getApiBaseUrl()): Promise<SampleFrameItem[]> {
  const resp = await fetch(`${baseUrl}/samples`);
  return parseJsonOrThrow<SampleFrameItem[]>(resp);
}

export function getSampleFrameUrl(sampleId: string, baseUrl = getApiBaseUrl()): string {
  return `${baseUrl}/samples/${encodeURIComponent(sampleId)}/frame`;
}

export async function fetchSampleBlob(
  sampleId: string,
  baseUrl = getApiBaseUrl(),
): Promise<Blob> {
  const resp = await fetch(getSampleFrameUrl(sampleId, baseUrl));
  if (!resp.ok) {
    throw new Error(`Failed to fetch sample frame (${resp.status})`);
  }
  return resp.blob();
}

export async function predictFrame(
  frameBlob: Blob,
  options: PredictFrameOptions = {},
  baseUrl = getApiBaseUrl(),
): Promise<FrameAnalysisResponse> {
  const params = new URLSearchParams();
  if (options.includeComparison) params.set("include_comparison", "true");
  if (options.includePreprocessed) params.set("include_preprocessed", "true");
  if (options.includeStats) params.set("include_stats", "true");
  if (options.source) params.set("source", options.source);
  if (options.simulateLabel) params.set("simulate_label", options.simulateLabel);
  if (options.roiHint) params.set("roi_hint", options.roiHint);

  const form = new FormData();
  form.append("file", frameBlob, "frame.jpg");

  const qs = params.toString();
  const resp = await fetch(`${baseUrl}/predict/frame${qs ? `?${qs}` : ""}`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<FrameAnalysisResponse>(resp);
}
