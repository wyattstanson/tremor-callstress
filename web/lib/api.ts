/* Typed client for the FastAPI service in platform_api/.
   Shapes mirror platform_api/service.py. Requests go to /api/* and Next
   rewrites them to the backend, so there are no absolute URLs in components. */

export type BandKey = "calm" | "composed" | "elevated" | "strained" | "acute";

export interface WindowResult {
  label: string;
  window: string;
  n: number;
  spearman_rho: number;
  spearman_p: number;
  permutation_p: number;
  top_tercile_car: number;
  bottom_tercile_car: number;
  spread: number;
  is_placebo: boolean;
  significant: boolean;
}

export interface CallRow {
  call_id: string;
  ticker: string;
  call_date: string;
  /** Trading day the market could first react; an after-close call shifts to
   *  the next session, so this is not always call_date. */
  event_day: string;
  timing: string;
  composite: number;
  channels: Record<string, number>;
  n_features_used: number;
  band_key: BandKey;
  band_label: string;
  percentile: number;
  /** null means the window could not be computed, which is not the same as 0%. */
  returns: Record<string, number | null>;
}

export interface Panel {
  verdict: string;
  headline: string;
  detail: string;
  n_calls: number;
  n_companies: number;
  n_tests: number;
  min_calls_required: number;
  cleared_floor: boolean;
  caveats: string[];
  windows: WindowResult[];
  rows: CallRow[];
  excluded: { call_id: string; ticker: string; ceo: string; reason: string }[];
  generated_at: string;
}

export interface ConnectorHealth {
  name: string;
  ok: boolean;
  detail: string;
  version: string | null;
}

export interface Utterance {
  start: number;
  end: number;
  text: string;
  words: { text: string; start: number; end: number; probability: number | null }[];
}

export interface Transcript {
  model: string;
  language: string | null;
  duration_s: number;
  audio_sha256: string;
  n_utterances: number;
  n_words: number;
  utterances: Utterance[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = ((await res.json()) as { detail?: string }).detail ?? detail;
    } catch {
      /* a non-JSON error body is still an error; keep the status text */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const getPanel = () => get<Panel>("/api/panel");
export const getHealth = () =>
  get<{ ok: boolean; connectors: ConnectorHealth[]; error?: string }>("/api/health");
export const getMarket = (ticker: string, start: string, end: string) =>
  get<{ ticker: string; points: { date: string; close: number }[] }>(
    `/api/market/${encodeURIComponent(ticker)}?start=${start}&end=${end}`,
  );

export async function transcribe(file: File): Promise<Transcript> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch("/api/transcribe", { method: "POST", body });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = ((await res.json()) as { detail?: string }).detail ?? detail;
    } catch {
      /* keep the status text */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as Transcript;
}

/** Percent, signed, for display. Returns a dash for a window that has no value. */
export function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return `${v >= 0 ? "+" : ""}${(v * 100).toFixed(digits)}%`;
}

export function moveClass(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "flat";
  if (v > 0.0005) return "up";
  if (v < -0.0005) return "down";
  return "flat";
}

/**
 * Length and offset for a bar centred on zero.
 *
 * Mirrors _signed_bar in callstress/report.py: the composite is a z-score, so
 * zero is the panel mean and a bar growing from the floor would assert a
 * calibrated scale the number does not have.
 */
export function signedBar(value: number, peak: number): { width: number; left: number } {
  if (peak <= 0) return { width: 0, left: 50 };
  const half = Math.min(Math.abs(value) / peak, 1) * 50;
  return value >= 0 ? { width: half, left: 50 } : { width: half, left: 50 - half };
}
