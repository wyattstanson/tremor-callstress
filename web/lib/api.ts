/* Typed client for the FastAPI service in platform_api/.
   Shapes mirror platform_api/service.py. Requests go to /api/* and Next
   rewrites them to the backend, so there are no absolute URLs in components. */

import type { Candle } from "@/lib/candles";

export type { Candle };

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
  get<{ ok: boolean; connectors: ConnectorHealth[]; error?: string; public?: boolean }>(
    "/api/health",
  );
export const getMarket = (ticker: string, start: string, end: string) =>
  get<{ ticker: string; points: { date: string; close: number }[] }>(
    `/api/market/${encodeURIComponent(ticker)}?start=${start}&end=${end}`,
  );

export interface CandleSeries {
  ticker: string;
  interval: string;
  candles: Candle[];
}

export interface IntradaySeries extends CandleSeries {
  session_date: string | null;
  last_bar_at: string | null;
  age_seconds: number | null;
  /** Read off the newest bar's age by the backend, not from a market calendar. */
  live: boolean;
}

export interface Quote {
  ticker: string;
  last?: number;
  change?: number;
  change_pct?: number | null;
  as_of?: string;
  /** Set when this one symbol failed; the rest of the strip still renders. */
  error?: string;
}

export const getCandles = (ticker: string, start: string, end: string) =>
  get<CandleSeries>(
    `/api/candles/${encodeURIComponent(ticker)}?start=${start}&end=${end}`,
  );

export const getIntraday = (ticker: string, interval = "5m", period = "1d") =>
  get<IntradaySeries>(
    `/api/intraday/${encodeURIComponent(ticker)}?interval=${interval}&period=${period}`,
  );

export const getTape = () =>
  get<{ quotes: Quote[]; fetched_at: string }>("/api/tape");

export interface Mode {
  /** True on the hosted build, where the compute-spending routes are off. */
  public: boolean;
  transcription: boolean;
  detail: string;
}

export const getMode = () => get<Mode>("/api/mode");

/* ---- live microphone ---------------------------------------------------- */

export interface Acoustics {
  seconds: number;
  level_dbfs: number;
  peak_dbfs: number;
  f0_median_hz: number | null;
  f0_iqr_hz: number | null;
  f0_method: string | null;
  voiced_fraction: number;
  silent_fraction: number;
}

export interface ListenStart {
  session_id: string;
  sample_rate: number;
  chunk_seconds: number;
  format: string;
  max_seconds: number;
}

export interface ListenChunk {
  elapsed_s: number;
  text: string;
  acoustics: Acoustics;
  /** A chunk that failed to transcribe; the session carries on. */
  error?: string;
}

export interface ListenStop {
  session_id: string;
  duration_s: number;
  acoustics: Acoustics;
  note: string;
}

async function post<T>(path: string, body?: BodyInit, type?: string): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    body,
    headers: type ? { "Content-Type": type } : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = ((await res.json()) as { detail?: string }).detail ?? detail;
    } catch {
      /* keep the status text */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const listenStart = () => post<ListenStart>("/api/listen/start");
export const listenChunk = (id: string, pcm: ArrayBuffer) =>
  post<ListenChunk>(
    `/api/listen/${encodeURIComponent(id)}/chunk`,
    pcm,
    "application/octet-stream",
  );
export const listenStop = (id: string) =>
  post<ListenStop>(`/api/listen/${encodeURIComponent(id)}/stop`);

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
