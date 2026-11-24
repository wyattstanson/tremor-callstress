"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import PriceChart, { type Point } from "@/components/PriceChart";
import { ApiError, getMarket, moveClass, pct, type CallRow, type Panel } from "@/lib/api";

/** Calendar days either side of the reaction day. ~3 trading weeks each way. */
const WINDOW_DAYS = 21;

function shift(iso: string, days: number): string {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

type Load =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ready"; points: Point[] }
  | { kind: "error"; detail: string };

/**
 * Price around a single call, next to what the score said about it.
 *
 * The honest framing matters here more than anywhere else in the app. This
 * view puts a stress reading beside a price move, which is exactly the
 * juxtaposition a reader will over-interpret, so the panel states the verdict
 * next to every chart: across 32 calls the score did not rank these moves
 * better than chance. One call that happens to line up is an anecdote, and the
 * page says so rather than letting the chart imply otherwise.
 */
export default function MarketView({ panel }: { panel: Panel }) {
  const [callId, setCallId] = useState<string>(() => panel.rows[0]?.call_id ?? "");
  const [load, setLoad] = useState<Load>({ kind: "idle" });

  const call: CallRow | undefined = useMemo(
    () => panel.rows.find((r) => r.call_id === callId),
    [panel.rows, callId],
  );

  const fetchSeries = useCallback(async (row: CallRow) => {
    setLoad({ kind: "loading" });
    try {
      const res = await getMarket(
        row.ticker,
        shift(row.event_day, -WINDOW_DAYS),
        shift(row.event_day, WINDOW_DAYS),
      );
      setLoad({ kind: "ready", points: res.points });
    } catch (err) {
      setLoad({
        kind: "error",
        detail:
          err instanceof ApiError
            ? `${err.message} (HTTP ${err.status})`
            : "could not reach the market route",
      });
    }
  }, []);

  useEffect(() => {
    if (call) void fetchSeries(call);
  }, [call, fetchSeries]);

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Market</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            What the price did
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Live from yfinance, fetched only after every score already existed. Pick a
            call to see the days around it.
          </p>

          <div style={{ marginTop: "var(--space-8)", display: "flex", gap: "var(--space-4)", flexWrap: "wrap", alignItems: "center" }}>
            <label className="label" htmlFor="call-select">
              Call
            </label>
            <select
              id="call-select"
              value={callId}
              onChange={(e) => setCallId(e.target.value)}
              style={{
                background: "var(--surface-raised)",
                border: "1px solid var(--border-strong)",
                borderRadius: "var(--radius-sm)",
                color: "var(--ink-hi)",
                padding: "10px var(--space-4)",
                font: "inherit",
                minWidth: "18rem",
              }}
            >
              {panel.rows.map((r) => (
                <option key={r.call_id} value={r.call_id}>
                  {r.ticker} — {r.call_id} ({r.band_label})
                </option>
              ))}
            </select>
          </div>

          {call ? (
            <>
              <div className="strip" style={{ marginTop: "var(--space-8)" }}>
                <Stat
                  label="Stress"
                  value={`${call.composite >= 0 ? "+" : ""}${call.composite.toFixed(3)}`}
                  foot={`${call.band_label} — ${call.percentile.toFixed(0)}th percentile of this panel`}
                />
                <Stat
                  label="Reaction day"
                  value={call.event_day.slice(5)}
                  foot={`call ${call.call_date.slice(5)}, ${call.timing.replace("_", " ")}`}
                />
                {Object.entries(call.returns)
                  .filter(([k]) => k !== "car_pre")
                  .slice(0, 2)
                  .map(([k, v]) => (
                    <Stat
                      key={k}
                      label={k.replace("car_", "CAR ")}
                      value={pct(v)}
                      foot="abnormal, benchmark subtracted"
                      tone={moveClass(v)}
                    />
                  ))}
              </div>

              <div className="card" style={{ marginTop: "var(--space-8)" }}>
                {load.kind === "loading" ? (
                  <p className="note">Fetching {call.ticker} prices…</p>
                ) : null}
                {load.kind === "error" ? (
                  <p className="note" style={{ color: "var(--signal-miss)" }}>
                    {load.detail}
                  </p>
                ) : null}
                {load.kind === "ready" ? (
                  <PriceChart
                    points={load.points}
                    eventDay={call.event_day}
                    ticker={call.ticker}
                  />
                ) : null}
              </div>

              <div
                className="card"
                style={{ marginTop: "var(--space-6)", borderColor: "var(--border-strong)" }}
              >
                <span className="label">Read this with the verdict</span>
                <p className="note" style={{ marginTop: "var(--space-3)" }}>
                  {panel.verdict} One call lining up with its score is an anecdote;
                  across all {panel.n_calls} the score did not rank these moves better
                  than chance.
                </p>
              </div>
            </>
          ) : null}
        </div>
      </section>
    </div>
  );
}

function Stat({
  label,
  value,
  foot,
  tone,
}: {
  label: string;
  value: string;
  foot: string;
  tone?: string;
}) {
  return (
    <div className="stat">
      <span className="label stat__label">{label}</span>
      <span className={`data-lg stat__value mono-nums ${tone ?? ""}`}>{value}</span>
      <span className="caption stat__foot">{foot}</span>
    </div>
  );
}
