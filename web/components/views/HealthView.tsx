"use client";

import { useEffect, useState } from "react";
import { getHealth, type ConnectorHealth } from "@/lib/api";

/**
 * The five model boundaries, probed live.
 *
 * This view exists because "the models are integrated" is a claim, and a claim
 * about software should be checkable from inside it. Each probe reports the
 * installed version without loading weights, so the page stays fast and an
 * absent dependency reads as a clear failure rather than a hang.
 */
export default function HealthView() {
  const [state, setState] = useState<
    { kind: "loading" } | { kind: "ready"; rows: ConnectorHealth[]; ok: boolean } | { kind: "error"; detail: string }
  >({ kind: "loading" });

  useEffect(() => {
    let cancelled = false;
    getHealth()
      .then((r) => {
        if (!cancelled) setState({ kind: "ready", rows: r.connectors, ok: r.ok });
      })
      .catch((e: unknown) => {
        if (!cancelled) {
          setState({ kind: "error", detail: e instanceof Error ? e.message : "probe failed" });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Stack</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            Five boundaries, probed live
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Every external dependency this project crosses, with the installed version.
            Probing is cheap on purpose: nothing here downloads a model.
          </p>

          <div className="card" style={{ marginTop: "var(--space-8)" }}>
            {state.kind === "loading" ? <p className="note">Probing…</p> : null}

            {state.kind === "error" ? (
              <p className="note" style={{ color: "var(--signal-miss)" }}>
                {state.detail}. Is the API running on port 8000?
              </p>
            ) : null}

            {state.kind === "ready"
              ? state.rows.map((row) => (
                  <div className="health__row" key={row.name}>
                    <span
                      className="health__dot"
                      style={{
                        background: row.ok ? "var(--signal-hit)" : "var(--signal-miss)",
                      }}
                      aria-hidden="true"
                    />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div className="data-md">{row.name}</div>
                      <div className="caption" style={{ marginTop: 2 }}>
                        {row.detail}
                      </div>
                    </div>
                    <span className="data-sm" style={{ color: "var(--ink-lo)" }}>
                      {row.version ? `v${row.version}` : "—"}
                    </span>
                  </div>
                ))
              : null}
          </div>

          <p className="caption" style={{ marginTop: "var(--space-5)" }}>
            Whisper transcribes, librosa extracts the voice features, FinBERT scores
            tone, yfinance supplies prices — and prices are fetched only after every
            score already exists.
          </p>
        </div>
      </section>
    </div>
  );
}
