"use client";

import { useEffect, useState } from "react";
import { getHealth, type ConnectorHealth } from "@/lib/api";

/**
 * The five model boundaries, probed live, in the order the pipeline crosses
 * them.
 *
 * This view exists because "the models are integrated" is a claim, and a
 * claim about software should be checkable from inside it. Each probe
 * reports the installed version without loading weights, so the page stays
 * fast and an absent dependency reads as a clear failure rather than a hang.
 *
 * It used to be five undifferentiated rows in one card, which said nothing
 * about the thing that actually matters here: these are stages, they run in
 * an order, and the last one is the only one that touches a price. The
 * numbered rail says that. The market stage is called out because the whole
 * study rests on it running last — a connector list that gave it the same
 * weight as the others was hiding the design.
 */

/** Pipeline order. A probe that is not in this list still renders, last. */
const ORDER = ["audio", "asr", "acoustic", "text", "market"];

/** What each stage is for, in the reader's terms rather than the module's. */
const ROLE: Record<string, string> = {
  audio: "decode to 16 kHz mono",
  asr: "speech to words with timings",
  acoustic: "pitch, jitter, shimmer, pauses",
  text: "financial tone per sentence",
  market: "prices, fetched only after every score exists",
};

function stageKey(name: string): string {
  return name.split(":")[0] ?? name;
}

function rank(name: string): number {
  const i = ORDER.indexOf(stageKey(name));
  return i === -1 ? ORDER.length : i;
}

export default function HealthView() {
  const [state, setState] = useState<
    | { kind: "loading" }
    | { kind: "ready"; rows: ConnectorHealth[]; ok: boolean; isPublic: boolean }
    | { kind: "error"; detail: string }
  >({ kind: "loading" });

  useEffect(() => {
    let cancelled = false;
    getHealth()
      .then((r) => {
        if (!cancelled) {
          setState({ kind: "ready", rows: r.connectors, ok: r.ok, isPublic: r.public === true });
        }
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

  const rows =
    state.kind === "ready" ? [...state.rows].sort((a, b) => rank(a.name) - rank(b.name)) : [];
  const down = rows.filter((r) => !r.ok);

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Stack</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            Five boundaries, probed live
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Every external dependency this project crosses, in the order the pipeline
            crosses it, with the version actually installed. Probing is cheap on
            purpose: nothing here downloads a model.
          </p>

          {state.kind === "ready" ? (
            <p
              className="probe__verdict"
              style={{
                color:
                  down.length && !state.isPublic
                    ? "var(--signal-miss)"
                    : down.length
                      ? "var(--ink-mid)"
                      : "var(--signal-hit)",
              }}
            >
              {down.length === 0
                ? `All ${rows.length} boundaries answered.`
                : `${down.length} of ${rows.length} did not answer: ${down
                    .map((d) => d.name)
                    .join(", ")}.`}
            </p>
          ) : null}

          {/* A red probe on the hosted build would be a lie by omission:
              those models are absent on purpose, because the routes that
              would load them are refused. Saying so turns a page that looks
              broken into one that explains the deployment. */}
          {state.kind === "ready" && state.isPublic ? (
            <p className="probe__note">
              This is the hosted build. The transcription and acoustic models are not
              installed, because the routes that load them are disabled — an open
              Whisper endpoint spends the host&rsquo;s CPU on anyone who asks. Every
              score shown elsewhere in this platform was computed before this
              container existed, by the full stack, and shipped here as data.
            </p>
          ) : null}

          <ol className="probe" style={{ marginTop: "var(--space-7)" }}>
            {state.kind === "loading"
              ? ORDER.map((stage, i) => (
                  <li className="probe__row probe__row--wait" key={stage} aria-hidden="true">
                    <span className="probe__n">{String(i + 1).padStart(2, "0")}</span>
                    <span className="probe__body">
                      <span className="skel skel--title" />
                      <span className="skel skel--line" />
                    </span>
                    <span className="skel skel--tag" />
                  </li>
                ))
              : null}

            {state.kind === "ready"
              ? rows.map((row, i) => {
                  const key = stageKey(row.name);
                  return (
                    <li
                      className={row.ok ? "probe__row" : "probe__row probe__row--down"}
                      key={row.name}
                    >
                      <span className="probe__n">{String(i + 1).padStart(2, "0")}</span>
                      <span className="probe__body">
                        <span className="probe__name">
                          {row.name}
                          {key === "market" ? (
                            <em className="probe__flag">reads prices</em>
                          ) : null}
                        </span>
                        <span className="probe__role">{ROLE[key] ?? "—"}</span>
                        <span className="probe__detail">{row.detail}</span>
                      </span>
                      <span className="probe__ver">
                        <span className="sr-only">{row.ok ? "answered" : "did not answer"}</span>
                        {row.version ? `v${row.version}` : "no version"}
                      </span>
                    </li>
                  );
                })
              : null}
          </ol>

          {state.kind === "error" ? (
            <p className="note probe__err">
              {state.detail}. The API serves this probe, so start it with{" "}
              <code className="data-md">python scripts/run_platform.py</code> and reload.
            </p>
          ) : null}

          <p className="probe__foot">
            The order is the argument. Whisper transcribes, librosa measures the voice,
            FinBERT scores the tone, and only then does yfinance supply a price. Every
            stress score in this panel was computed before the last stage ran.
          </p>
        </div>
      </section>
    </div>
  );
}
