"use client";

import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { getHealth, type ConnectorHealth } from "@/lib/api";
import PageHead from "@/components/PageHead";
import Reveal, { EASE } from "@/components/motion/Reveal";

/**
 * The five model boundaries, probed live, in the order the pipeline crosses
 * them.
 *
 * This view exists because "the models are integrated" is a claim, and a
 * claim about software should be checkable from inside it. Each probe
 * reports the installed version without loading weights, so the page stays
 * fast and an absent dependency reads as a clear failure rather than a hang.
 *
 * THE RAIL. These are stages, they run in an order, and the last one is the
 * only one that touches a price. A line runs down through all five and
 * draws itself in on arrival; each stage is a node on it, filled when it
 * answered and hollow when it did not. The market stage is the largest
 * node, because the whole study rests on it running last.
 *
 * ABSENT ON PURPOSE. On the hosted build four of the five are not
 * installed, deliberately. Painting those red would make a correct
 * deployment look broken, so there they are drawn as "not installed",
 * neutral, and red is kept for the case where absence is a fault: a local
 * run where a model that should be there is not.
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

type RowState = "ok" | "absent" | "down";

export default function HealthView() {
  const reduce = useReducedMotion();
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
  const isPublic = state.kind === "ready" && state.isPublic;
  const rowState = (r: ConnectorHealth): RowState => (r.ok ? "ok" : isPublic ? "absent" : "down");

  const summary =
    state.kind !== "ready"
      ? null
      : down.length === 0
        ? `All ${rows.length} boundaries answered.`
        : isPublic
          ? `${rows.length - down.length} of ${rows.length} installed on this hosted build: ${rows
              .filter((r) => r.ok)
              .map((r) => r.name)
              .join(", ")}.`
          : `${down.length} of ${rows.length} did not answer: ${down.map((d) => d.name).join(", ")}.`;

  return (
    <div className="view">
      <PageHead
        seed={37}
        frame={{ origin: "30% 100%", zoom: 2.3 }}
        eyebrow="Stack · five boundaries"
        title="Five boundaries, probed live"
        lede={
          <p>
            Every external dependency this project crosses, in the order the pipeline crosses it,
            with the version actually installed. Probing is cheap on purpose: nothing here
            downloads a model.
          </p>
        }
      >
        {summary ? (
          <p className={down.length && !isPublic ? "probe__summary probe__summary--bad" : "probe__summary"}>
            {isPublic ? <span className="tag">Hosted build</span> : null}
            {summary}
          </p>
        ) : null}
      </PageHead>

      <section className="workband">
        <div className="inner">
          {/* Only when something is actually missing: a public build run
              on a machine that has the models would otherwise say "not
              installed here" directly under "all 5 answered". */}
          {isPublic && down.length > 0 ? (
            <Reveal>
              <p className="probe__note">
                The transcription and acoustic models are not installed here, because the routes
                that load them are disabled: an open Whisper endpoint spends the host&rsquo;s CPU on
                anyone who asks. The Live page transcribes in your browser instead, on your own
                device. Every score shown elsewhere in this platform was computed before this
                container existed, by the full stack, and shipped here as data.
              </p>
            </Reveal>
          ) : null}

          <div className="rail">
            <motion.span
              className="rail__line"
              aria-hidden="true"
              initial={reduce ? false : { scaleY: 0 }}
              animate={{ scaleY: state.kind === "ready" ? 1 : 0.15 }}
              transition={{ duration: 1.6, ease: EASE }}
            />
            <ol className="rail__list">
              {state.kind === "loading"
                ? ORDER.map((stage, i) => (
                    <li className="stage stage--wait" key={stage} aria-hidden="true">
                      <span className="stage__node" />
                      <span className="stage__n mono-nums">{String(i + 1).padStart(2, "0")}</span>
                      <span className="stage__body">
                        <span className="skel skel--title" />
                        <span className="skel skel--line" />
                      </span>
                    </li>
                  ))
                : null}

              {rows.map((row, i) => {
                const key = stageKey(row.name);
                const s = rowState(row);
                return (
                  <Reveal
                    as="li"
                    key={row.name}
                    delay={0.2 + i * 0.12}
                    className={`stage stage--${s}${key === "market" ? " stage--market" : ""}`}
                  >
                    <span className="stage__node" aria-hidden="true" />
                    <span className="stage__n mono-nums">{String(i + 1).padStart(2, "0")}</span>
                    <span className="stage__body">
                      <span className="stage__name">
                        {row.name}
                        {key === "market" ? <em className="stage__flag">reads prices</em> : null}
                      </span>
                      <span className="stage__role">{ROLE[key] ?? "—"}</span>
                      <span className="stage__detail">{row.detail}</span>
                    </span>
                    <span className="stage__ver">
                      <span className="stage__state">
                        {s === "ok" ? "answered" : s === "absent" ? "not installed" : "did not answer"}
                      </span>
                      <span className="mono-nums">{row.version ? `v${row.version}` : "—"}</span>
                    </span>
                  </Reveal>
                );
              })}
            </ol>
          </div>

          {state.kind === "error" ? (
            <p className="note probe__err">
              {state.detail}. The API serves this probe, so start it with{" "}
              <code className="data-md">python scripts/run_platform.py</code> and reload.
            </p>
          ) : null}

          <Reveal className="argument">
            <p className="argument__lead">The order is the argument.</p>
            <p className="argument__rest">
              Whisper transcribes, librosa measures the voice, FinBERT scores the tone, and only
              then does yfinance supply a price. Every stress score in this panel was computed
              before the last stage ran.
            </p>
          </Reveal>
        </div>
      </section>
    </div>
  );
}
