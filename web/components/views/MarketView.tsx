"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PriceChart from "@/components/PriceChart";
import type { Point } from "@/lib/chart";
import { ApiError, getMarket, moveClass, pct, type CallRow, type Panel } from "@/lib/api";
import { parseCommand, sortSecurities, wrapIndex } from "@/lib/terminal";

/** Calendar days either side of the reaction day. ~3 trading weeks each way. */
const WINDOW_DAYS = 21;

function shift(iso: string, days: number): string {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

interface LogLine {
  at: string;
  text: string;
  tone?: "err" | "ok";
}

type Load =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ready"; points: Point[] }
  | { kind: "error"; detail: string };

/**
 * The market view as a terminal.
 *
 * Keyboard-first on purpose: a ticker is four characters, and typing it beats
 * hunting a dropdown of 32 entries. Arrow keys walk the securities list, the
 * command line takes `AAPL`, `AAPL Q3` or a call id, and a trailing GO is
 * accepted because that is how people type into these things.
 *
 * It stays in Tremor's palette rather than going amber-on-black. The design
 * system already calls for a near-black terminal canvas and mono numerals for
 * every measured quantity, so this is a tighter reading of the system, not a
 * second visual language.
 *
 * The honesty rule from the previous design survives: the verdict sits in the
 * status pane beside every chart, because a stress reading next to a price
 * move is exactly the juxtaposition a reader over-reads.
 */
export default function MarketView({ panel }: { panel: Panel }) {
  const securities = useMemo(() => sortSecurities(panel.rows), [panel.rows]);
  const [index, setIndex] = useState(0);
  const [load, setLoad] = useState<Load>({ kind: "idle" });
  const [line, setLine] = useState("");
  const [help, setHelp] = useState(false);
  const [log, setLog] = useState<LogLine[]>([]);
  const [clock, setClock] = useState("--:--:--");
  const input = useRef<HTMLInputElement>(null);

  const call: CallRow | undefined = securities[wrapIndex(index, securities.length)];

  const say = useCallback((text: string, tone?: "err" | "ok") => {
    setLog((prev) =>
      [{ at: new Date().toLocaleTimeString([], { hour12: false }), text, tone }, ...prev].slice(0, 40),
    );
  }, []);

  useEffect(() => {
    const t = setInterval(
      () => setClock(new Date().toLocaleTimeString([], { hour12: false })),
      1000,
    );
    setClock(new Date().toLocaleTimeString([], { hour12: false }));
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (!call) return;
    let cancelled = false;
    setLoad({ kind: "loading" });
    getMarket(call.ticker, shift(call.event_day, -WINDOW_DAYS), shift(call.event_day, WINDOW_DAYS))
      .then((res) => {
        if (cancelled) return;
        setLoad({ kind: "ready", points: res.points });
        say(`${call.ticker} ${res.points.length} sessions loaded`, "ok");
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const detail =
          err instanceof ApiError ? `${err.message} (${err.status})` : "market route unreachable";
        setLoad({ kind: "error", detail });
        say(`${call.ticker} ${detail}`, "err");
      });
    return () => {
      cancelled = true;
    };
  }, [call, say]);

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const cmd = parseCommand(line, securities);
    setLine("");
    if (cmd.kind === "noop") return;
    if (cmd.kind === "help") {
      setHelp((h) => !h);
      return;
    }
    if (cmd.kind === "move") {
      setIndex((i) => wrapIndex(i + cmd.delta, securities.length));
      return;
    }
    if (cmd.kind === "error") {
      say(cmd.message, "err");
      return;
    }
    const target = securities.findIndex((r) => r.call_id === cmd.callId);
    if (target >= 0) setIndex(target);
  };

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setIndex((i) => wrapIndex(i + (event.key === "ArrowDown" ? 1 : -1), securities.length));
    }
    if (event.key === "F1") {
      event.preventDefault();
      setHelp((h) => !h);
    }
    if (event.key === "Escape") setHelp(false);
  };

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Market</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            What the price did
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Live from yfinance, fetched only after every score already existed. Type a
            ticker, or walk the list with the arrow keys.
          </p>

          <div className="term" style={{ marginTop: "var(--space-8)" }} onKeyDown={onKeyDown}>
            <form className="term__cmd" onSubmit={submit}>
              <span className="term__prompt" aria-hidden="true">
                TREMOR&gt;
              </span>
              <input
                ref={input}
                className="term__input"
                value={line}
                onChange={(e) => setLine(e.target.value)}
                placeholder="AAPL  ·  MCD Q1  ·  HELP"
                aria-label="Terminal command"
                autoComplete="off"
                spellCheck={false}
              />
              <span className="term__clock">{clock}</span>
            </form>

            <div className="term__body">
              <div className="term__pane" role="listbox" aria-label="Securities">
                <div className="term__head">Securities · {securities.length}</div>
                {securities.map((r, i) => (
                  <button
                    key={r.call_id}
                    type="button"
                    role="option"
                    aria-selected={i === wrapIndex(index, securities.length)}
                    className="term__row"
                    onClick={() => setIndex(i)}
                  >
                    <span className="term__tick">{r.ticker}</span>
                    <span style={{ color: `var(--stress-${r.band_key})` }}>
                      {r.composite >= 0 ? "+" : ""}
                      {r.composite.toFixed(2)}
                    </span>
                  </button>
                ))}
              </div>

              <div className="term__pane term__pane--center">
                {help ? (
                  <div className="term__help">
                    <div className="term__head" style={{ position: "static" }}>
                      Commands
                    </div>
                    <dl className="term__kv">
                      <dt>AAPL</dt>
                      <dd>most recent call for that security</dd>
                      <dt>AAPL Q3</dt>
                      <dd>that quarter</dd>
                      <dt>aapl_q3-2026</dt>
                      <dd>an exact call id</dd>
                      <dt>NEXT / PREV</dt>
                      <dd>move the selection</dd>
                      <dt>&uarr; &darr;</dt>
                      <dd>walk the list</dd>
                      <dt>F1 / ?</dt>
                      <dd>this panel</dd>
                    </dl>
                  </div>
                ) : null}

                <div className="term__head" style={{ position: "static" }}>
                  {call ? `${call.ticker} · ${call.call_id}` : "no security"}
                </div>

                {load.kind === "loading" ? <p className="note">loading prices…</p> : null}
                {load.kind === "error" ? (
                  <p className="note" style={{ color: "var(--signal-miss)" }}>
                    {load.detail}
                  </p>
                ) : null}
                {load.kind === "ready" && call ? (
                  <PriceChart points={load.points} eventDay={call.event_day} ticker={call.ticker} />
                ) : null}

                <div className="term__log" aria-live="polite">
                  {log.map((l, i) => (
                    <p key={`${l.at}-${i}`}>
                      <span className="t">{l.at}</span>{" "}
                      <span className={l.tone}>{l.text}</span>
                    </p>
                  ))}
                </div>
              </div>

              <div className="term__pane">
                <div className="term__head">Readout</div>
                {call ? (
                  <dl className="term__kv">
                    <dt>SECURITY</dt>
                    <dd>{call.ticker}</dd>
                    <dt>CALL</dt>
                    <dd>{call.call_date.slice(5)}</dd>
                    <dt>REACTION</dt>
                    <dd>{call.event_day.slice(5)}</dd>
                    <dt>TIMING</dt>
                    <dd>{call.timing.replace("_", " ")}</dd>
                    <dt>STRESS</dt>
                    <dd style={{ color: `var(--stress-${call.band_key})` }}>
                      {call.composite >= 0 ? "+" : ""}
                      {call.composite.toFixed(3)}
                    </dd>
                    <dt>BAND</dt>
                    <dd>{call.band_label}</dd>
                    <dt>PCTILE</dt>
                    <dd>{call.percentile.toFixed(0)}</dd>
                    {Object.entries(call.returns).map(([k, v]) => (
                      <PairRow key={k} label={k.replace("car_", "").toUpperCase()} value={v} />
                    ))}
                  </dl>
                ) : null}

                <div className="term__head" style={{ marginTop: "var(--space-5)", position: "static" }}>
                  Panel verdict
                </div>
                <p style={{ color: "var(--ink-mid)", margin: 0 }}>{panel.headline}</p>
                <p style={{ color: "var(--ink-lo)", marginTop: "var(--space-2)" }}>
                  One call lining up is an anecdote; across all {panel.n_calls} the score
                  did not rank these moves better than chance.
                </p>
              </div>
            </div>

            <div className="term__fkeys">
              <span>
                <b>F1</b> HELP
              </span>
              <span>
                <b>&uarr;&darr;</b> SELECT
              </span>
              <span>
                <b>ENTER</b> RUN
              </span>
              <span>
                <b>ESC</b> CLOSE
              </span>
              <span style={{ marginLeft: "auto" }}>
                {panel.n_calls} CALLS · {panel.n_companies} ISSUERS · SCORED BLIND
              </span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

function PairRow({ label, value }: { label: string; value: number | null }) {
  return (
    <>
      <dt>{label}</dt>
      <dd className={moveClass(value)}>{pct(value)}</dd>
    </>
  );
}
