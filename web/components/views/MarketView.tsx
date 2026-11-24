"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import CandleChart from "@/components/CandleChart";
import { mergeCandles, sessionState, type Candle } from "@/lib/candles";
import {
  ApiError,
  getCandles,
  getIntraday,
  getTape,
  moveClass,
  pct,
  type CallRow,
  type Panel,
  type Quote,
} from "@/lib/api";
import { parseCommand, sortSecurities, wrapIndex } from "@/lib/terminal";

/** Calendar days either side of the reaction day. ~3 trading weeks each way. */
const WINDOW_DAYS = 21;

/** How often the intraday series is re-fetched while the 1D tab is showing. */
const INTRADAY_POLL_MS = 15_000;

/** The tape moves slowly; daily closes change once a session. */
const TAPE_POLL_MS = 90_000;

/** Intraday bars kept on screen. A full session at 5m is 78. */
const MAX_BARS = 400;

type Tab = "1D" | "EVENT";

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
  | { kind: "ready" }
  | { kind: "error"; detail: string };

/**
 * The market view as a working terminal.
 *
 * WHAT IS ACTUALLY LIVE. The clock, the tape and the 1D chart. The tape
 * re-reads every issuer's last close every ninety seconds; the 1D tab polls
 * five-minute bars every fifteen and merges them by timestamp, so the bar
 * still forming is replaced rather than duplicated. When the exchange is
 * shut, the strip says CLOSED and the bars stop changing, because they have.
 * Nothing on this screen invents a tick to look busy — a terminal that
 * animates fake prices is worse than a still one.
 *
 * WHAT IS NOT HERE. No options chain, no P/E, no portfolio, no buy and sell.
 * The reference terminal has them; this project has no such data, and filling
 * those panels with plausible numbers would be the one unforgivable thing in
 * a tool whose entire claim is that it reports a null result honestly.
 *
 * THE HONESTY RULE SURVIVES. The panel verdict sits beside every chart. A
 * stress reading next to a price move is exactly the juxtaposition a reader
 * over-reads, so the "this did not predict anything" line is never more than
 * one glance away from the number that looks like it did.
 */
export default function MarketView({ panel }: { panel: Panel }) {
  const securities = useMemo(() => sortSecurities(panel.rows), [panel.rows]);
  const [index, setIndex] = useState(0);
  const [tab, setTab] = useState<Tab>("EVENT");
  const [load, setLoad] = useState<Load>({ kind: "idle" });
  const [bars, setBars] = useState<Candle[]>([]);
  const [session, setSession] = useState(sessionState(false, null, null));
  const [quotes, setQuotes] = useState<Quote[]>([]);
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

  /* ---- the tape ---------------------------------------------------- */
  useEffect(() => {
    let alive = true;
    const pull = async () => {
      try {
        const res = await getTape();
        if (alive) setQuotes(res.quotes);
      } catch {
        /* the strip simply keeps its last values; the log is for the chart */
      }
    };
    void pull();
    const t = setInterval(pull, TAPE_POLL_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  /* ---- the chart --------------------------------------------------- */
  useEffect(() => {
    if (!call) return;
    let alive = true;
    let timer: number | undefined;
    setBars([]);
    setLoad({ kind: "loading" });

    const fail = (err: unknown) => {
      if (!alive) return;
      const detail =
        err instanceof ApiError ? `${err.message} (${err.status})` : "market route unreachable";
      setLoad({ kind: "error", detail });
      say(`${call.ticker} ${detail}`, "err");
    };

    if (tab === "EVENT") {
      getCandles(call.ticker, shift(call.event_day, -WINDOW_DAYS), shift(call.event_day, WINDOW_DAYS))
        .then((res) => {
          if (!alive) return;
          setBars(res.candles);
          setLoad({ kind: "ready" });
          setSession(sessionState(false, null, null));
          say(`${call.ticker} ${res.candles.length} daily bars around ${call.event_day}`, "ok");
        })
        .catch(fail);
      return () => {
        alive = false;
      };
    }

    let first = true;
    const poll = async () => {
      try {
        const res = await getIntraday(call.ticker, "5m", "1d");
        if (!alive) return;
        setBars((held) => mergeCandles(held, res.candles, MAX_BARS));
        setSession(sessionState(res.live, res.age_seconds, res.last_bar_at));
        setLoad({ kind: "ready" });
        if (first) {
          first = false;
          say(
            `${call.ticker} ${res.candles.length} 5m bars · ${res.live ? "live" : "session closed"}`,
            "ok",
          );
        }
      } catch (err) {
        if (first) fail(err);
      }
    };
    void poll();
    timer = window.setInterval(poll, INTRADAY_POLL_MS);
    return () => {
      alive = false;
      if (timer) window.clearInterval(timer);
    };
  }, [call, tab, say]);

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const cmd = parseCommand(line, securities);
    setLine("");
    if (cmd.kind === "noop") return;
    if (cmd.kind === "help") return setHelp((h) => !h);
    if (cmd.kind === "move") {
      return setIndex((i) => wrapIndex(i + cmd.delta, securities.length));
    }
    if (cmd.kind === "error") return say(cmd.message, "err");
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
    if (event.key === "F2") {
      event.preventDefault();
      setTab((t) => (t === "1D" ? "EVENT" : "1D"));
    }
    if (event.key === "Escape") setHelp(false);
  };

  const quote = quotes.find((q) => q.ticker === call?.ticker);

  // The intraday chart measures today against yesterday's close, which the
  // tape gives as last minus the session's change. Without a quote there is
  // no reference, and the chart falls back to the session's own open rather
  // than guessing one.
  const priorClose =
    quote?.last != null && quote.change != null ? quote.last - quote.change : null;

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner inner--wide">
          <div className="term" onKeyDown={onKeyDown}>
            <Tape quotes={quotes} session={session} />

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
              <span className="term__clock" aria-label="Local time">
                {clock}
              </span>
            </form>

            <div className="term__body">
              {/* ---- securities ---- */}
              <div className="term__pane" role="listbox" aria-label="Securities">
                <div className="term__head">Securities · {securities.length}</div>
                {securities.map((r, i) => {
                  const q = quotes.find((x) => x.ticker === r.ticker);
                  return (
                    <button
                      key={r.call_id}
                      type="button"
                      role="option"
                      aria-selected={i === wrapIndex(index, securities.length)}
                      className="term__row"
                      onClick={() => setIndex(i)}
                    >
                      <span className="term__tick">{r.ticker}</span>
                      <span className="term__rowq">
                        {q?.change_pct != null ? (
                          <span className={moveClass(q.change_pct / 100)}>
                            {q.change_pct >= 0 ? "+" : ""}
                            {q.change_pct.toFixed(2)}%
                          </span>
                        ) : (
                          <span className="term__dim">—</span>
                        )}
                      </span>
                      <span style={{ color: `var(--stress-${r.band_key})` }}>
                        {r.composite >= 0 ? "+" : ""}
                        {r.composite.toFixed(2)}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* ---- chart ---- */}
              <div className="term__pane term__pane--center">
                {help ? <HelpPanel /> : null}

                <div className="term__chead">
                  <span className="term__head term__head--inline">
                    {call ? `${call.ticker} · ${call.call_id}` : "no security"}
                  </span>
                  <div className="term__tabs" role="tablist" aria-label="Chart range">
                    {(["EVENT", "1D"] as Tab[]).map((t) => (
                      <button
                        key={t}
                        type="button"
                        role="tab"
                        aria-selected={tab === t}
                        className="term__tab"
                        onClick={() => setTab(t)}
                      >
                        {t === "EVENT" ? "EVENT ±21D" : "1D · 5M"}
                      </button>
                    ))}
                  </div>
                  {tab === "1D" ? (
                    <span className={`term__state term__state--${session.label.toLowerCase()}`}>
                      <i aria-hidden="true" /> {session.label}
                      <em>{session.detail}</em>
                    </span>
                  ) : null}
                </div>

                {load.kind === "loading" ? <p className="note">loading bars…</p> : null}
                {load.kind === "error" ? (
                  <p className="note" style={{ color: "var(--signal-miss)" }}>
                    {load.detail}
                  </p>
                ) : null}
                {bars.length > 1 && call ? (
                  <CandleChart
                    candles={bars}
                    ticker={call.ticker}
                    eventDay={tab === "EVENT" ? call.event_day : null}
                    previousClose={tab === "1D" ? priorClose : null}
                    live={tab === "1D" && session.live}
                    height={330}
                    label={
                      tab === "EVENT"
                        ? `${call.ticker} daily bars, three trading weeks either side of ${call.event_day}. ` +
                          `Split- and dividend-adjusted closes; the CALL rule marks the first session that ` +
                          `could price the call. Raw prices, not market-adjusted — the panel's abnormal ` +
                          `return subtracts the benchmark, this chart does not.`
                        : `${call.ticker} five-minute bars from the latest session, re-read every ${
                            INTRADAY_POLL_MS / 1000
                          }s. ` +
                          `${session.live ? "The last bar is still forming." : `Not live: ${session.detail}.`}`
                    }
                  />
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

              {/* ---- readout ---- */}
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
                    <dt>LAST</dt>
                    <dd>{quote?.last != null ? quote.last.toFixed(2) : "—"}</dd>
                    <dt>CHG</dt>
                    <dd className={moveClass((quote?.change_pct ?? 0) / 100)}>
                      {quote?.change_pct != null
                        ? `${quote.change_pct >= 0 ? "+" : ""}${quote.change_pct.toFixed(2)}%`
                        : "—"}
                    </dd>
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

                <div className="term__head term__head--spaced">Channels</div>
                {call ? (
                  <dl className="term__kv">
                    {Object.entries(call.channels).map(([k, v]) => (
                      <ChannelRow key={k} label={k} value={v} />
                    ))}
                  </dl>
                ) : null}

                <div className="term__head term__head--spaced">Panel verdict</div>
                <p className="term__verdict">{panel.headline}</p>
                <p className="term__verdictfoot">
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
                <b>F2</b> RANGE
              </span>
              <span>
                <b>&uarr;&darr;</b> SELECT
              </span>
              <span>
                <b>ENTER</b> RUN
              </span>
              <span className="term__fkeys__end">
                {panel.n_calls} CALLS · {panel.n_companies} ISSUERS · SCORED BLIND
              </span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

/**
 * The quote strip.
 *
 * Duplicated once and translated across its own width so the loop has no
 * seam. The copy is aria-hidden: a screen reader should hear the issuers
 * once, not twice, and should not hear them again every eighty seconds, so
 * the strip as a whole is a list with a static label.
 */
function Tape({
  quotes,
  session,
}: {
  quotes: Quote[];
  session: ReturnType<typeof sessionState>;
}) {
  const good = quotes.filter((q) => q.last != null);
  return (
    <div className="tape">
      <span className={`tape__state tape__state--${session.label.toLowerCase()}`}>
        <i aria-hidden="true" />
        {good.length ? `${good.length} ISSUERS` : "TAPE"}
      </span>
      <div className="tape__win">
        <div className="tape__run" style={{ animationDuration: `${Math.max(40, good.length * 4)}s` }}>
          {[0, 1].map((copy) => (
            <ul className="tape__list" key={copy} aria-hidden={copy === 1 ? true : undefined}>
              {good.map((q) => (
                <li key={`${copy}-${q.ticker}`}>
                  <b>{q.ticker}</b>
                  <span className="tape__px">{q.last!.toFixed(2)}</span>
                  <span className={moveClass((q.change_pct ?? 0) / 100)}>
                    {(q.change_pct ?? 0) >= 0 ? "+" : ""}
                    {(q.change_pct ?? 0).toFixed(2)}%
                  </span>
                </li>
              ))}
              {quotes
                .filter((q) => q.error)
                .map((q) => (
                  <li key={`${copy}-err-${q.ticker}`} className="tape__bad">
                    <b>{q.ticker}</b>
                    <span>no data</span>
                  </li>
                ))}
            </ul>
          ))}
        </div>
      </div>
    </div>
  );
}

function HelpPanel() {
  return (
    <div className="term__help">
      <div className="term__head term__head--inline">Commands</div>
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
        <dt>F2</dt>
        <dd>daily event window / live 5m</dd>
      </dl>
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

/** A within-call channel difference: Q&A minus prepared, in z-units. */
function ChannelRow({ label, value }: { label: string; value: number }) {
  return (
    <>
      <dt>{label.replace(/_/g, " ").toUpperCase()}</dt>
      <dd className="mono-nums">
        {value >= 0 ? "+" : ""}
        {value.toFixed(2)}
      </dd>
    </>
  );
}
