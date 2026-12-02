"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useReducedMotion } from "motion/react";
import CandleChart from "@/components/CandleChart";
import BandBurst from "@/components/launchpad/BandBurst";
import Calendar from "@/components/launchpad/Calendar";
import CarHeat from "@/components/launchpad/CarHeat";
import Clocks, { CmdClock } from "@/components/launchpad/Clocks";
import Des from "@/components/launchpad/Des";
import Issuers, { type Series } from "@/components/launchpad/Issuers";
import QuoteMonitor from "@/components/launchpad/QuoteMonitor";
import RankTiles from "@/components/launchpad/RankTiles";
import Scatter from "@/components/launchpad/Scatter";
import Win, { Opts } from "@/components/launchpad/Win";
import { mergeCandles, sessionState, type Candle } from "@/lib/candles";
import {
  ApiError,
  getCandles,
  getIntraday,
  getTape,
  type CallRow,
  type Panel,
  type Quote,
} from "@/lib/api";
import { WINDOWS, chartStats, signed, stamp, type WindowKey } from "@/lib/launchpad";
import { FUNCTIONS, parseCommand, sortSecurities, wrapIndex, type Fn } from "@/lib/terminal";

/** Calendar days either side of the reaction day. ~3 trading weeks each way. */
const WINDOW_DAYS = 21;

/** How often the intraday series is re-fetched while the intraday tab is showing. */
const INTRADAY_POLL_MS = 15_000;

/** The tape moves slowly; daily closes change once a session. */
const TAPE_POLL_MS = 90_000;

/** Intraday bars kept on screen. A full session at 5m is 78. */
const MAX_BARS = 400;

/** Issuer histories requested at once. The API caches each, but the first
 *  visit after a cold start fetches them all from the market source. */
const SERIES_CONCURRENCY = 3;

type Tab = "EVENT" | "1D";

/** Which window each mnemonic brings up. GP and GIP share the chart. */
const WINDOW_OF: Record<Fn, string> = {
  GP: "gp",
  GIP: "gp",
  DES: "des",
  QM: "quo",
  WCLK: "clk",
  RANK: "rank",
  CAR: "car",
  SCAT: "sct",
  BAND: "band",
  ISS: "iss",
  EVT: "evt",
  MSG: "msg",
};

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
 * The market view as a terminal workspace: a command line, a tape, and two
 * screens of windows.
 *
 * WHAT IS ACTUALLY LIVE. The clocks, the tape and the intraday chart. The
 * tape re-reads every issuer's last close every ninety seconds; the
 * intraday tab polls five-minute bars every fifteen and merges them by
 * timestamp, so the bar still forming is replaced rather than duplicated.
 * When the exchange is shut the chart says CLOSED and the bars stop
 * changing, because they have. Nothing on this screen invents a tick to look
 * busy: a terminal that animates fake prices is worse than a still one.
 *
 * WHAT IS NOT HERE. No order entry, no bid and offer, no options, no
 * portfolio. The terminal this screen borrows its look from has them; this
 * project has no such data, and filling those windows with plausible
 * numbers would be the one unforgivable thing in a tool whose entire claim
 * is that it reports a null result honestly. Every window here draws from
 * the scored panel or from real daily and intraday prices.
 *
 * THE HONESTY RULE SURVIVES. The panel verdict closes the description
 * window, and the second screen is the study itself: the four rank tests,
 * the return heat table sorted by stress, the scatter and the sunburst, each
 * of which shows the absence of a pattern rather than asserting it.
 */
export default function MarketView({ panel }: { panel: Panel }) {
  const reduce = useReducedMotion();
  const securities = useMemo(() => sortSecurities(panel.rows), [panel.rows]);
  const issuers = useMemo(() => [...new Set(securities.map((r) => r.ticker))].sort(), [securities]);
  const latest = useMemo(() => {
    const out: Record<string, CallRow> = {};
    for (const r of securities) if (!out[r.ticker]) out[r.ticker] = r; // newest first per ticker
    return out;
  }, [securities]);
  const callDays = useMemo(() => {
    const out: Record<string, string[]> = {};
    for (const r of panel.rows) (out[r.ticker] ??= []).push(r.event_day);
    return out;
  }, [panel.rows]);

  const [index, setIndex] = useState(0);
  const [tab, setTab] = useState<Tab>("EVENT");
  const [load, setLoad] = useState<Load>({ kind: "idle" });
  const [bars, setBars] = useState<Candle[]>([]);
  const [session, setSession] = useState(sessionState(false, null, null));
  const [quotes, setQuotes] = useState<Quote[]>([]);
  const [fetchedAt, setFetchedAt] = useState<string | null>(null);
  const [series, setSeries] = useState<Record<string, Series>>({});
  const [line, setLine] = useState("");
  const [help, setHelp] = useState(false);
  const [log, setLog] = useState<LogLine[]>([]);
  const [win, setWin] = useState<WindowKey>("car_0_1");
  const [called, setCalled] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const calledTimer = useRef<number | undefined>(undefined);

  const call: CallRow | undefined = securities[wrapIndex(index, securities.length)];

  const say = useCallback((text: string, tone?: "err" | "ok") => {
    setLog((prev) =>
      [{ at: new Date().toLocaleTimeString("en-GB", { hour12: false }), text, tone }, ...prev].slice(0, 40),
    );
  }, []);

  const pickCall = useCallback(
    (callId: string) => {
      const i = securities.findIndex((r) => r.call_id === callId);
      if (i >= 0) setIndex(i);
    },
    [securities],
  );
  const pickIssuer = useCallback(
    (ticker: string) => {
      const r = latest[ticker];
      if (r) pickCall(r.call_id);
    },
    [latest, pickCall],
  );

  /** Bring a window into view and outline it for a moment. */
  const callUp = useCallback(
    (fn: Fn) => {
      if (fn === "GP") setTab("EVENT");
      if (fn === "GIP") setTab("1D");
      const id = WINDOW_OF[fn];
      document
        .getElementById(`lp-${id}`)
        ?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" });
      setCalled(id);
      window.clearTimeout(calledTimer.current);
      calledTimer.current = window.setTimeout(() => setCalled(null), 1400);
      say(`${fn}  ${FUNCTIONS[fn]}`, "ok");
    },
    [reduce, say],
  );
  useEffect(() => () => window.clearTimeout(calledTimer.current), []);

  /* ---- the tape ---------------------------------------------------- */
  useEffect(() => {
    let alive = true;
    const pull = async () => {
      try {
        const res = await getTape();
        if (!alive) return;
        setQuotes(res.quotes);
        setFetchedAt(res.fetched_at);
      } catch {
        /* the tiles keep their last values; the log is for the chart */
      }
    };
    void pull();
    const t = setInterval(pull, TAPE_POLL_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  /* ---- issuer histories, for the small multiples ------------------- */
  useEffect(() => {
    let alive = true;
    const first = panel.rows.reduce((m, r) => (r.event_day < m ? r.event_day : m), "9999-12-31");
    const start = shift(first, -30);
    const end = new Date().toISOString().slice(0, 10);
    const queue = [...issuers];
    const worker = async () => {
      while (alive && queue.length) {
        const t = queue.shift()!;
        try {
          const res = await getCandles(t, start, end);
          if (alive) setSeries((s) => ({ ...s, [t]: res.candles }));
        } catch {
          if (alive) setSeries((s) => ({ ...s, [t]: "error" }));
        }
      }
    };
    void Promise.all(Array.from({ length: SERIES_CONCURRENCY }, worker));
    return () => {
      alive = false;
    };
  }, [issuers, panel.rows]);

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
          say(`${call.ticker} US Equity  GP  ${res.candles.length} daily bars around ${stamp(call.event_day)}`, "ok");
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
            `${call.ticker} US Equity  GIP  ${res.candles.length} 5m bars · ${res.live ? "live" : "session closed"}`,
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

  /* ---- the command line --------------------------------------------- */
  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const cmd = parseCommand(line, securities);
    setLine("");
    if (cmd.kind === "noop") return;
    if (cmd.kind === "help") return setHelp((h) => !h);
    if (cmd.kind === "move") return setIndex((i) => wrapIndex(i + cmd.delta, securities.length));
    if (cmd.kind === "error") return say(cmd.message, "err");
    if (cmd.kind === "fn") return callUp(cmd.fn);
    pickCall(cmd.callId);
    if (cmd.fn) callUp(cmd.fn);
  };

  const cancel = (focus = true) => {
    setLine("");
    setHelp(false);
    if (focus) input.current?.focus();
  };

  /* ---- the function keys ---------------------------------------------
     Each key on the bar is also a button, because a phone has no F1 and
     no arrow keys: without these, help, the range switch and stepping
     through calls were keyboard-only. A key pressed from the bar brings
     the chart into view, since that is where its effect shows. */
  const showChart = () =>
    document.getElementById("lp-gp")?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  const toggleHelp = (scroll: boolean) => {
    if (!help && scroll) showChart();
    setHelp(!help);
  };
  const toggleRange = (scroll: boolean) => {
    if (scroll) showChart();
    setTab((t) => (t === "1D" ? "EVENT" : "1D"));
  };
  const step = (delta: number) => setIndex((i) => wrapIndex(i + delta, securities.length));
  const go = () => {
    // With a line typed, GO runs it. With none, there is nothing to run, so
    // it takes the user to the command line instead (and a phone's keyboard).
    if (line.trim()) input.current?.form?.requestSubmit();
    else input.current?.focus();
  };

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      step(event.key === "ArrowDown" ? 1 : -1);
    }
    if (event.key === "F1") {
      event.preventDefault();
      toggleHelp(false);
    }
    if (event.key === "F2") {
      event.preventDefault();
      toggleRange(false);
    }
    if (event.key === "Escape") cancel();
  };

  const quote = quotes.find((q) => q.ticker === call?.ticker);
  // The intraday chart measures today against yesterday's close, which the
  // tape gives as last minus the session's change. Without a quote there is
  // no reference, and the chart falls back to the session's own open rather
  // than guessing one.
  const priorClose = quote?.last != null && quote.change != null ? quote.last - quote.change : null;
  const stats = chartStats(bars);
  const asOf = quotes.find((q) => q.as_of)?.as_of;
  const result = panel.windows.find((w) => w.window === WINDOWS.find((x) => x.key === win)!.bracket);
  const fnNow: Fn = tab === "EVENT" ? "GP" : "GIP";

  const winOpts = WINDOWS.map((w) => ({ id: w.key, text: w.short }));

  return (
    <div className="view lpview">
      <div className="lp" onKeyDown={onKeyDown}>
        {/* ---- command line ---- */}
        <form className="lp-cmd" onSubmit={submit}>
          <span className="lp-cmd__sec" aria-label={call ? `Loaded: ${call.ticker} US Equity` : "No security"}>
            <b>{call ? `${call.ticker} US` : "—"}</b>
            <span className="lp-key lp-key--sector">Equity</span>
            <span className="lp-cmd__fn">{fnNow}</span>
          </span>
          <input
            ref={input}
            className="lp-cmd__in"
            value={line}
            onChange={(e) => setLine(e.target.value)}
            placeholder="UNH US Equity GP · MCD Q1 · DES · HELP"
            aria-label="Terminal command"
            autoComplete="off"
            spellCheck={false}
          />
          <button type="submit" className="lp-key lp-key--go">
            GO
          </button>
          <button type="button" className="lp-key lp-key--cancel" onClick={() => cancel()}>
            Cancel
          </button>
          <CmdClock />
        </form>

        <Tape quotes={quotes} />

        {/* ---- screen 1: the market ---- */}
        <div className="lp-screen lp-screen--mkt" id="lp-screen-1">
          <Win id="clk" fn="WCLK" title="World clocks" label="World clocks" called={called === "clk"}>
            <Clocks />
          </Win>

          <Win
            id="quo"
            fn="QM"
            title="Quote monitor"
            label="Quote monitor"
            meta={asOf ? `Last close ${stamp(asOf)} · re-read 90s` : "Loading…"}
            called={called === "quo"}
          >
            <QuoteMonitor issuers={issuers} quotes={quotes} latest={latest} active={call?.ticker} onPick={pickIssuer} />
          </Win>

          <Win
            id="gp"
            fn={fnNow}
            title={
              <>
                <b>{call ? `${call.ticker} US Equity` : "No security"}</b>{" "}
                {tab === "EVENT" ? "Price chart" : "Intraday chart"}
              </>
            }
            label="Price chart"
            called={called === "gp"}
            tools={
              <Opts
                value={tab}
                onChange={setTab}
                label="Chart range"
                options={[
                  { id: "EVENT", text: "Event ±21D" },
                  { id: "1D", text: "Intraday 5M" },
                ]}
              />
            }
            meta={
              tab === "1D" ? (
                <span className={`lp-state lp-state--${session.label.toLowerCase()}`}>
                  <i aria-hidden="true" /> {session.label}
                  <em>{session.detail}</em>
                </span>
              ) : (
                "Daily · split-adjusted"
              )
            }
          >
            {help ? <HelpPanel /> : null}
            {stats ? (
              <dl className="gpl" aria-label="Chart statistics">
                <div>
                  <dt>
                    <i aria-hidden="true" /> Last price
                  </dt>
                  <dd>{stats.last.toFixed(2)}</dd>
                </div>
                <div>
                  <dt>High {tab === "EVENT" ? "on" : "at"} {stamp(stats.highAt)}</dt>
                  <dd>{stats.high.toFixed(2)}</dd>
                </div>
                <div>
                  <dt>Average</dt>
                  <dd>{stats.average.toFixed(2)}</dd>
                </div>
                <div>
                  <dt>Low {tab === "EVENT" ? "on" : "at"} {stamp(stats.lowAt)}</dt>
                  <dd>{stats.low.toFixed(2)}</dd>
                </div>
              </dl>
            ) : null}
            {load.kind === "loading" ? <p className="lp-note">Loading bars…</p> : null}
            {load.kind === "error" ? <p className="lp-note lp-note--err">{load.detail}</p> : null}
            {bars.length > 1 && call ? (
              <CandleChart
                candles={bars}
                ticker={call.ticker}
                eventDay={tab === "EVENT" ? call.event_day : null}
                previousClose={tab === "1D" ? priorClose : null}
                live={tab === "1D" && session.live}
                height={300}
                label={
                  tab === "EVENT"
                    ? `${call.ticker} daily bars, three trading weeks either side of ${call.event_day}. ` +
                      `Split- and dividend-adjusted; the CALL rule marks the first session that could ` +
                      `price the call. Raw prices, not market-adjusted: the panel's abnormal return ` +
                      `subtracts the benchmark, this chart does not.`
                    : `${call.ticker} five-minute bars from the latest session, re-read every ${
                        INTRADAY_POLL_MS / 1000
                      }s. ${session.live ? "The last bar is still forming." : `Not live: ${session.detail}.`}`
                }
              />
            ) : null}
          </Win>

          <Win id="msg" fn="MSG" title="Messages" label="Messages" called={called === "msg"}>
            <div className="lp-log" aria-live="polite">
              {log.length === 0 ? <p className="lp-log__idle">Type a ticker and press GO.</p> : null}
              {log.map((l, i) => (
                <p key={`${l.at}-${i}`}>
                  <span className="t">{l.at}</span> <span className={l.tone}>{l.text}</span>
                </p>
              ))}
            </div>
          </Win>

          <Win
            id="des"
            fn="DES"
            title={
              <>
                <b>{call ? `${call.ticker} US Equity` : "—"}</b> Description
              </>
            }
            label="Description"
            meta={call ? callLabelShort(call) : undefined}
            called={called === "des"}
          >
            {call ? <Des call={call} quote={quote} panel={panel} /> : null}
          </Win>
        </div>

        {/* ---- screen 2: the study ---- */}
        <div className="lp-screen lp-screen--study" id="lp-screen-2">
          <Win
            id="rank"
            fn="RANK"
            title="Rank tests · does stress order the reaction?"
            label="Rank tests"
            meta={`${panel.n_calls} calls · ${panel.n_companies} issuers · ${panel.n_tests} tests`}
            called={called === "rank"}
          >
            <RankTiles windows={panel.windows} />
          </Win>

          <Win
            id="car"
            fn="CAR"
            title="Abnormal return monitor · sorted by stress"
            label="Abnormal return monitor"
            meta="Market-adjusted"
            called={called === "car"}
          >
            <CarHeat rows={panel.rows} active={call?.call_id} onPick={pickCall} />
          </Win>

          <Win
            id="sct"
            fn="SCAT"
            title="Stress against abnormal return"
            label="Stress against abnormal return"
            called={called === "sct"}
            tools={<Opts value={win} onChange={setWin} label="Return window" options={winOpts} />}
          >
            <Scatter rows={panel.rows} win={win} result={result} active={call?.call_id} onPick={pickCall} />
          </Win>

          <Win
            id="band"
            fn="BAND"
            title="Panel by stress band"
            label="Panel by stress band"
            meta={WINDOWS.find((w) => w.key === win)!.long}
            called={called === "band"}
          >
            <BandBurst rows={panel.rows} win={win} active={call?.call_id} onPick={pickCall} />
          </Win>

          <Win
            id="iss"
            fn="ISS"
            title="Issuers · daily close"
            label="Issuers, daily close"
            meta={
              <>
                <i className="lp-tick" aria-hidden="true" /> scored call
              </>
            }
            called={called === "iss"}
          >
            <Issuers issuers={issuers} series={series} callDays={callDays} active={call?.ticker} onPick={pickIssuer} />
          </Win>

          <Win
            id="evt"
            fn="EVT"
            title="Earnings calls scored"
            label="Earnings calls scored"
            meta={`${panel.rows.length} calls`}
            called={called === "evt"}
          >
            <Calendar rows={panel.rows} active={call?.call_id} onPick={pickCall} />
          </Win>
        </div>

        {/* ---- function keys ---- */}
        <footer className="lp-foot">
          <div className="lp-foot__keys" role="group" aria-label="Function keys">
            <button type="button" aria-pressed={help} onClick={() => toggleHelp(true)}>
              <kbd>F1</kbd> Help
            </button>
            <button type="button" onClick={() => toggleRange(true)}>
              <kbd>F2</kbd> {tab === "EVENT" ? "Intraday" : "Event"}
            </button>
            <button type="button" aria-label="Previous call" onClick={() => step(-1)}>
              <kbd>↑</kbd>
            </button>
            <button type="button" aria-label="Next call" onClick={() => step(1)}>
              <kbd>↓</kbd> Select
            </button>
            <button type="button" onClick={go}>
              <kbd className="k-go">Enter</kbd> Go
            </button>
            <button type="button" onClick={() => cancel(false)}>
              <kbd className="k-cancel">Esc</kbd> Cancel
            </button>
          </div>
          <nav className="lp-foot__pages" aria-label="Workspace screens">
            <a href="#lp-screen-1" onClick={(e) => jump(e, "lp-screen-1", reduce)}>
              <span>1)</span> Market
            </a>
            <a href="#lp-screen-2" onClick={(e) => jump(e, "lp-screen-2", reduce)}>
              <span>2)</span> Study
            </a>
          </nav>
          <span className="lp-foot__end">
            {panel.n_calls} calls · {panel.n_companies} issuers · scored blind
            {fetchedAt ? ` · prices via Yahoo Finance, delayed` : ""}
          </span>
        </footer>
      </div>
    </div>
  );
}

/** Scroll to a screen without writing its id into the hash, which routes views. */
function jump(event: React.MouseEvent, id: string, reduce: boolean | null) {
  event.preventDefault();
  document.getElementById(id)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
}

function callLabelShort(call: CallRow): string {
  const m = /_q([1-4])-(\d{4})$/i.exec(call.call_id);
  return m ? `Q${m[1]} ${m[2]} · stress ${signed(call.composite)}` : call.call_id;
}

/**
 * The quote strip.
 *
 * Duplicated once and translated across its own width so the loop has no
 * seam. The copy is aria-hidden: a screen reader should hear the issuers
 * once, not twice, and not again every eighty seconds.
 */
function Tape({ quotes }: { quotes: Quote[] }) {
  const good = quotes.filter((q) => q.last != null);
  return (
    <div className="lp-tape">
      <span className="lp-tape__lab">{good.length ? `${good.length} issuers · last close` : "Tape"}</span>
      <div className="lp-tape__win">
        <div className="lp-tape__run" style={{ animationDuration: `${Math.max(40, good.length * 5)}s` }}>
          {[0, 1].map((copy) => (
            <ul className="lp-tape__list" key={copy} aria-hidden={copy === 1 ? true : undefined}>
              {good.map((q) => {
                const dir = (q.change_pct ?? 0) > 0 ? "up" : (q.change_pct ?? 0) < 0 ? "down" : "flat";
                return (
                  <li key={`${copy}-${q.ticker}`}>
                    <b>{q.ticker}</b>
                    <span className="lp-tape__px">{q.last!.toFixed(2)}</span>
                    <span className={dir}>
                      {dir === "up" ? "▲" : dir === "down" ? "▼" : "■"} {signed(q.change_pct ?? 0)}%
                    </span>
                  </li>
                );
              })}
              {quotes
                .filter((q) => q.error)
                .map((q) => (
                  <li key={`${copy}-err-${q.ticker}`} className="lp-tape__bad">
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
    <div className="lp-help" role="dialog" aria-label="Commands">
      <div className="lp-help__h">Commands · F1 to close</div>
      <dl>
        <dt>UNH</dt>
        <dd>most recent call for that security</dd>
        <dt>UNH Q2</dt>
        <dd>that quarter</dd>
        <dt>UNH US Equity DES</dt>
        <dd>load it, then open a window</dd>
        <dt>NEXT · PREV</dt>
        <dd>move the selection (or ↑ ↓)</dd>
        {(Object.keys(FUNCTIONS) as Fn[]).map((fn) => (
          <div key={fn} className="lp-help__fn">
            <dt>{fn}</dt>
            <dd>{FUNCTIONS[fn]}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
