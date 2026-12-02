import type { Candle } from "@/lib/candles";
import { indicesOf, signedPct, sparkPath, stamp } from "@/lib/launchpad";

export type Series = Candle[] | "error" | undefined;

interface Props {
  issuers: string[];
  series: Record<string, Series>;
  /** Reaction days of each issuer's scored calls, to tick on its line. */
  callDays: Record<string, string[]>;
  active: string | undefined;
  onPick: (ticker: string) => void;
}

const W = 160;
const H = 44;
const INSET = 3;

/**
 * Small multiples: every issuer's daily close since spring, one white line
 * each, with an amber tick on every day a scored call was priced.
 *
 * Each line is scaled to its own range, so these compare shapes, not
 * levels; the percentage under each is the like-for-like number.
 */
export default function Issuers({ issuers, series, callDays, active, onPick }: Props) {
  return (
    <div className="iss">
      {issuers.map((t) => {
        const s = series[t];
        const on = t === active;
        const ok = Array.isArray(s) && s.length > 1;
        const closes = ok ? s.map((k) => k.c) : [];
        const first = ok ? s[0]! : null;
        const last = ok ? s[s.length - 1]! : null;
        const change = first && last ? last.c / first.c - 1 : null;
        const step = closes.length > 1 ? (W - INSET * 2) / (closes.length - 1) : 0;
        const marks = ok ? indicesOf(callDays[t] ?? [], s.map((k) => k.t)).filter((i) => i >= 0) : [];
        return (
          <button
            key={t}
            type="button"
            className={`spk${on ? " is-on" : ""}`}
            aria-pressed={on}
            onClick={() => onPick(t)}
            aria-label={
              ok && first && last && change !== null
                ? `${t}: ${first.c.toFixed(2)} on ${first.t} to ${last.c.toFixed(2)} on ${last.t}, ${signedPct(change)}. ${marks.length} scored calls marked.`
                : `${t}: ${s === "error" ? "no price data" : "loading"}`
            }
          >
            <span className="spk__top" aria-hidden="true">
              <b>{t}</b>
              <span>{last ? last.c.toFixed(2) : ""}</span>
            </span>
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="spk__svg" aria-hidden="true">
              <line x1={0} x2={W} y1={H / 2} y2={H / 2} className="spk__mid" />
              {marks.map((i) => (
                <line
                  key={i}
                  x1={INSET + i * step}
                  x2={INSET + i * step}
                  y1={0}
                  y2={H}
                  className="spk__mark"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              {ok ? (
                <path d={sparkPath(closes, W, H, INSET)} className="spk__line" vectorEffect="non-scaling-stroke" />
              ) : null}
            </svg>
            <span className="spk__foot" aria-hidden="true">
              {ok && first && change !== null ? (
                <>
                  <b className={change > 0 ? "up" : change < 0 ? "down" : "flat"}>{signedPct(change, 1)}</b>
                  <i>since {stamp(first.t)}</i>
                </>
              ) : (
                <i>{s === "error" ? "no data" : "loading…"}</i>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}
