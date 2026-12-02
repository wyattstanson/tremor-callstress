import type { CallRow, Quote } from "@/lib/api";
import { issuerName, signed, signedPct, splitPrice } from "@/lib/launchpad";

interface Props {
  issuers: string[];
  quotes: Quote[];
  /** Each issuer's most recent scored call. */
  latest: Record<string, CallRow>;
  active: string | undefined;
  onPick: (ticker: string) => void;
}

/**
 * One dealing tile per issuer: an orange header, the last close printed
 * large with its decimals raised, the session's change in a green or red
 * cell, and the issuer's latest stress reading underneath.
 *
 * The number is the LAST CLOSE, not a streaming bid. The tape re-reads it
 * every ninety seconds and the label says what it is, because a tile that
 * looks like a live quote and is not would be the first lie on the screen.
 * The selected issuer's price cell turns blue, as a selected row does
 * everywhere else in the workspace.
 */
export default function QuoteMonitor({ issuers, quotes, latest, active, onPick }: Props) {
  return (
    <div className="qm">
      {issuers.map((t) => {
        const q = quotes.find((x) => x.ticker === t);
        const call = latest[t];
        const on = active === t;
        const px = q?.last != null ? splitPrice(q.last) : null;
        const dir = q?.change == null ? "flat" : q.change > 0 ? "up" : q.change < 0 ? "down" : "flat";
        const day = call?.returns.car_0_1 ?? null;
        return (
          <button
            key={t}
            type="button"
            className={`qt${on ? " is-on" : ""}`}
            aria-pressed={on}
            onClick={() => onPick(t)}
            aria-label={
              `${issuerName(t)}, ${t}. ` +
              (q?.last != null
                ? `Last close ${q.last.toFixed(2)}, change ${q.change ?? 0}, ${q.change_pct ?? 0} percent.`
                : q?.error
                  ? "No price data."
                  : "Loading.") +
              (call ? ` Latest call stress ${call.composite.toFixed(2)}, ${call.band_label}.` : "")
            }
          >
            <span className="qt__head">
              <b>{t}</b>
              <span>{issuerName(t)}</span>
            </span>
            <span className="qt__labs" aria-hidden="true">
              <i>Last close</i>
              <i>Chg</i>
            </span>
            <span className="qt__main" aria-hidden="true">
              <span className="qt__px">
                {px ? (
                  <span>
                    {px.whole}
                    <sup>{px.dec}</sup>
                  </span>
                ) : (
                  <span className="qt__wait">{q?.error ? "n/a" : "···"}</span>
                )}
              </span>
              <span className={`qt__chg qt__chg--${dir}`}>
                <b>{q?.change != null ? signed(q.change) : "–"}</b>
                <small>{q?.change_pct != null ? `${signed(q.change_pct)}%` : ""}</small>
              </span>
            </span>
            <span className="qt__foot" aria-hidden="true">
              <span>
                <i>Stress</i>
                <b style={call ? { color: `var(--stress-${call.band_key})` } : undefined}>
                  {call ? signed(call.composite) : "–"}
                </b>
              </span>
              <span>
                <i>D0–1 CAR</i>
                <b className={day == null ? "flat" : day > 0 ? "up" : "down"}>{signedPct(day, 1)}</b>
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
