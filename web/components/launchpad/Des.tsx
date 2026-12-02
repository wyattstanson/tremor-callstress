import type { CallRow, Panel, Quote } from "@/lib/api";
import { signedBar } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import {
  WINDOWS,
  channelName,
  issuerName,
  signed,
  signedPct,
  stamp,
  timingCode,
} from "@/lib/launchpad";

interface Props {
  call: CallRow;
  quote: Quote | undefined;
  panel: Panel;
}

/**
 * The description page for the loaded call, laid out the way a terminal
 * lays one out: numbered sections, amber labels, white values.
 *
 * The panel verdict closes the page and is never scrolled out of the
 * window's own frame. A stress reading next to a price move is exactly the
 * juxtaposition a reader over-reads, so the line saying it predicted nothing
 * sits under every one of them.
 */
export default function Des({ call, quote, panel }: Props) {
  const { period } = callLabel(call.call_id);
  const peak = Math.max(1.5, ...Object.values(call.channels).map(Math.abs));
  return (
    <div className="des">
      <div className="des__name">
        <b>{issuerName(call.ticker)}</b>
        <span>
          {call.ticker} US · {period} earnings call
        </span>
      </div>

      <h3 className="des__h">
        <span>1)</span> Call
      </h3>
      <dl className="des__kv">
        <dt>Call date</dt>
        <dd>{stamp(call.call_date)}</dd>
        <dt>Priced on</dt>
        <dd>{stamp(call.event_day)}</dd>
        <dt>Timing</dt>
        <dd>
          {timingCode(call.timing)}
          <em>{call.timing === "after_close" ? " after the bell" : call.timing === "before_open" ? " before the bell" : ""}</em>
        </dd>
        <dt>Features</dt>
        <dd>{call.n_features_used}</dd>
      </dl>

      <h3 className="des__h">
        <span>2)</span> Vocal stress
      </h3>
      <div className="des__big">
        <b style={{ color: `var(--stress-${call.band_key})` }}>{signed(call.composite, 3)}</b>
        <span className="des__band" style={{ borderColor: `var(--stress-${call.band_key})` }}>
          {call.band_label}
        </span>
        <small>{call.percentile.toFixed(0)}th pct</small>
      </div>
      <ul className="des__ch" aria-label="Channels, question and answer minus prepared remarks">
        {Object.entries(call.channels).map(([k, v]) => {
          const bar = signedBar(v, peak);
          return (
            <li key={k}>
              <span>{channelName(k)}</span>
              <span className="des__track" aria-hidden="true">
                <i className={v >= 0 ? "is-pos" : "is-neg"} style={{ left: `${bar.left}%`, width: `${bar.width}%` }} />
              </span>
              <b>{signed(v)}</b>
            </li>
          );
        })}
      </ul>
      <p className="des__note">Channels are Q&amp;A minus prepared remarks, in z-units.</p>

      <h3 className="des__h">
        <span>3)</span> Abnormal return
      </h3>
      <dl className="des__kv">
        {[WINDOWS[3], WINDOWS[0], WINDOWS[1], WINDOWS[2]].map((w) => {
          const v = call.returns[w.key] ?? null;
          return (
            <div key={w.key} className="des__row">
              <dt>
                {w.long}
                {w.key === "car_pre" ? <em> placebo</em> : null}
              </dt>
              <dd className={v == null ? "flat" : v > 0 ? "up" : v < 0 ? "down" : "flat"}>{signedPct(v)}</dd>
            </div>
          );
        })}
      </dl>

      <h3 className="des__h">
        <span>4)</span> Last close
      </h3>
      <dl className="des__kv">
        <dt>Price</dt>
        <dd>{quote?.last != null ? quote.last.toFixed(2) : "–"}</dd>
        <dt>Change</dt>
        <dd className={quote?.change == null ? "flat" : quote.change > 0 ? "up" : "down"}>
          {quote?.change != null ? `${signed(quote.change)}  ${signed(quote.change_pct ?? 0)}%` : "–"}
        </dd>
        <dt>As of</dt>
        <dd>{quote?.as_of ? stamp(quote.as_of) : "–"}</dd>
      </dl>

      <div className="des__verdict">
        <b>{panel.headline}</b>
        <p>
          One call lining up is an anecdote. Across all {panel.n_calls}, the score did not rank
          these moves better than chance.
        </p>
      </div>
    </div>
  );
}
