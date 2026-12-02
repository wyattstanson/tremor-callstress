import type { CallRow } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import { issuerName, signed, stamp, timingCode } from "@/lib/launchpad";

interface Props {
  rows: CallRow[];
  active: string | undefined;
  onPick: (callId: string) => void;
}

/**
 * Every scored call as a headline list, newest first: the date in white,
 * the line in amber, the stress score on the right in its band's colour.
 * Selecting a line loads that call into every other window.
 */
export default function Calendar({ rows, active, onPick }: Props) {
  const sorted = [...rows].sort(
    (a, b) => b.call_date.localeCompare(a.call_date) || a.ticker.localeCompare(b.ticker),
  );
  return (
    <ol className="evt">
      {sorted.map((r) => {
        const { ticker, period } = callLabel(r.call_id);
        const on = r.call_id === active;
        return (
          <li key={r.call_id}>
            <button type="button" className={`evt__r${on ? " is-on" : ""}`} aria-pressed={on} onClick={() => onPick(r.call_id)}>
              <span className="evt__d">{stamp(r.call_date)}</span>
              <span className="evt__h">
                <b>{ticker}</b> {issuerName(ticker)} {period} earnings call, {timingCode(r.timing)}
              </span>
              <span className="evt__s" style={{ color: `var(--stress-${r.band_key})` }}>
                {signed(r.composite)}
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
