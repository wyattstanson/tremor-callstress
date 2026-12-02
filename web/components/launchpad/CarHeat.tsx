import type { CallRow } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import { WINDOWS, heat, signed, signedPct } from "@/lib/launchpad";

interface Props {
  rows: CallRow[];
  active: string | undefined;
  onPick: (callId: string) => void;
}

/** Placebo first, then the windows in the order time runs. */
const COLS = [WINDOWS[3], WINDOWS[0], WINDOWS[1], WINDOWS[2]];

/**
 * Every call's abnormal returns as a heat table, sorted by stress.
 *
 * If the score worked, the green would pool at one end of this table and
 * the red at the other. It does not, and this is the screen where a reader
 * can see that without trusting a coefficient: the colours are scattered
 * top to bottom.
 *
 * Each cell carries its signed number, so the reading never depends on
 * telling red from green.
 */
export default function CarHeat({ rows, active, onPick }: Props) {
  const sorted = [...rows].sort((a, b) => b.composite - a.composite);
  return (
    <div className="heat__wrap">
      <table className="heat">
        <thead>
          <tr>
            <th scope="col">Call</th>
            <th scope="col">Stress</th>
            {COLS.map((w) => (
              <th scope="col" key={w.key} title={`${w.long} ${w.bracket}`}>
                {w.short}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const { ticker, period } = callLabel(r.call_id);
            const on = active === r.call_id;
            return (
              <tr key={r.call_id} className={on ? "is-on" : undefined}>
                <th scope="row">
                  <button type="button" className="heat__pick" aria-pressed={on} onClick={() => onPick(r.call_id)}>
                    <b>{ticker}</b> {period.replace(/ 20(\d\d)$/, " $1")}
                  </button>
                </th>
                <td className="heat__s">
                  <i style={{ background: `var(--stress-${r.band_key})` }} aria-hidden="true" />
                  {signed(r.composite)}
                </td>
                {COLS.map((w) => {
                  const v = r.returns[w.key] ?? null;
                  return (
                    <td
                      key={w.key}
                      className={`heat__c${v == null ? "" : v > 0 ? " is-up" : v < 0 ? " is-dn" : ""}`}
                      style={{ ["--a" as string]: heat(v).toFixed(3) }}
                    >
                      {signedPct(v, 1)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
