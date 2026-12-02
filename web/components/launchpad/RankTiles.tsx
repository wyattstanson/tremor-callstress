import type { WindowResult } from "@/lib/api";
import { WINDOWS, signed, signedPct } from "@/lib/launchpad";

/**
 * The study's four tests as monitor tiles: one per return window, the
 * Spearman ρ printed large, a small gauge placing it between −1 and +1, and
 * the permutation p and tercile spread underneath.
 *
 * Tiles are neutral unless a test cleared significance. On a colour-coded
 * screen a red or green tile reads as a signal, and these are not signals.
 */
export default function RankTiles({ windows }: { windows: WindowResult[] }) {
  const order = [WINDOWS[0], WINDOWS[1], WINDOWS[2], WINDOWS[3]];
  return (
    <ul className="rk">
      {order.map((w) => {
        const r = windows.find((x) => x.window === w.bracket);
        if (!r) return null;
        const at = ((Math.max(-1, Math.min(1, r.spearman_rho)) + 1) / 2) * 100;
        return (
          <li key={w.key} className={`rk__t${r.significant ? " is-sig" : ""}${r.is_placebo ? " is-placebo" : ""}`}>
            <span className="rk__head">
              <b>{w.long}</b>
              <em>{w.bracket}</em>
            </span>
            <span className="rk__big">{signed(r.spearman_rho, 3)}</span>
            <span className="rk__cap">Spearman ρ · n {r.n}</span>
            <span className="rk__gauge" aria-hidden="true">
              <i className="rk__zero" />
              <i className="rk__dot" style={{ left: `${at}%` }} />
              <span>−1</span>
              <span>+1</span>
            </span>
            <dl className="rk__kv">
              <dt>Permutation p</dt>
              <dd>{r.permutation_p.toFixed(3)}</dd>
              <dt>Top − bottom ⅓</dt>
              <dd className={r.spread > 0 ? "up" : r.spread < 0 ? "down" : "flat"}>{signedPct(r.spread)}</dd>
            </dl>
            <span className="rk__flag">
              {r.is_placebo ? "Placebo · " : ""}
              {r.significant ? "Significant" : "Not significant"}
            </span>
          </li>
        );
      })}
    </ul>
  );
}
