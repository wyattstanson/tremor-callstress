"use client";

import { useState } from "react";
import type { CallRow, WindowResult } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import { linear, symmetricDomain, ticks } from "@/lib/plot";
import { WINDOWS, fitBox, fitsOneLine, signed, signedPct, type WindowKey } from "@/lib/launchpad";
import { useWidth } from "@/components/launchpad/useWidth";

interface Props {
  rows: CallRow[];
  win: WindowKey;
  result: WindowResult | undefined;
  active: string | undefined;
  onPick: (callId: string) => void;
}

const M = { l: 46, r: 14, t: 14, b: 32 };

/**
 * Stress against the abnormal return, one dot per call.
 *
 * No fitted line. The test is a rank correlation, and a least-squares line
 * through this cloud would draw a slope the test did not find and invite
 * the eye to follow it. The ρ the study computed is printed in the corner
 * instead, with its permutation p.
 *
 * The heat table beside this is the keyboard route to every call, so the
 * dots answer the mouse and the picture as a whole has one label.
 */
export default function Scatter({ rows, win, result, active, onPick }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  // Drawn at the window's own width so the axis text is 10px on a phone too.
  const [boxRef, boxW] = useWidth<HTMLElement>(560);
  const { w: W, h: H } = fitBox(boxW, 320, 0.56, 300, 240);
  const spec = WINDOWS.find((w) => w.key === win)!;
  const pts = rows
    .map((r) => ({ r, v: r.returns[win] ?? null }))
    .filter((p): p is { r: CallRow; v: number } => p.v !== null);

  const xd = symmetricDomain(rows.map((r) => r.composite), 0.25);
  const yd = symmetricDomain(pts.map((p) => p.v), 0.05);
  const x = linear(xd, [M.l, W - M.r]);
  const y = linear(yd, [H - M.b, M.t]);
  const xt = ticks(xd[0], xd[1], 0.25);
  const yt = ticks(yd[0], yd[1], yd[1] > 0.15 ? 0.1 : 0.05);

  const focus = rows.find((r) => r.call_id === (hover ?? active));
  const fv = focus ? (focus.returns[win] ?? null) : null;
  const fl = focus ? callLabel(focus.call_id) : null;

  const title = `${spec.long} abnormal return`;
  const stat = result
    ? `ρ ${signed(result.spearman_rho, 3)} · perm p ${result.permutation_p.toFixed(2)} · n ${result.n}`
    : "";
  // Font sizes as in launchpad.css (.sc__title 10.5px, .sc__stat 11px).
  const statOnLine = fitsOneLine(title, 10.5, stat, 11, W - M.l - M.r - 14);

  return (
    <figure className="sc" ref={boxRef}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={
          `Scatter of vocal stress against ${spec.long} abnormal return for ${pts.length} calls. ` +
          (result ? `Spearman rho ${result.spearman_rho.toFixed(3)}, permutation p ${result.permutation_p.toFixed(2)}.` : "")
        }
      >
        {yt.map((t) => (
          <g key={`y${t}`}>
            <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "sc__zero" : "sc__grid"} />
            <text x={M.l - 6} y={y(t) + 3.5} textAnchor="end" className="sc__ax">
              {signedPct(t, 0)}
            </text>
          </g>
        ))}
        {xt.map((t) => (
          <g key={`x${t}`}>
            <line x1={x(t)} x2={x(t)} y1={M.t} y2={H - M.b} className={t === 0 ? "sc__zero" : "sc__grid"} />
            {Math.abs((t * 4) % 2) < 1e-9 ? (
              <text x={x(t)} y={H - M.b + 14} textAnchor="middle" className="sc__ax">
                {signed(t, 1)}
              </text>
            ) : null}
          </g>
        ))}
        <text x={W - M.r} y={H - 4} textAnchor="end" className="sc__title">
          Vocal stress, z →
        </text>
        <text x={M.l + 6} y={M.t + 12} className="sc__title">
          {title}
        </text>
        {stat ? (
          // Beside the caption where both fit; under it on a phone.
          <text
            x={statOnLine ? W - M.r - 8 : M.l + 6}
            y={statOnLine ? M.t + 12 : M.t + 27}
            textAnchor={statOnLine ? "end" : "start"}
            className="sc__stat"
          >
            {stat}
          </text>
        ) : null}

        {pts.map(({ r, v }) => {
          const on = r.call_id === active;
          return (
            <g
              key={r.call_id}
              className={`sc__pt${on ? " is-on" : ""}${hover === r.call_id ? " is-hover" : ""}`}
              onMouseEnter={() => setHover(r.call_id)}
              onMouseLeave={() => setHover(null)}
              onClick={() => onPick(r.call_id)}
            >
              <circle cx={x(r.composite)} cy={y(v)} r={12} className="sc__hit" />
              <circle cx={x(r.composite)} cy={y(v)} r={on ? 6 : 4.5} className="sc__dot" />
            </g>
          );
        })}
      </svg>
      <figcaption className="sc__read" aria-live="polite">
        {focus && fl ? (
          <>
            <b>{fl.ticker}</b> {fl.period} <span>stress</span>{" "}
            <em style={{ color: `var(--stress-${focus.band_key})` }}>{signed(focus.composite)}</em>{" "}
            <span>{spec.short}</span>{" "}
            <em className={fv == null ? "flat" : fv > 0 ? "up" : "down"}>{signedPct(fv)}</em>
          </>
        ) : (
          <span>Point at a dot to read it; click to load that call.</span>
        )}
      </figcaption>
    </figure>
  );
}
