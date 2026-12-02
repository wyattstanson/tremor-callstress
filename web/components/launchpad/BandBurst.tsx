"use client";

import { useState } from "react";
import type { BandKey, CallRow } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import { WINDOWS, arcPath, rings, signedPct, type WindowKey } from "@/lib/launchpad";

const BANDS: [BandKey, string][] = [
  ["calm", "Calm"],
  ["composed", "Composed"],
  ["elevated", "Elevated"],
  ["strained", "Strained"],
  ["acute", "Acute"],
];

interface Props {
  rows: CallRow[];
  win: WindowKey;
  active: string | undefined;
  onPick: (callId: string) => void;
}

const C = 120;

/**
 * The panel as a sunburst: stress bands on the inner ring, every call on
 * the outer, green if its price rose over the chosen window and red if it
 * fell.
 *
 * Every call gets an equal slice, so the outer ring counts rather than
 * measures. What it shows is the mix: if stress predicted the reaction,
 * the acute band would be one colour. The legend underneath gives the same
 * count as text, band by band, so the reading does not rest on hue.
 */
export default function BandBurst({ rows, win, active, onPick }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  const spec = WINDOWS.find((w) => w.key === win)!;
  const groups = BANDS.map(([key]) => ({
    key,
    members: rows.filter((r) => r.band_key === key).sort((a, b) => a.composite - b.composite),
  }));
  const { inner, outer } = rings(groups, (r) => r.call_id, 0.016);
  const focus = rows.find((r) => r.call_id === (hover ?? active));

  return (
    <div className="bb">
      <svg
        viewBox="0 0 240 240"
        className="bb__svg"
        role="img"
        aria-label={`Sunburst of ${rows.length} calls by stress band, each coloured by whether the price rose or fell over ${spec.long}.`}
      >
        {inner.map((a) => (
          <path
            key={a.key}
            d={arcPath(C, C, 52, 78, a.a0, a.a1)}
            style={{ fill: `var(--stress-${a.key})` }}
            className="bb__band"
          />
        ))}
        {outer.map((a) => {
          const v = a.member.returns[win] ?? null;
          const tone = v == null ? "na" : v > 0 ? "up" : "dn";
          const on = a.key === active;
          return (
            <path
              key={a.key}
              d={arcPath(C, C, 82, on ? 116 : 110, a.a0, a.a1)}
              className={`bb__call bb__call--${tone}${on ? " is-on" : ""}`}
              onMouseEnter={() => setHover(a.key)}
              onMouseLeave={() => setHover(null)}
              onClick={() => onPick(a.key)}
            />
          );
        })}
        <text x={C} y={C - 2} textAnchor="middle" className="bb__n">
          {focus ? callLabel(focus.call_id).ticker : rows.length}
        </text>
        <text x={C} y={C + 15} textAnchor="middle" className="bb__lab">
          {focus ? signedPct(focus.returns[win] ?? null, 1) : "calls"}
        </text>
      </svg>
      <ul className="bb__legend">
        {groups.map((g, i) => {
          const rose = g.members.filter((r) => (r.returns[win] ?? 0) > 0).length;
          return (
            <li key={g.key}>
              <i style={{ background: `var(--stress-${g.key})` }} aria-hidden="true" />
              <span>{BANDS[i]![1]}</span>
              <b>
                {rose} of {g.members.length}
              </b>
              <em>rose</em>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
