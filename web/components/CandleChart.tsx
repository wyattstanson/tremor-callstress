"use client";

import { useEffect, useRef, useState } from "react";
import { useWidth } from "@/components/launchpad/useWidth";
import { fitBox } from "@/lib/launchpad";
import {
  formatVolume,
  indexAt,
  layout,
  priceExtent,
  priceTicks,
  volumeLayout,
  type Candle,
} from "@/lib/candles";

interface Props {
  candles: Candle[];
  ticker: string;
  /** Daily charts mark the reaction day with a rule. Intraday ones pass null. */
  eventDay?: string | null;
  /** Shown against the last close; drives the last-price rule's colour. */
  previousClose?: number | null;
  /** A live series draws a pulsing marker on the forming bar. */
  live?: boolean;
  height?: number;
  label?: string;
}

/** Width drawn before the box is measured: the desktop chart window. */
const W_DEFAULT = 980;
const M = { top: 14, right: 64, bottom: 22, left: 8 };
const VOL_SHARE = 0.22;

/**
 * Candlesticks with a volume band, for the market terminal.
 *
 * WHY CANDLES RATHER THAN THE LINE NEXT DOOR. A close-only line cannot show
 * the session that matters most here. A call that gapped down at the open and
 * clawed back by the bell draws the same line as one that drifted sideways;
 * the open, the range and the body are the difference, and that difference is
 * the whole question this project asks about the day after a call.
 *
 * WHAT IS ANIMATED AND WHAT IS NOT. Bars grow from their own close on first
 * paint, staggered left to right, so a fresh series arrives rather than
 * appearing. Once drawn they do not move: a bar that keeps animating is a bar
 * whose position you cannot read. The only continuing motion is on the bar
 * still forming, which is genuinely changing. Everything stops under
 * prefers-reduced-motion.
 *
 * COLOUR IS NOT THE MESSAGE. Up and down are also open-versus-close positions
 * a reader can see without hue, the last price is labelled numerically on the
 * axis, and the event rule carries a text label, not just a colour.
 */
export default function CandleChart({
  candles,
  ticker,
  eventDay = null,
  previousClose = null,
  live = false,
  height: maxHeight = 340,
  label,
}: Props) {
  // Drawn at the box's own width, so axis text stays 10px on a phone
  // instead of shrinking with a fixed desktop viewBox.
  const [boxRef, boxW] = useWidth<HTMLElement>(W_DEFAULT);
  const { w: W, h: height } = fitBox(boxW, maxHeight, 0.62);
  const innerW = W - M.left - M.right;
  const bandH = Math.round((height - M.top - M.bottom) * VOL_SHARE);
  const priceH = height - M.top - M.bottom - bandH - 10;

  // Each series gets its own mount key so the grow-in replays when the user
  // switches security, but not on every poll of the same one.
  const [drawn, setDrawn] = useState(false);
  const seriesKey = `${ticker}:${candles[0]?.t ?? ""}:${candles.length}`;
  const lastKey = useRef(seriesKey);
  useEffect(() => {
    if (lastKey.current !== seriesKey) {
      lastKey.current = seriesKey;
      setDrawn(false);
    }
    const id = requestAnimationFrame(() => setDrawn(true));
    return () => cancelAnimationFrame(id);
  }, [seriesKey]);

  if (candles.length < 2) {
    return <p className="note">No bars returned for {ticker} in this window.</p>;
  }

  const extent = priceExtent(candles);
  const geo = layout(candles, innerW, priceH, { extent, gap: 0.28, minBody: 1.5 });
  const vols = volumeLayout(geo, bandH);
  const ticks = priceTicks(extent, 5);
  const y = (p: number) => ((extent.hi - p) / (extent.hi - extent.lo)) * priceH;

  const last = candles[candles.length - 1]!;
  const ref = previousClose ?? candles[0]!.o;
  const lastUp = last.c >= ref;
  const lastGeo = geo[geo.length - 1]!;

  const evIdx = eventDay ? indexAt(candles, eventDay) : -1;
  const evX = evIdx >= 0 ? geo[evIdx]!.cx : null;

  const volTop = M.top + priceH + 10;

  return (
    <figure className="ccx" style={{ margin: 0 }} ref={boxRef}>
      <svg
        viewBox={`0 0 ${W} ${height}`}
        width="100%"
        height={height}
        role="img"
        aria-label={
          `${ticker} candlestick chart, ${candles.length} bars from ${candles[0]!.t} ` +
          `to ${last.t}. Last close ${last.c}, ` +
          `${lastUp ? "up" : "down"} against ${ref.toFixed(2)}.`
        }
        data-drawn={drawn}
      >
        {/* price gridlines + axis, right-hand side like every trading screen */}
        {ticks.map((t) => (
          <g key={`t${t}`}>
            <line
              x1={M.left}
              x2={M.left + innerW}
              y1={M.top + y(t)}
              y2={M.top + y(t)}
              className="ccx__grid"
            />
            <text
              x={M.left + innerW + 8}
              y={M.top + y(t) + 3.5}
              className="ccx__axis"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* the reaction day */}
        {evX !== null ? (
          <g>
            <line
              x1={evX}
              x2={evX}
              y1={M.top}
              y2={volTop + bandH}
              className="ccx__event"
            />
            <text x={evX + 5} y={M.top + 9} className="ccx__eventlabel">
              CALL
            </text>
          </g>
        ) : null}

        <g className="ccx__bars">
          {geo.map((g, i) => {
            const forming = live && i === geo.length - 1;
            return (
              <g
                key={g.candle.t}
                className={g.up ? "ccx__k ccx__k--up" : "ccx__k ccx__k--down"}
                style={{
                  // Staggered, but capped: a 400-bar intraday series would
                  // otherwise take ten seconds to finish arriving.
                  transitionDelay: `${Math.min(i * 6, 420)}ms`,
                  transformOrigin: `${g.cx}px ${M.top + y(g.candle.c)}px`,
                }}
              >
                <line
                  x1={g.cx}
                  x2={g.cx}
                  y1={M.top + g.wickY}
                  y2={M.top + g.wickY + g.wickH}
                  className="ccx__wick"
                />
                <rect
                  x={g.x}
                  y={M.top + g.bodyY}
                  width={g.width}
                  height={g.bodyH}
                  className={forming ? "ccx__body ccx__body--forming" : "ccx__body"}
                />
              </g>
            );
          })}
        </g>

        {/* last price rule and tag */}
        <line
          x1={M.left}
          x2={M.left + innerW}
          y1={M.top + y(last.c)}
          y2={M.top + y(last.c)}
          className={lastUp ? "ccx__lastline ccx__lastline--up" : "ccx__lastline ccx__lastline--down"}
        />
        <g transform={`translate(${M.left + innerW + 2}, ${M.top + y(last.c) - 9})`}>
          <rect
            width={58}
            height={18}
            rx={2}
            className={lastUp ? "ccx__tag ccx__tag--up" : "ccx__tag ccx__tag--down"}
          />
          <text x={29} y={12.5} textAnchor="middle" className="ccx__tagtext">
            {last.c.toFixed(2)}
          </text>
        </g>
        {live ? (
          <circle
            cx={lastGeo.cx}
            cy={M.top + y(last.c)}
            r={3}
            className="ccx__pulse"
          />
        ) : null}

        {/* volume */}
        <g className="ccx__vol" transform={`translate(0, ${volTop})`}>
          {vols.map((b, i) => (
            <rect
              key={geo[i]!.candle.t}
              x={b.x}
              y={b.y}
              width={b.width}
              height={b.h}
              className={b.up ? "ccx__volbar ccx__volbar--up" : "ccx__volbar ccx__volbar--down"}
              style={{ transitionDelay: `${Math.min(i * 6, 420)}ms` }}
            />
          ))}
          <text x={M.left + innerW + 8} y={10} className="ccx__axis">
            {formatVolume(Math.max(...candles.map((k) => k.v ?? 0)))}
          </text>
        </g>

        {/* time axis: first, middle and last only. A label per bar is noise. */}
        {[0, Math.floor(geo.length / 2), geo.length - 1].map((i, n) => (
          <text
            key={`x${n}`}
            x={geo[i]!.cx}
            y={height - 6}
            textAnchor={n === 0 ? "start" : n === 2 ? "end" : "middle"}
            className="ccx__axis"
          >
            {stampLabel(candles[i]!.t)}
          </text>
        ))}
      </svg>
      <figcaption className="ccx__cap">
        {label ??
          `${ticker} — open, high, low and close per bar. The body is open to close, ` +
            `the wick the full range; volume below on its own scale.`}
      </figcaption>
    </figure>
  );
}

/** "2026-11-23" to "11-23"; "2026-11-23T15:55:00" to "15:55". */
function stampLabel(t: string): string {
  return t.length > 10 ? t.slice(11, 16) : t.slice(5);
}
