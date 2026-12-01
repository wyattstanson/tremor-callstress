import { useMemo } from "react";
import { seismoPath } from "@/lib/seismo";

const W = 1600;
const H = 200;

/**
 * Two seismograph traces drifting sideways at different speeds.
 *
 * Each trace is one reading laid twice end to end inside an SVG twice the
 * width of its box, and the CSS slides the whole SVG left by half its width
 * on a loop. The reading starts and ends on the centre line, so the seam
 * never shows. It is a transform on one element: the compositor moves it
 * and no script runs per frame. Under reduced motion it holds still.
 *
 * Two layers rather than one so the plate has depth: a near trace in the
 * brand colour, a far one in ink, slower and taller, the way a background
 * moves less than a foreground.
 */
export default function Seismograph({ seed }: { seed: number }) {
  const near = useMemo(() => seismoPath(seed, { width: W, height: H, points: 360, bursts: 3 }), [seed]);
  const far = useMemo(
    () => seismoPath(seed * 7 + 1, { width: W, height: H, points: 220, bursts: 2, floor: 0.1 }),
    [seed],
  );

  return (
    <div className="seismo" aria-hidden="true">
      <svg className="seismo__layer seismo__layer--far" viewBox={`0 0 ${W * 2} ${H}`} preserveAspectRatio="none">
        <path d={far} vectorEffect="non-scaling-stroke" />
        <path d={far} transform={`translate(${W} 0)`} vectorEffect="non-scaling-stroke" />
      </svg>
      <svg className="seismo__layer seismo__layer--near" viewBox={`0 0 ${W * 2} ${H}`} preserveAspectRatio="none">
        <path d={near} vectorEffect="non-scaling-stroke" />
        <path d={near} transform={`translate(${W} 0)`} vectorEffect="non-scaling-stroke" />
      </svg>
    </div>
  );
}
