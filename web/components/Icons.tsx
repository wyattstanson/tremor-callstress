/* Icons on a 20px grid at 1.5px stroke, outline, square cap, round join,
   inheriting text colour — the iconography rule from the Tremor brand book. */

const base = {
  width: 20,
  height: 20,
  viewBox: "0 0 20 20",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "square" as const,
  strokeLinejoin: "round" as const,
};

export const VerdictIcon = () => (
  <svg {...base} aria-hidden="true">
    <path d="M3 10.5 7.5 15 17 5.5" />
  </svg>
);

export const CallsIcon = () => (
  <svg {...base} aria-hidden="true">
    <path d="M3 4h14M3 10h14M3 16h9" />
  </svg>
);

export const LiveIcon = () => (
  <svg {...base} aria-hidden="true">
    <path d="M10 3v14M6 6v8M14 6v8M2.5 8.5v3M17.5 8.5v3" />
  </svg>
);

export const MarketIcon = () => (
  <svg {...base} aria-hidden="true">
    <path d="M3 15.5 7.5 9l3.5 3.5L17 4.5" />
    <path d="M17 4.5h-4M17 4.5v4" />
  </svg>
);

export const HealthIcon = () => (
  <svg {...base} aria-hidden="true">
    <path d="M2.5 10.5h4l2-5 3 10 2-5h4" />
  </svg>
);

/** The system's own motif: a short run of vertical bars at uneven heights. */
export function Voiceprint({ live = false }: { live?: boolean }) {
  const heights = [7, 14, 9, 20, 12, 16, 6];
  return (
    <span
      className={live ? "voiceprint voiceprint--live" : "voiceprint"}
      aria-hidden="true"
    >
      {heights.map((h, i) => (
        <i key={i} style={{ height: `${h}px` }} />
      ))}
    </span>
  );
}
