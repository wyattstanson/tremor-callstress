"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export interface DockApp {
  id: string;
  label: string;
  icon: React.ReactNode;
}

interface DockProps {
  apps: DockApp[];
  active: string;
  onSelect: (id: string) => void;
}

/**
 * A macOS-style dock.
 *
 * The magnification is the real thing, not a hover pop: every item's scale is
 * a function of its distance from the pointer along the dock's axis, so the
 * neighbours of the hovered item swell too and the row reads as one curve.
 * A plain `:hover { scale }` gives a single item jumping on its own, which is
 * the tell that separates a dock from a row of buttons.
 *
 * Falls back to no scaling under prefers-reduced-motion (handled in CSS) and
 * is fully keyboard operable: arrow keys move along the dock, as in the real
 * one.
 */
export default function Dock({ apps, active, onSelect }: DockProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [mags, setMags] = useState<number[]>(() => apps.map(() => 1));
  const frame = useRef<number | null>(null);

  const reset = useCallback(() => {
    setMags(apps.map(() => 1));
  }, [apps]);

  const onMove = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      const dock = ref.current;
      if (!dock) return;
      const pointerX = event.clientX;
      if (frame.current !== null) cancelAnimationFrame(frame.current);
      frame.current = requestAnimationFrame(() => {
        const items = Array.from(dock.querySelectorAll<HTMLElement>("[data-dock-item]"));
        const next = items.map((item) => {
          const box = item.getBoundingClientRect();
          const centre = box.left + box.width / 2;
          const distance = Math.abs(pointerX - centre);
          // Influence dies off over ~2.4 icon widths; past that an item is at
          // rest. A cosine falloff keeps the curve smooth at both ends, where
          // a linear one visibly kinks.
          const reach = box.width * 2.4;
          if (distance > reach) return 1;
          const t = distance / reach;
          return 1 + 0.55 * (Math.cos(t * Math.PI) * 0.5 + 0.5);
        });
        setMags(next);
      });
    },
    [],
  );

  useEffect(() => {
    return () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    };
  }, []);

  const onKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    event.preventDefault();
    const delta = event.key === "ArrowRight" ? 1 : -1;
    const next = (index + delta + apps.length) % apps.length;
    const target = ref.current?.querySelectorAll<HTMLElement>("[data-dock-item]")[next];
    target?.focus();
  };

  return (
    <div
      className="dock"
      ref={ref}
      role="toolbar"
      aria-label="Tremor views"
      onPointerMove={onMove}
      onPointerLeave={reset}
    >
      {apps.map((app, i) => (
        <button
          key={app.id}
          type="button"
          data-dock-item
          className="dock__item"
          style={{ ["--mag" as string]: mags[i] ?? 1 }}
          aria-current={app.id === active}
          aria-label={app.label}
          onClick={() => onSelect(app.id)}
          onKeyDown={(e) => onKeyDown(e, i)}
        >
          {app.icon}
          <span className="dock__label">{app.label}</span>
        </button>
      ))}
    </div>
  );
}
