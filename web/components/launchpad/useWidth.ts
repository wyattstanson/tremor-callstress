"use client";

import { useEffect, useState } from "react";

/**
 * The rendered width of an element, kept current as it resizes.
 *
 * The charts draw their viewBox at this width rather than a fixed desktop
 * one. A 980-unit chart squeezed into a phone is scaled to a third, and its
 * 10px axis labels land at 3px; drawn at the box's own width, text keeps its
 * real size on every screen. Returns a callback ref, so it attaches even
 * when the element mounts after the first render.
 */
export function useWidth<T extends Element>(fallback: number) {
  const [el, setEl] = useState<T | null>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width ?? 0;
      if (w > 0) setWidth(Math.round(w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width] as const;
}
