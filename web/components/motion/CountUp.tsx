"use client";

import { animate, useInView, useReducedMotion } from "motion/react";
import { useEffect, useLayoutEffect, useRef } from "react";

interface Props {
  value: number;
  /** Digits after the point. Integers by default, because counts are. */
  decimals?: number;
  duration?: number;
  className?: string;
}

/**
 * A number that counts up to its value the first time it scrolls into view.
 *
 * WHY. The statistics strip is the evidence for the headline above it. A
 * figure that settles into place draws the eye to it once, at the moment it
 * arrives, then stops. That is the whole motivation.
 *
 * THE TRAP THIS AVOIDS. The obvious version renders the real value, then on
 * hydration resets it to 0 and counts back up — so the reader watches "32"
 * become "0" and climb back to "32". On a slow connection that flicker is
 * seconds long, and for a moment the page asserts "0 calls scored". So the
 * count only runs for a number that was offscreen when the page hydrated:
 * it is zeroed while nobody can see it, and climbs once they can. A number
 * already in view keeps its true value and does not animate.
 *
 * The real value is in the markup from the first paint and in the
 * aria-label throughout, so a screen reader and a no-JS render always get
 * the truth. Digits are written through a ref, never React state, so the
 * count never re-renders the tree.
 */
export default function CountUp({ value, decimals = 0, duration = 1.4, className }: Props) {
  const ref = useRef<HTMLSpanElement>(null);
  const armed = useRef(false);
  // Reached means visible or already scrolled past. The infinite top margin
  // is what makes "past" count: a scroll that jumped over the strip never
  // saw it intersect, and the first version of this left "0 calls scored"
  // on screen for good when that happened.
  const seen = useInView(ref, { once: true, amount: "some", margin: "100000px 0px -10% 0px" });
  const reduce = useReducedMotion();
  const final = value.toFixed(decimals);
  const zero = (0).toFixed(decimals);

  // Before paint: zero the number only if it is offscreen right now.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || reduce) return;
    const r = el.getBoundingClientRect();
    const offscreen = r.top > window.innerHeight || r.bottom < 0;
    if (offscreen) {
      el.textContent = zero;
      armed.current = true;
    }
  }, [reduce, zero]);

  useEffect(() => {
    const el = ref.current;
    if (!el || !seen || !armed.current) return;
    armed.current = false;
    // Already above the viewport: nobody is watching, so show the truth
    // rather than animating a count no one will see.
    if (el.getBoundingClientRect().bottom < 0) {
      el.textContent = final;
      return;
    }
    const controls = animate(0, value, {
      duration,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (v) => {
        el.textContent = v.toFixed(decimals);
      },
      onComplete: () => {
        el.textContent = final;
      },
    });
    return () => {
      controls.stop();
      el.textContent = final;
    };
  }, [seen, value, decimals, duration, final]);

  return (
    <span ref={ref} className={className} aria-label={final}>
      {final}
    </span>
  );
}
