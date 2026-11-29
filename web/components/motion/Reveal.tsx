"use client";

import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

/** The house curve. Fast out, long settle — things arrive and then rest. */
export const EASE = [0.16, 1, 0.3, 1] as const;

interface Props {
  children: ReactNode;
  /** Seconds before this one starts, for staggering siblings by hand. */
  delay?: number;
  /** Distance travelled, in pixels. Small on purpose: this is arrival, not flight. */
  y?: number;
  className?: string;
  as?: "div" | "section" | "li" | "p" | "header";
}

/**
 * Fades a block up into place the first time it scrolls into view.
 *
 * WHY. A long page that is all present at once gives the eye no order to
 * read it in. Arriving section by section as the reader reaches it says
 * "this is the next thing", which is the only job this does.
 *
 * WHAT IT DOES NOT DO. It never hides content waiting for an observer that
 * may not fire. `once` means a block that has arrived stays; reduced motion
 * renders it in place with no transform at all; and the starting state is
 * a short offset with partial opacity rather than invisible, so a screenshot
 * or a print taken before the observer fires still shows the words.
 */
export default function Reveal({ children, delay = 0, y = 22, className, as = "div" }: Props) {
  const reduce = useReducedMotion();
  const Tag = motion[as];
  if (reduce) {
    const Plain = as;
    return <Plain className={className}>{children}</Plain>;
  }
  return (
    <Tag
      className={className}
      initial={{ opacity: 0.001, y }}
      whileInView={{ opacity: 1, y: 0 }}
      // The top margin is effectively infinite, so a block above the
      // viewport counts as reached. Without it, a scroll that jumps past a
      // section (an anchor, a restored position, a fast fling) never fires
      // the observer, and the section stays faded out for good.
      viewport={{ once: true, amount: "some", margin: "100000px 0px -8% 0px" }}
      transition={{ duration: 0.9, delay, ease: EASE }}
    >
      {children}
    </Tag>
  );
}
