"use client";

import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";
import Reveal, { EASE } from "@/components/motion/Reveal";
import Title from "@/components/motion/Title";

interface Props {
  n: string;
  kicker: string;
  title: string;
  lede?: ReactNode;
  children: ReactNode;
  id?: string;
}

/**
 * One chapter of the verdict below the hero.
 *
 * These were four flat bands that each said heading, paragraph, boxed
 * table, alternating between two near-identical blacks, which is a
 * template's rhythm, not an argument's. A chapter is numbered because the
 * page is an argument in order (the result, then every reason to doubt it,
 * then what was left out). Its heading holds its place in the left column
 * while the evidence scrolls beside it, so the reader always knows which
 * claim the numbers on screen belong to.
 *
 * The rule across the top draws in from the left as the chapter arrives:
 * the one moving line that says "new section" without a colour change.
 */
export default function Chapter({ n, kicker, title, lede, children, id }: Props) {
  const reduce = useReducedMotion();
  return (
    <section className="chapter" id={id} aria-labelledby={id ? `${id}-title` : undefined}>
      <div className="inner">
        <motion.span
          className="chapter__rule"
          aria-hidden="true"
          initial={reduce ? false : { scaleX: 0 }}
          whileInView={{ scaleX: 1 }}
          viewport={{ once: true, margin: "100000px 0px -10% 0px" }}
          transition={{ duration: 1.4, ease: EASE }}
        />
        <div className="chapter__grid">
          <header className="chapter__head">
            <Reveal y={10}>
              <p className="chapter__n">
                <span className="mono-nums">{n}</span>
                <span>{kicker}</span>
              </p>
            </Reveal>
            <Title as="h2" id={id ? `${id}-title` : undefined} className="chapter__title" text={title} />
            {lede ? (
              <Reveal delay={0.15} y={12}>
                <div className="chapter__lede">{lede}</div>
              </Reveal>
            ) : null}
          </header>
          <div className="chapter__body">{children}</div>
        </div>
      </div>
    </section>
  );
}
