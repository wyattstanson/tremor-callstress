"use client";

import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useRef, type ReactNode } from "react";
import { EASE } from "@/components/motion/Reveal";
import Title from "@/components/motion/Title";
import Seismograph from "@/components/Seismograph";

export interface Frame {
  /** CSS transform-origin: the point the zoom closes in on. */
  origin: string;
  zoom: number;
}

interface Props {
  eyebrow: string;
  title: string;
  lede?: ReactNode;
  /** Which seismograph reading this page gets. One per view, fixed. */
  seed: number;
  /**
   * Which part of the skyline this view looks at: a zoom and the point it
   * zooms toward. Each view sees a different part of the same city, so the
   * product stays in one place at one hour without repeating the hero's
   * shot, and none of them frames the man at the window, who belongs to
   * the verdict.
   *
   * A zoom rather than object-position, because these plates are wider
   * than the photograph: cover scales it to the plate's width, so only the
   * vertical position could ever move, and every view showed the whole
   * frame, man included.
   */
  frame: Frame;
  /** Controls or a status line, set under the lede. */
  children?: ReactNode;
}

/**
 * The opening frame of every view after the verdict.
 *
 * The verdict's hero was the only screen with an image, a title sequence
 * or anything moving, so leaving it felt like leaving the product for a
 * settings page. This carries the same room through. It uses the same dusk
 * skyline, darker and softer so it reads as light rather than as a picture,
 * with a seismograph trace drifting across it, because that is what the
 * product is named for. The title rises the way the hero's does.
 *
 * It is shorter than the hero on purpose. The hero has one sentence to say;
 * these screens have work below the fold, and a full-height plate in front
 * of a table would make the reader scroll past decoration to reach it.
 */
export default function PageHead({ eyebrow, title, lede, seed, frame, children }: Props) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const plateY = useTransform(scrollYProgress, [0, 1], ["0%", "18%"]);
  const plateOpacity = useTransform(scrollYProgress, [0, 0.9], [1, 0.35]);
  const words = title.split(" ").length;

  return (
    <section ref={ref} className="phead" aria-labelledby={`phead-${seed}`}>
      <motion.div
        className="phead__plate"
        style={reduce ? undefined : { y: plateY, opacity: plateOpacity }}
        aria-hidden="true"
      >
        <motion.picture
          initial={reduce ? false : { scale: 1.08, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ duration: 2.4, ease: EASE }}
        >
          {/* The 2400 file because the plate zooms in; it is also the one the
              layout preloads for the hero, so this is usually a cache hit. */}
          <source type="image/webp" srcSet="/hero/skyline-2400.webp" />
          <img
            src="/hero/skyline-1280.jpg"
            alt=""
            width={1280}
            height={853}
            className="phead__img"
            style={{ transformOrigin: frame.origin, transform: `scale(${frame.zoom})` }}
          />
        </motion.picture>
      </motion.div>
      <div className="phead__scrim" aria-hidden="true" />
      <Seismograph seed={seed} />

      <div className="inner phead__copy">
        <motion.p
          className="eyebrow"
          initial={reduce ? false : { opacity: 0, letterSpacing: "0.5em" }}
          animate={{ opacity: 1, letterSpacing: "0.28em" }}
          transition={{ duration: 1.2, delay: 0.1, ease: EASE }}
        >
          <i aria-hidden="true" />
          {eyebrow}
        </motion.p>
        <Title as="h1" id={`phead-${seed}`} className="phead__title" text={title} delay={0.2} trigger="mount" />
        {lede ? (
          <motion.div
            className="phead__lede"
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.9, delay: 0.35 + words * 0.06, ease: EASE }}
          >
            {lede}
          </motion.div>
        ) : null}
        {children ? (
          <motion.div
            className="phead__extra"
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.9, delay: 0.5 + words * 0.06, ease: EASE }}
          >
            {children}
          </motion.div>
        ) : null}
      </div>
    </section>
  );
}
