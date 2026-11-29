"use client";

import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { Fragment, useRef } from "react";
import { EASE } from "@/components/motion/Reveal";

interface Props {
  eyebrow: string;
  title: string;
  lede: string;
  /** Token behind the eyebrow's square: the verdict's own colour. */
  tone: string;
  onNavigate: (view: string) => void;
}

/**
 * The opening frame: one photograph, one sentence.
 *
 * THE PHOTOGRAPH is a man in silhouette at a window over the Manhattan
 * financial district at dusk (Eric Ward, Unsplash Licence). Silhouette on
 * purpose. This page sets stress scores beside real, named chief
 * executives, and a recognisable face here would read as "this is one of
 * them". Nobody in this picture can be mistaken for anyone.
 *
 * THE MOTION is a title sequence, and each part has one job.
 *   The photo starts slightly close and eases back over three seconds:
 *     an establishing shot, so the room arrives before the words do.
 *   The headline rises word by word from behind its own baseline, so it
 *     reads in order rather than landing all at once.
 *   The lede and the two actions follow it, in reading order.
 *   On scroll the photo travels slower than the page and the text lifts
 *     away, so leaving the hero feels like moving through it rather than
 *     past it.
 * Under prefers-reduced-motion none of it runs: the frame is simply there.
 *
 * Scroll is read through Motion's useScroll, never a window listener, so
 * nothing here runs on the main thread per frame or re-renders React.
 */
export default function Hero({ eyebrow, title, lede, tone, onNavigate }: Props) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });

  // Depth: the photo lags the page, the words leave a little faster.
  const photoY = useTransform(scrollYProgress, [0, 1], ["0%", "22%"]);
  const copyY = useTransform(scrollYProgress, [0, 1], ["0%", "-18%"]);
  const copyOpacity = useTransform(scrollYProgress, [0, 0.7], [1, 0]);

  const words = title.split(" ");

  return (
    <section ref={ref} className="xhero" aria-labelledby="xhero-title">
      <motion.div className="xhero__media" style={reduce ? undefined : { y: photoY }} aria-hidden="true">
        <motion.picture
          initial={reduce ? false : { scale: 1.14 }}
          animate={{ scale: 1 }}
          transition={{ duration: 3.2, ease: EASE }}
        >
          <source
            type="image/webp"
            srcSet="/hero/skyline-1280.webp 1280w, /hero/skyline-2400.webp 2400w"
            sizes="100vw"
          />
          <img
            src="/hero/skyline-1280.jpg"
            alt=""
            width={2400}
            height={1600}
            fetchPriority="high"
            className="xhero__img"
          />
        </motion.picture>
      </motion.div>

      {/* Two gradients, two jobs: the side one keeps the type legible over
          a bright sky, the bottom one dissolves the photo into the page so
          the hero has no hard lower edge. */}
      <div className="xhero__scrim" aria-hidden="true" />

      <motion.div
        className="inner xhero__copy"
        style={reduce ? undefined : { y: copyY, opacity: copyOpacity }}
      >
        <motion.p
          className="xhero__eyebrow"
          initial={reduce ? false : { opacity: 0, letterSpacing: "0.6em" }}
          animate={{ opacity: 1, letterSpacing: "0.32em" }}
          transition={{ duration: 1.4, delay: 0.25, ease: EASE }}
        >
          <i style={{ background: `var(--${tone})` }} aria-hidden="true" />
          {eyebrow}
        </motion.p>

        {/* The space between words sits outside each mask, as a plain text
            node in the heading. Inside the mask it was the last thing in an
            inline-block, where trailing whitespace collapses away, and the
            headline rendered as "TheCEO'svoicedid". The aria-label carries
            the sentence whole, so a screen reader hears one heading rather
            than eight separate words. */}
        <h1 id="xhero-title" className="xhero__title" aria-label={title}>
          {words.map((word, i) => (
            <Fragment key={`${word}-${i}`}>
              <span className="xhero__mask" aria-hidden="true">
                <motion.span
                  className="xhero__word"
                  initial={reduce ? false : { y: "110%" }}
                  animate={{ y: "0%" }}
                  transition={{ duration: 1.1, delay: 0.45 + i * 0.07, ease: EASE }}
                >
                  {word}
                </motion.span>
              </span>
              {i < words.length - 1 ? " " : null}
            </Fragment>
          ))}
        </h1>

        {lede ? (
          <motion.p
            className="xhero__lede"
            initial={reduce ? false : { opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 1, delay: 0.55 + words.length * 0.07, ease: EASE }}
          >
            {lede}
          </motion.p>
        ) : null}

        <motion.div
          className="xhero__actions"
          initial={reduce ? false : { opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 1, delay: 0.7 + words.length * 0.07, ease: EASE }}
        >
          <a
            className="pill pill--solid"
            href="#calls"
            onClick={(e) => {
              e.preventDefault();
              onNavigate("calls");
            }}
          >
            See the calls
          </a>
          <a
            className="pill pill--glass"
            href="#market"
            onClick={(e) => {
              e.preventDefault();
              onNavigate("market");
            }}
          >
            Open the terminal
          </a>
        </motion.div>
      </motion.div>
    </section>
  );
}
