"use client";

import { motion, useReducedMotion, type Variants } from "motion/react";
import { Fragment } from "react";
import { EASE } from "@/components/motion/Reveal";

interface Props {
  text: string;
  as?: "h1" | "h2";
  className?: string;
  id?: string;
  /** Seconds before the first word moves. */
  delay?: number;
  /**
   * "mount" plays as soon as it renders, for the first thing on a screen.
   * "view" waits until it scrolls in, for headings further down.
   */
  trigger?: "mount" | "view";
}

/**
 * The house title sequence: each word rises from behind its own baseline,
 * in reading order.
 *
 * It began as the hero's alone, which is why the hero felt finished and
 * every other screen felt like a template: the one piece of typography
 * with any life in it appeared once. Every page head and chapter heading
 * now uses this, so the product has one voice rather than a landing page
 * and some forms.
 *
 * WHO WATCHES THE VIEWPORT. The heading does, never the words. A word
 * starts translated fully below its mask, and the mask clips it, so an
 * IntersectionObserver on the word sees an element that is entirely
 * clipped and never reports it visible: the first version of this put
 * whileInView on each word, and every chapter heading on the page stayed
 * invisible for good. The heading is never clipped, so it observes, and
 * the words follow it through variants.
 *
 * The space between words sits outside each mask, as a plain text node.
 * Inside the mask it was the last thing in an inline-block, where trailing
 * whitespace collapses away, and the hero once rendered "TheCEO'svoicedid".
 * The aria-label carries the sentence whole, so a screen reader hears one
 * heading rather than separate words.
 */
export default function Title({
  text,
  as = "h2",
  className,
  id,
  delay = 0,
  trigger = "view",
}: Props) {
  const reduce = useReducedMotion();
  const words = text.split(" ");

  if (reduce) {
    const Plain = as;
    return (
      <Plain id={id} className={className}>
        {text}
      </Plain>
    );
  }

  const Tag = as === "h1" ? motion.h1 : motion.h2;
  const play =
    trigger === "mount"
      ? { animate: "shown" }
      : {
          whileInView: "shown",
          // Same reasoning as Reveal: a heading scrolled past by an anchor
          // jump or a restored position must still arrive.
          viewport: { once: true, margin: "100000px 0px -6% 0px" },
        };

  return (
    <Tag id={id} className={className} aria-label={text} initial="hidden" {...play}>
      {words.map((word, i) => {
        const rise: Variants = {
          hidden: { y: "110%" },
          shown: { y: "0%", transition: { duration: 1, delay: delay + i * 0.06, ease: EASE } },
        };
        return (
          <Fragment key={`${word}-${i}`}>
            <span className="tmask" aria-hidden="true">
              <motion.span className="tword" variants={rise}>
                {word}
              </motion.span>
            </span>
            {i < words.length - 1 ? " " : null}
          </Fragment>
        );
      })}
    </Tag>
  );
}
