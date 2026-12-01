"use client";

import { motion, useReducedMotion } from "motion/react";
import type { WindowResult } from "@/lib/api";
import { EASE } from "@/components/motion/Reveal";
import { windowPhrase } from "@/lib/panel";
import { linear, ticks } from "@/lib/plot";

const AXIS = ticks(-1, 1, 0.5);

/**
 * Spearman's rho per event window, on the whole range rho can take.
 *
 * The full -1 to +1 axis is the point. On an axis zoomed to fit the data,
 * values of 0.03 and -0.05 would spread across the width and look like a
 * pattern; on the axis the statistic actually lives on, they sit on the
 * zero line, which is what "no predictive power" looks like. The table
 * below keeps every exact figure.
 *
 * One series, so no legend: the heading names it. The placebo is a hollow
 * dot and says "placebo" in words, so it is never told apart by colour
 * alone. Each dot is focusable and carries its numbers for a screen reader
 * and in a tooltip.
 */
export default function RhoChart({ windows }: { windows: WindowResult[] }) {
  const reduce = useReducedMotion();
  const x = linear([-1, 1], [0, 100]);

  return (
    <figure className="rho">
      <figcaption className="rho__cap">
        Rank correlation between the stress score and the move that followed, per window.
      </figcaption>
      <ol className="rho__rows">
        {windows.map((w, i) => (
          <li key={w.window} className={w.is_placebo ? "rho__row rho__row--placebo" : "rho__row"}>
            <span className="rho__label">
              <b className="mono-nums">{w.window}</b>
              <span>{windowPhrase(w.window)}</span>
            </span>
            <span className="rho__track">
              {AXIS.map((t) => (
                <i key={t} className={t === 0 ? "rho__tick rho__tick--zero" : "rho__tick"} style={{ left: `${x(t)}%` }} />
              ))}
              <motion.span
                className="rho__line"
                aria-hidden="true"
                initial={reduce ? false : { scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true, margin: "100000px 0px -8% 0px" }}
                transition={{ duration: 1.1, delay: i * 0.08, ease: EASE }}
              />
              <motion.span
                className="rho__dot"
                tabIndex={0}
                role="img"
                aria-label={`${w.window}${w.is_placebo ? ", placebo" : ""}: rho ${w.spearman_rho.toFixed(3)}, permutation p ${w.permutation_p.toFixed(3)}, n ${w.n}`}
                style={{ left: `${x(w.spearman_rho)}%` }}
                initial={reduce ? false : { scale: 0, opacity: 0 }}
                whileInView={{ scale: 1, opacity: 1 }}
                viewport={{ once: true, margin: "100000px 0px -8% 0px" }}
                transition={{ type: "spring", stiffness: 380, damping: 22, delay: 0.5 + i * 0.08 }}
              >
                <span className="rho__tip" role="presentation">
                  ρ {w.spearman_rho >= 0 ? "+" : ""}
                  {w.spearman_rho.toFixed(3)} · p {w.permutation_p.toFixed(3)} · n {w.n}
                </span>
              </motion.span>
            </span>
            <span className="rho__val mono-nums">
              {w.spearman_rho >= 0 ? "+" : ""}
              {w.spearman_rho.toFixed(3)}
              {w.is_placebo ? <em>placebo</em> : null}
            </span>
          </li>
        ))}
      </ol>
      <div className="rho__axis" aria-hidden="true">
        <span />
        <span className="rho__axis-track">
          {AXIS.map((t) => (
            <i key={t} style={{ left: `${x(t)}%` }}>
              {t > 0 ? "+" : ""}
              {t}
            </i>
          ))}
        </span>
        <span />
      </div>
      <div className="rho__axis rho__axis--legend">
        <span />
        <p className="rho__legend">
          <span>calmer did better</span>
          <span>no relation</span>
          <span>stressed did better</span>
        </p>
        <span />
      </div>
    </figure>
  );
}
