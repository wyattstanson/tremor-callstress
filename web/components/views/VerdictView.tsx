"use client";

import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import { useRef } from "react";
import type { Panel } from "@/lib/api";
import { pct, moveClass } from "@/lib/api";
import { groupExcluded, headlineFor, sharedReason } from "@/lib/panel";
import Chapter from "@/components/Chapter";
import Hero from "@/components/Hero";
import RhoChart from "@/components/RhoChart";
import CountUp from "@/components/motion/CountUp";
import Reveal, { EASE } from "@/components/motion/Reveal";
import Title from "@/components/motion/Title";

/**
 * Which token colours the verdict.
 *
 * A null and an underpowered panel both read market-flat, never signal-miss:
 * "we found nothing" is not a failure, and colouring it red would editorialise
 * the result. Only a confounded run gets the miss colour.
 */
function verdictToken(verdict: string): string {
  if (verdict.startsWith("UNDERPOWERED") || verdict.startsWith("NO PREDICTIVE")) {
    return "market-flat";
  }
  if (verdict.startsWith("CONFOUNDED")) return "signal-miss";
  if (verdict.startsWith("POSSIBLE")) return "stress-elevated";
  return "signal-hit";
}

export default function VerdictView({
  panel,
  onNavigate,
}: {
  panel: Panel;
  onNavigate: (view: string) => void;
}) {
  const head = headlineFor(panel.verdict, panel.n_calls);
  const live = panel.windows.filter((w) => !w.is_placebo);
  const placebo = panel.windows.find((w) => w.is_placebo);

  return (
    <div className="view">
      <Hero
        eyebrow={`${panel.n_calls} calls · scored blind to the market`}
        title={head.title}
        lede={head.lede}
        tone={verdictToken(panel.verdict)}
        onNavigate={onNavigate}
      />

      {/* The verdict exactly as the study wrote it, so the plain-English
          headline above never stands in for it. Set as a record, with its
          source and time, because that is what it is. */}
      <section className="record">
        <Reveal className="inner record__row">
          <span className="eyebrow eyebrow--quiet">
            <i aria-hidden="true" />
            As the study wrote it
          </span>
          <p className="record__text">{panel.verdict}</p>
          <span className="record__when mono-nums">
            {new Date(panel.generated_at).toLocaleString(undefined, {
              dateStyle: "medium",
              timeStyle: "short",
            })}
          </span>
        </Reveal>
      </section>

      {/* The four numbers that bound the claim, set as large as the claim. */}
      <section className="figs-band">
        <div className="inner">
          <div className="figs">
            <Figure
              i={0}
              label="Calls scored"
              value={panel.n_calls}
              foot={
                panel.cleared_floor
                  ? `clears the ${panel.min_calls_required}-call floor`
                  : `floor for inference is ${panel.min_calls_required}`
              }
            />
            <Figure i={1} label="Companies" value={panel.n_companies} foot="quarters of one company are not independent" />
            <Figure i={2} label="Tests run" value={panel.n_tests} foot="no multiple-comparison correction" />
            <Figure i={3} label="Excluded" value={panel.excluded.length} foot="CEO delivered no prepared remarks" />
          </div>
        </div>
      </section>

      <Chapter
        id="test"
        n="01"
        kicker="The test"
        title="Did the tremor call the move?"
        lede={
          <p>
            One row per event window. The placebo covers the five trading days{" "}
            <em>before</em> the call, which the score cannot possibly predict. If the placebo
            were significant, the score would be tracking something already in the price.
          </p>
        }
      >
        <Reveal>
          <RhoChart windows={panel.windows} />
        </Reveal>

        <Reveal delay={0.1}>
          <div className="tablewrap tablewrap--bare">
            <table>
              {/* Spearman's rho is in the plot above, to three places, so it
                  is not repeated here. This table is what the plot cannot
                  show: the returns of the most and least stressed thirds,
                  and the permutation test on their spread. */}
              <caption className="sr-only">
                Mean abnormal return of the most and least stressed thirds of the panel, per window,
                with the permutation p-value of the spread
              </caption>
              <thead>
                <tr>
                  <th scope="col">Window</th>
                  <th scope="col">n</th>
                  <th scope="col" title="Mean abnormal return, most stressed third">Top ⅓</th>
                  <th scope="col" title="Mean abnormal return, least stressed third">Bottom ⅓</th>
                  <th scope="col">Spread</th>
                  <th scope="col" title="Permutation test on the spread">Perm. p</th>
                </tr>
              </thead>
              <tbody>
                {panel.windows.map((w) => (
                  <tr key={w.window} className={w.is_placebo ? "placebo" : undefined}>
                    <td className="text">
                      <strong>{w.window}</strong>
                      {w.is_placebo ? <span className="caption"> placebo</span> : null}
                    </td>
                    <td>{w.n}</td>
                    <td className={moveClass(w.top_tercile_car)}>{pct(w.top_tercile_car)}</td>
                    <td className={moveClass(w.bottom_tercile_car)}>{pct(w.bottom_tercile_car)}</td>
                    <td className={moveClass(w.spread)}>{pct(w.spread)}</td>
                    <td style={{ color: w.significant ? "var(--stress-acute)" : undefined }}>
                      {w.permutation_p.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Reveal>

        <Reveal delay={0.15}>
          <p className="chapter__foot">
            Top and bottom ⅓ are the mean abnormal returns of the most and least stressed thirds
            of the panel. {live.length} live window{live.length === 1 ? "" : "s"}, none significant at p&lt;0.05 on
            the permutation test
            {placebo
              ? `; placebo p=${placebo.permutation_p.toFixed(3)}, so there is no confound to explain away a result that does not exist`
              : ""}
            .
          </p>
        </Reveal>
      </Chapter>

      {/* Caveats straight after the result. Before it would bury the
          finding; anywhere later would bury the doubt. */}
      <Chapter id="doubt" n="02" kicker="The doubt" title="Every reason these numbers might mislead you">
        <ol className="doubts">
          {panel.caveats.map((c, i) => (
            <Reveal as="li" key={c} delay={i * 0.08} className="doubts__item">
              <span className="doubts__n mono-nums">{String(i + 1).padStart(2, "0")}</span>
              <p>{c}</p>
            </Reveal>
          ))}
        </ol>
      </Chapter>

      {panel.excluded.length > 0 ? (
        <Chapter
          id="excluded"
          n="03"
          kicker="Left out"
          title={`${panel.excluded.length} calls could not be scored`}
          lede={
            <p>
              At these companies the CFO or investor relations delivers the prepared remarks
              and the CEO appears only in Q&amp;A. The within-call design needs the same
              speaker in both sections, so there is no baseline. This is a sample-selection
              property of real calls, not a parsing bug.
            </p>
          }
        >
          <ExcludedList rows={panel.excluded} />
        </Chapter>
      ) : null}

      <Coda onNavigate={onNavigate} />
    </div>
  );
}

type Excluded = Panel["excluded"][number];

/**
 * Excluded calls, one line per company.
 *
 * The exclusion rule is about who delivers a company's prepared remarks, so
 * a company is the unit: three lines say what seven rows said, and the
 * quarters sit together where a reader can count them. The shared reason is
 * said once underneath; if the reasons ever differ, each line carries its
 * own and the difference is the point.
 */
export function ExcludedList({ rows }: { rows: Excluded[] }) {
  const shared = sharedReason(rows);
  const groups = groupExcluded(rows);
  const reasonFor = (ticker: string) =>
    rows.find((r) => r.ticker.toUpperCase() === ticker)?.reason || "no prepared remarks";

  return (
    <>
      <ul className="exl">
        {groups.map((g, i) => (
          <Reveal as="li" key={g.ticker} delay={i * 0.08} className="exl__row">
            <span className="exl__ticker mono-nums">{g.ticker}</span>
            <span className="exl__ceo">{g.ceos.length ? g.ceos.join(", ") : "CEO not identified"}</span>
            <span className="exl__periods">
              {g.periods.map((p) => (
                <span key={p} className="exl__q mono-nums">
                  {p}
                </span>
              ))}
            </span>
            {shared ? null : <span className="exl__why">{reasonFor(g.ticker)}</span>}
          </Reveal>
        ))}
      </ul>
      {shared ? (
        <p className="chapter__foot">
          All {rows.length}: {shared}.
        </p>
      ) : null}
    </>
  );
}

function Figure({ i, label, value, foot }: { i: number; label: string; value: number; foot: string }) {
  const reduce = useReducedMotion();
  return (
    <div className="fig">
      <motion.span
        className="fig__rule"
        aria-hidden="true"
        initial={reduce ? false : { scaleX: 0 }}
        whileInView={{ scaleX: 1 }}
        viewport={{ once: true, margin: "100000px 0px -8% 0px" }}
        transition={{ duration: 1.1, delay: i * 0.1, ease: EASE }}
      />
      <Reveal delay={0.1 + i * 0.1} y={16}>
        <span className="fig__label">{label}</span>
        <CountUp value={value} className="fig__value mono-nums" />
        <span className="fig__foot">{foot}</span>
      </Reveal>
    </div>
  );
}

/**
 * The close: the same city, later.
 *
 * The page opened on the photograph and used to end on a caption in
 * eleven-pixel type, which is a page that stops rather than finishes. The
 * coda returns to the skyline, lower in the frame where the lights are, and
 * hands the reader on to the two places they can go next, so the page ends
 * on a choice instead of the bottom margin.
 */
function Coda({ onNavigate }: { onNavigate: (view: string) => void }) {
  const ref = useRef<HTMLElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start end", "end start"] });
  const y = useTransform(scrollYProgress, [0, 1], ["-12%", "6%"]);

  return (
    <section ref={ref} className="coda" aria-labelledby="coda-title">
      <motion.div className="coda__plate" style={reduce ? undefined : { y }} aria-hidden="true">
        <picture>
          <source type="image/webp" srcSet="/hero/skyline-1280.webp 1280w, /hero/skyline-2400.webp 2400w" sizes="100vw" />
          <img src="/hero/skyline-1280.jpg" alt="" width={2400} height={1600} loading="lazy" className="coda__img" />
        </picture>
      </motion.div>
      <div className="coda__scrim" aria-hidden="true" />
      <div className="inner coda__copy">
        <Title id="coda-title" className="coda__title" text="Scored before the price was known." />
        <Reveal delay={0.3}>
          <p className="coda__lede">
            Every stress score was computed with no access to market data. Returns are joined only
            after the score exists, and the pipeline refuses to run if a return-shaped column
            ever reaches the features.
          </p>
          <div className="coda__actions">
            <a
              className="cta cta--solid"
              href="#calls"
              onClick={(e) => {
                e.preventDefault();
                onNavigate("calls");
              }}
            >
              See the calls
            </a>
            <a
              className="cta cta--glass"
              href="#market"
              onClick={(e) => {
                e.preventDefault();
                onNavigate("market");
              }}
            >
              Open the terminal
            </a>
          </div>
          <p className="coda__credit">
            Photograph by{" "}
            <a href="https://unsplash.com/photos/man-standing-near-window-V64sA9jiK7o">Eric Ward</a> on
            Unsplash.
          </p>
        </Reveal>
      </div>
    </section>
  );
}
