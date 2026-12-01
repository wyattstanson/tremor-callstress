"use client";

import { useMemo, useState } from "react";
import type { Panel, CallRow } from "@/lib/api";
import { moveClass, pct, signedBar } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import PageHead from "@/components/PageHead";
import StressStrip from "@/components/StressStrip";
import Reveal from "@/components/motion/Reveal";

type SortKey = "composite" | "ticker" | "call_date";

export default function CallsView({ panel }: { panel: Panel }) {
  const [sort, setSort] = useState<SortKey>("composite");
  const [query, setQuery] = useState("");
  // One call lit at a time, shared by the strip and the table, so pointing
  // at either shows where that call sits in the other.
  const [active, setActive] = useState<string | null>(null);

  const peak = useMemo(
    () => Math.max(...panel.rows.map((r) => Math.abs(r.composite)), 1e-9),
    [panel.rows],
  );

  const returnCols = useMemo(() => {
    const first = panel.rows[0];
    return first ? Object.keys(first.returns) : [];
  }, [panel.rows]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? panel.rows.filter(
          (r) =>
            r.call_id.toLowerCase().includes(q) ||
            r.ticker.toLowerCase().includes(q) ||
            callLabel(r.call_id).period.toLowerCase().includes(q),
        )
      : panel.rows;
    const sorted = [...filtered];
    if (sort === "composite") sorted.sort((a, b) => b.composite - a.composite);
    if (sort === "ticker") sorted.sort((a, b) => a.ticker.localeCompare(b.ticker));
    if (sort === "call_date") sorted.sort((a, b) => b.call_date.localeCompare(a.call_date));
    return sorted;
  }, [panel.rows, query, sort]);

  const pick = (callId: string) => {
    setQuery("");
    setActive(callId);
    // After the filter clears, the row exists; scroll to it on the next frame.
    requestAnimationFrame(() =>
      document.getElementById(`call-${callId}`)?.scrollIntoView({ behavior: "smooth", block: "center" }),
    );
  };

  return (
    <div className="view">
      <PageHead
        seed={11}
        frame={{ origin: "0% 22%", zoom: 1.85 }}
        eyebrow={`Calls · ${panel.n_calls} scored`}
        title={`${panel.n_calls} scored calls, most stressed first`}
        lede={
          <p>
            The band is each call&apos;s percentile <em>within this panel</em>, not an absolute
            stress level. Bands are assigned by percentile, so any panel splits into five equal
            colour groups: read the distances, not the spread of colour.
          </p>
        }
      />

      <section className="workband">
        <div className="inner">
          <Reveal>
            <StressStrip rows={panel.rows} active={active} onActive={setActive} onPick={pick} />
          </Reveal>

          <Reveal delay={0.1} className="toolbar">
            <label className="search">
              <span className="sr-only">Filter calls</span>
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <circle cx="7" cy="7" r="5" fill="none" stroke="currentColor" strokeWidth="1.5" />
                <path d="m11 11 3.5 3.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="square" />
              </svg>
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ticker, quarter or call"
                type="search"
              />
            </label>
            {/* A segmented control, not three buttons: sort order is a state,
                not an action, so the selected segment inverts rather than
                wearing a call-to-action colour. */}
            <div className="seg" role="group" aria-label="Sort order">
              {(["composite", "ticker", "call_date"] as SortKey[]).map((k) => (
                <button
                  key={k}
                  type="button"
                  className="seg__btn"
                  aria-pressed={sort === k}
                  onClick={() => setSort(k)}
                >
                  {k === "composite" ? "Stress" : k === "ticker" ? "Ticker" : "Date"}
                </button>
              ))}
            </div>
            <span className="toolbar__count mono-nums" aria-live="polite">
              {rows.length === panel.rows.length ? `${rows.length} calls` : `${rows.length} of ${panel.rows.length}`}
            </span>
          </Reveal>

          <Reveal delay={0.15}>
            <div className="tablewrap tablewrap--bare">
              <table className="calls">
                <caption className="sr-only">Every scored call with its stress score, band and abnormal returns</caption>
                <thead>
                  <tr>
                    <th scope="col">Call</th>
                    <th scope="col">Stress</th>
                    <th scope="col">Band</th>
                    {returnCols.map((c) => (
                      <th scope="col" key={c}>
                        {c.replace("car_", "CAR ").replace("_", "–")}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, i) => (
                    <Row
                      key={r.call_id}
                      row={r}
                      i={i}
                      peak={peak}
                      returnCols={returnCols}
                      on={active === r.call_id}
                      onActive={setActive}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          </Reveal>

          {rows.length === 0 ? (
            <p className="empty">
              No call matches “{query}”.{" "}
              <button type="button" className="textbtn" onClick={() => setQuery("")}>
                Clear the filter
              </button>
            </p>
          ) : null}
        </div>
      </section>
    </div>
  );
}

function Row({
  row,
  i,
  peak,
  returnCols,
  on,
  onActive,
}: {
  row: CallRow;
  i: number;
  peak: number;
  returnCols: string[];
  on: boolean;
  onActive: (id: string | null) => void;
}) {
  const bar = signedBar(row.composite, peak);
  const { ticker, period } = callLabel(row.call_id);
  return (
    <tr
      id={`call-${row.call_id}`}
      className={on ? "is-on" : undefined}
      style={{ ["--i" as string]: Math.min(i, 24) }}
      onMouseEnter={() => onActive(row.call_id)}
      onMouseLeave={() => onActive(null)}
    >
      <td className="text">
        <span className="callname">
          <b>{ticker}</b>
          <span>{period || row.call_id}</span>
        </span>
      </td>
      <td>
        <span className="stressbar">
          <span className="mono-nums">
            {row.composite >= 0 ? "+" : ""}
            {row.composite.toFixed(3)}
          </span>
          <span className="zbar" aria-hidden="true">
            <i
              style={{
                width: `${bar.width}%`,
                left: `${bar.left}%`,
                background: `var(--stress-${row.band_key})`,
              }}
            />
          </span>
        </span>
      </td>
      <td>
        <span className="chip" style={{ ["--chip" as string]: `var(--stress-${row.band_key})` }}>
          <i aria-hidden="true" />
          {row.band_label}
        </span>
      </td>
      {returnCols.map((c) => {
        const v = row.returns[c];
        return (
          <td key={c} className={moveClass(v)}>
            {pct(v)}
          </td>
        );
      })}
    </tr>
  );
}
