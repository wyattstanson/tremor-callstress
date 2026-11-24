"use client";

import { useMemo, useState } from "react";
import type { Panel, CallRow } from "@/lib/api";
import { moveClass, pct, signedBar } from "@/lib/api";

type SortKey = "composite" | "ticker" | "call_date";

export default function CallsView({ panel }: { panel: Panel }) {
  const [sort, setSort] = useState<SortKey>("composite");
  const [query, setQuery] = useState("");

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
            r.call_id.toLowerCase().includes(q) || r.ticker.toLowerCase().includes(q),
        )
      : panel.rows;
    const sorted = [...filtered];
    if (sort === "composite") sorted.sort((a, b) => b.composite - a.composite);
    if (sort === "ticker") sorted.sort((a, b) => a.ticker.localeCompare(b.ticker));
    if (sort === "call_date") sorted.sort((a, b) => b.call_date.localeCompare(a.call_date));
    return sorted;
  }, [panel.rows, query, sort]);

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Calls</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            {panel.n_calls} scored calls, most stressed first
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            The band is each call&apos;s percentile <em>within this panel</em>, not an
            absolute stress level. Because bands are assigned by percentile, any panel
            splits into five equal colour groups — read the bar lengths, not the spread
            of colour.
          </p>

          <div
            style={{
              display: "flex",
              gap: "var(--space-3)",
              marginTop: "var(--space-8)",
              flexWrap: "wrap",
            }}
          >
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter by ticker or call"
              aria-label="Filter calls"
              style={{
                background: "var(--surface-raised)",
                border: "1px solid var(--border-strong)",
                borderRadius: "var(--radius-sm)",
                color: "var(--ink-hi)",
                padding: "10px var(--space-4)",
                font: "inherit",
                minWidth: "16rem",
              }}
            />
            {/* A segmented control, not three buttons.

                These were btn--primary / btn--ghost, so the chosen sort wore
                the acid green CTA. That colour is for actions; sort order is
                a state, and dressing a state as a call to action made the
                row read as three things competing to be pressed. One
                bordered group with the selected segment inverted says
                "one of these is on" without spending a semantic colour. */}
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
          </div>

          <div className="tablewrap" style={{ marginTop: "var(--space-6)" }}>
            <table>
              <thead>
                <tr>
                  <th>Call</th>
                  <th>Ticker</th>
                  <th>Stress</th>
                  <th>Band</th>
                  {returnCols.map((c) => (
                    <th key={c}>{c.replace("car_", "CAR ")}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <Row key={r.call_id} row={r} peak={peak} returnCols={returnCols} />
                ))}
              </tbody>
            </table>
          </div>

          {rows.length === 0 ? (
            <p className="note" style={{ marginTop: "var(--space-6)" }}>
              No call matches “{query}”.
            </p>
          ) : null}
        </div>
      </section>
    </div>
  );
}

function Row({
  row,
  peak,
  returnCols,
}: {
  row: CallRow;
  peak: number;
  returnCols: string[];
}) {
  const bar = signedBar(row.composite, peak);
  return (
    <tr>
      <td className="text">{row.call_id}</td>
      <td>{row.ticker}</td>
      <td>
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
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
        </div>
      </td>
      <td>
        <span className="pill" style={{ ["--pill-dot" as string]: `var(--stress-${row.band_key})` }}>
          <span className="pill__dot" />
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
