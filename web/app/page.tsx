"use client";

import { useEffect, useState } from "react";
import Dock, { type DockApp } from "@/components/Dock";
import {
  CallsIcon,
  HealthIcon,
  LiveIcon,
  MarketIcon,
  VerdictIcon,
  Voiceprint,
} from "@/components/Icons";
import CallsView from "@/components/views/CallsView";
import HealthView from "@/components/views/HealthView";
import LiveView from "@/components/views/LiveView";
import MarketView from "@/components/views/MarketView";
import VerdictView from "@/components/views/VerdictView";
import { ApiError, getPanel, type Panel } from "@/lib/api";

const APPS: DockApp[] = [
  { id: "verdict", label: "Verdict", icon: <VerdictIcon /> },
  { id: "calls", label: "Calls", icon: <CallsIcon /> },
  { id: "live", label: "Live transcription", icon: <LiveIcon /> },
  { id: "market", label: "Market", icon: <MarketIcon /> },
  { id: "health", label: "Stack", icon: <HealthIcon /> },
];

const VALID = new Set(APPS.map((a) => a.id));

export default function Home() {
  const [view, setView] = useState("verdict");
  const [panel, setPanel] = useState<Panel | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Views are addressable by hash so a particular screen can be linked.
  useEffect(() => {
    const apply = () => {
      const id = window.location.hash.replace("#", "");
      if (VALID.has(id)) setView(id);
    };
    apply();
    window.addEventListener("hashchange", apply);
    return () => window.removeEventListener("hashchange", apply);
  }, []);

  useEffect(() => {
    let cancelled = false;
    getPanel()
      .then((p) => {
        if (!cancelled) setPanel(p);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setError(
          e instanceof ApiError
            ? e.status === 503
              ? "No completed study yet. Run scripts/run_transcript_study.py, then reload."
              : e.message
            : "Could not reach the API on port 8000.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const select = (id: string) => {
    setView(id);
    window.location.hash = id;
  };

  return (
    <>
      <header className="masthead">
        <div className="inner masthead__row">
          {/* The logo goes home. It was inert text, which is the first thing
              anyone tries when they are lost in a single-page app. */}
          <a
            className="brandmark"
            href="#verdict"
            onClick={(e) => {
              e.preventDefault();
              select("verdict");
            }}
            aria-label="Tremor — back to the verdict"
          >
            <Voiceprint />
            Tremor
          </a>
          <span className="caption">
            {panel
              ? `${panel.n_calls} calls · ${panel.n_companies} companies · scored blind to the market`
              : "connecting…"}
          </span>
        </div>
      </header>

      <main>
        {error ? (
          <section className="band hero">
            <div className="inner">
              <span className="label" style={{ color: "var(--stress-elevated)" }}>
                Not ready
              </span>
              <h1 className="display-lg" style={{ marginTop: "var(--space-4)" }}>
                {error}
              </h1>
              <p className="note" style={{ marginTop: "var(--space-5)" }}>
                Start the API with{" "}
                <code className="data-md">uvicorn platform_api.api:app --port 8000</code>{" "}
                from the project root.
              </p>
            </div>
          </section>
        ) : null}

        {/* A skeleton of the verdict, not a spinner.

            The panel is one fetch of a fixed shape, so the page already
            knows what is coming: a headline, a lede and four statistics.
            Drawing that outline means the layout does not jump when the
            data lands, and the wait reads as "this screen, loading" rather
            than "something, somewhere". The live voiceprint stays as the
            one moving element, because it is the product's own mark. */}
        {!error && !panel ? (
          <section className="band hero" aria-busy="true" aria-label="Loading the panel">
            <div className="inner hero__inner">
              <Voiceprint live />
              <span className="skel skel--eyebrow" />
              <span className="skel skel--hero" />
              <span className="skel skel--hero skel--hero-short" />
              <span className="skel skel--lede" />
              <div className="strip" style={{ marginTop: "var(--space-12)" }}>
                {[0, 1, 2, 3].map((i) => (
                  <div className="stat" key={i}>
                    <span className="skel skel--label" />
                    <span className="skel skel--figure" />
                    <span className="skel skel--line" />
                  </div>
                ))}
              </div>
              <p className="sr-only">Loading the panel…</p>
            </div>
          </section>
        ) : null}

        {panel && view === "verdict" ? <VerdictView panel={panel} onNavigate={select} /> : null}
        {panel && view === "calls" ? <CallsView panel={panel} /> : null}
        {view === "live" ? <LiveView /> : null}
        {panel && view === "market" ? <MarketView panel={panel} /> : null}
        {view === "health" ? <HealthView /> : null}
      </main>

      <Dock apps={APPS} active={view} onSelect={select} />
    </>
  );
}
