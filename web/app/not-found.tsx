import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Not found — Tremor",
  description: "No such page. The platform is a single screen with five views.",
};

/**
 * The 404.
 *
 * Next ships a bare "404 | This page could not be found" on a white page,
 * which is the clearest tell that nobody looked past the happy path. This
 * one is in the product's own voice and, more usefully, says what the
 * address space actually is: the platform is one route with five views
 * behind hashes, so almost every wrong URL is a wrong hash and the list
 * below is the whole map.
 *
 * Server-rendered on purpose — no client bundle for a page whose job is to
 * hand the reader a link.
 */
const VIEWS = [
  ["#verdict", "Verdict", "the finding, and every reason to doubt it"],
  ["#calls", "Calls", "all 32 scored calls and what the price did next"],
  ["#live", "Live", "listen through the microphone, or run a recording"],
  ["#market", "Market", "the terminal: candles, tape and the event window"],
  ["#health", "Stack", "the five model boundaries, probed live"],
] as const;

export default function NotFound() {
  return (
    <main>
      <section className="band hero">
        <div className="inner hero__inner">
          <span className="label" style={{ color: "var(--stress-elevated)" }}>
            404
          </span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-4)" }}>
            No such page
          </h1>
          <p className="hero__lede">
            Tremor is one screen with five views. If you followed a link with a
            hash on the end, the view it names no longer exists under that
            spelling.
          </p>

          <ul className="nf" style={{ marginTop: "var(--space-10)" }}>
            {VIEWS.map(([href, name, what]) => (
              <li key={href}>
                <a href={`/${href}`}>
                  <span className="nf__name">{name}</span>
                  <span className="nf__what">{what}</span>
                  <span className="nf__href mono-nums">{href}</span>
                </a>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </main>
  );
}
