"use client";

import { useEffect, useState } from "react";
import { zoneTime } from "@/lib/launchpad";

const CITIES = [
  ["New York", "America/New_York"],
  ["London", "Europe/London"],
  ["Hong Kong", "Asia/Hong_Kong"],
  ["Tokyo", "Asia/Tokyo"],
  ["Sydney", "Australia/Sydney"],
] as const;

/**
 * The current time, ticking once a second, owned by whoever reads it.
 *
 * Null until mounted: the page is a static export, and a time baked in at
 * build would be wrong for everyone who loads it. Each reader keeps its own
 * timer so a second ticking redraws a clock, not the whole workspace.
 */
export function useNow(): Date | null {
  const [now, setNow] = useState<Date | null>(null);
  useEffect(() => {
    setNow(new Date());
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  return now;
}

/** The world-clock column: the financial centres, read off the tz database. */
export default function Clocks() {
  const now = useNow();
  return (
    <ol className="clk">
      {CITIES.map(([city, tz]) => {
        const z = now ? zoneTime(now, tz) : null;
        return (
          <li key={tz} className="clk__i">
            <span className="clk__row">
              <span className="clk__t">
                {z ? z.hm : "--:--"}
                <small>{z ? `:${z.s}` : ""}</small>
              </span>
              <span className="clk__z">{z ? z.day : ""}</span>
            </span>
            <span className="clk__c">
              {city}
              <span className="clk__chip">{z ? z.offset : "UTC"}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}

/** The single clock in the command line: local time, to the second. */
export function CmdClock() {
  const now = useNow();
  if (!now) return <span className="lp-cmd__clock">--:--:--</span>;
  const date = now
    .toLocaleDateString("en-US", { weekday: "short", day: "2-digit", month: "short", year: "numeric" })
    .replace(/,/g, "")
    .toUpperCase();
  return (
    <span className="lp-cmd__clock">
      <span className="lp-cmd__date">{date}</span>
      <b>{now.toLocaleTimeString("en-GB", { hour12: false })}</b>
    </span>
  );
}
