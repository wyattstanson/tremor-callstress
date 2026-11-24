import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Tremor",
  description:
    "Earnings-call vocal stress, scored blind to the market, then tested against the move that followed.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        {/* Three faces, each chosen for one job.

            Clash Display carries the headlines: a grotesk with real
            personality in the counters, so a number set in it looks drawn
            rather than defaulted. Satoshi runs the prose — it is the quiet
            one, and the point of it is that nothing in a paragraph shouts.

            IBM Plex Mono is every measured quantity. A terminal's voice is
            its monospace, and Plex has the right one: it comes out of the
            mainframe lineage this whole screen is imitating, and its zero is
            slashed, which matters when the difference between 0.08 and O.08
            is a reading of the data.

            Inter is gone deliberately. It is the default of every framework
            starter, so it reads as "nobody chose this" however good it is. */}
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link rel="preconnect" href="https://api.fontshare.com" />
        <link rel="preconnect" href="https://cdn.fontshare.com" crossOrigin="" />
        <link
          rel="stylesheet"
          href="https://api.fontshare.com/v2/css?f%5B%5D=clash-display@500,600,700&f%5B%5D=satoshi@400,500,700&display=swap"
        />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&display=swap"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
