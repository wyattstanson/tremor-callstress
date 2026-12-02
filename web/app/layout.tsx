import type { Metadata, Viewport } from "next";
import "./fonts.css";
import "./globals.css";
import "./house.css";
import "./launchpad.css";

export const metadata: Metadata = {
  title: "Tremor",
  description:
    "Earnings-call vocal stress, scored blind to the market, then tested against the move that followed.",
};

export const viewport: Viewport = {
  // The page is dark in every theme, so the browser chrome around it should
  // be too rather than flashing white above a near-black hero.
  themeColor: "#0a0e15",
  colorScheme: "dark",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        {/* Preloads for the first paint and nothing else. The hero photo is
            the largest element on the verdict view, so it is the LCP, and
            the headline weight is the one face visible before any scroll.
            Preloading every weight would compete with the photo for the
            same early bandwidth. */}
        <link
          rel="preload"
          as="image"
          href="/hero/skyline-2400.webp"
          imageSrcSet="/hero/skyline-1280.webp 1280w, /hero/skyline-2400.webp 2400w"
          imageSizes="100vw"
          type="image/webp"
          fetchPriority="high"
        />
        <link
          rel="preload"
          as="font"
          href="/fonts/general-sans/GeneralSans-500.woff2"
          type="font/woff2"
          crossOrigin=""
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
