/** @type {import('next').NextConfig} */
const API = process.env.TREMOR_API ?? "http://127.0.0.1:8000";

/**
 * Two builds from one source.
 *
 * LOCAL (default). Next serves the app and proxies /api/* to the FastAPI
 * service, so the browser makes same-origin requests and no component needs
 * an absolute URL. Note that `rewrites()` is evaluated during `next build`
 * and frozen into routes-manifest.json, so TREMOR_API has to be set for the
 * build, not for `next start` — scripts/run_platform.py checks that the
 * baked port matches the one it is about to use.
 *
 * DEPLOY (TREMOR_EXPORT=1). Every route in this app is prerendered, so the
 * whole UI exports to static files and FastAPI serves them beside its own
 * routes. That removes the Node runtime from the image entirely — one
 * process, one language, a much smaller container — and removes the baked
 * rewrite with it, because /api is then genuinely same-origin rather than
 * proxied. Rewrites are unsupported in an export, so they are omitted
 * rather than silently ignored.
 */
const exporting = process.env.TREMOR_EXPORT === "1";

const nextConfig = {
  reactStrictMode: true,
  ...(exporting
    ? { output: "export" }
    : {
        async rewrites() {
          return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
        },
      }),
};

export default nextConfig;
