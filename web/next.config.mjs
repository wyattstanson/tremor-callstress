/** @type {import('next').NextConfig} */
const API = process.env.TREMOR_API ?? "http://127.0.0.1:8000";

const nextConfig = {
  reactStrictMode: true,
  // Proxy the API through Next in development so the browser makes same-origin
  // requests. The FastAPI CORS allowlist still exists as the real control; this
  // just keeps the client code free of absolute URLs and environment branching.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default nextConfig;
