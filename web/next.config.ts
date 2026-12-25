import type { NextConfig } from "next";

const backend = (process.env.BACKEND_URL ?? "http://localhost:8000").replace(/\/$/, "");

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  output: "standalone",
  experimental: {
    // Forwarded requests: an answer can take longer than the 30 s default, and
    // uploads may be as large as the backend allows (MAX_UPLOAD_MB, 25 by default).
    proxyTimeout: 120_000,
    proxyClientMaxBodySize: "30mb",
  },
  // The browser talks to this app only; /api is forwarded to the Python service.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};

export default nextConfig;
