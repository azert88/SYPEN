import type { NextConfig } from "next";

// Static export served by the agent service at /platform (see scripts/copy-export.mjs).
const config: NextConfig = {
  output: "export",
  basePath: "/platform",
  trailingSlash: true,
  images: { unoptimized: true },
  reactStrictMode: true,
};

export default config;
