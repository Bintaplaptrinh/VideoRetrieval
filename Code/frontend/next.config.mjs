const backendUrl = process.env.BACKEND_URL || "http://127.0.0.1:8001";

/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    proxyClientMaxBodySize: process.env.NEXT_PROXY_BODY_LIMIT || "250mb",
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
      {
        source: "/media",
        destination: `${backendUrl}/media`,
      },
    ];
  },
};

export default nextConfig;
