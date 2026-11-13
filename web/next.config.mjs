// The browser only ever talks to Next.js. Next.js forwards /api/* to Flask,
// so there is no CORS (Cross Origin Resource Sharing) setup to get wrong and
// the Flask address never ships to the client.
const API_URL = process.env.API_URL || "http://127.0.0.1:5001";

/** @type {import('next').NextConfig} */
const nextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
  },
};

export default nextConfig;
