// What pages of this site may load. Inline scripts are allowed because Next.js
// and Google Analytics both use them. blob: covers the avatar's textures, which
// the 3D loader unpacks in the page.
const csp = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline' https://www.googletagmanager.com",
  "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
  "font-src 'self' https://fonts.gstatic.com",
  "img-src 'self' data: blob: https://*.google-analytics.com https://www.googletagmanager.com",
  "connect-src 'self' blob: https://*.google-analytics.com https://*.analytics.google.com https://www.googletagmanager.com",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'self'",
].join("; ");

const headers = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "X-Frame-Options", value: "SAMEORIGIN" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
];
// Development reloads code in ways this policy would block, and may read signs
// from the deployed site.
if (process.env.NODE_ENV === "production") {
  headers.push({ key: "Content-Security-Policy", value: csp });
}

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  headers: async () => [{ source: "/:path*", headers }],
}

module.exports = nextConfig
