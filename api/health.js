export const config = {
  runtime: "nodejs",
};

function getBackendConfig() {
  const baseUrl = (process.env.BACKEND_URL || "").trim().replace(/\/+$/, "");
  const secret = (process.env.BACKEND_SECRET || "").trim();
  return { baseUrl, secret };
}

export async function GET() {
  const { baseUrl, secret } = getBackendConfig();
  if (!baseUrl) {
    return new Response(
      JSON.stringify({
        status: "unconfigured",
        error: "BACKEND_URL is not configured on Vercel.",
        hint: "Run ./start-mac-host.sh on your Mac and either paste the trycloudflare.com URL into the Engine Connection panel or set BACKEND_URL in Vercel Environment Variables.",
      }),
      {
        status: 503,
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      }
    );
  }

  try {
    const headers = {};
    if (secret) headers["X-API-Key"] = secret;

    const upstream = await fetch(`${baseUrl}/api/health`, {
      headers,
      signal: AbortSignal.timeout(15000),
    });

    const text = await upstream.text();
    return new Response(text, {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store",
      },
    });
  } catch (err) {
    return new Response(
      JSON.stringify({
        status: "offline",
        error: `Could not reach Mac backend: ${err?.message || err}`,
      }),
      {
        status: 502,
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      }
    );
  }
}
