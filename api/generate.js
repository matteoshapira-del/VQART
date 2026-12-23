export const config = {
  runtime: "nodejs",
  maxDuration: 300,
};

function getBackendConfig() {
  const baseUrl = (process.env.BACKEND_URL || "").trim().replace(/\/+$/, "");
  const secret = (process.env.BACKEND_SECRET || "").trim();
  return { baseUrl, secret };
}

export async function POST(request) {
  const { baseUrl, secret } = getBackendConfig();
  if (!baseUrl) {
    return new Response(
      JSON.stringify({
        error: "BACKEND_URL is not configured on Vercel.",
        hint: "Connect directly to your Mac Cloudflare Tunnel via the Engine panel, or set BACKEND_URL in Vercel project settings.",
      }),
      {
        status: 503,
        headers: { "Content-Type": "application/json" },
      }
    );
  }

  let body;
  try {
    body = await request.text();
  } catch (err) {
    return new Response(JSON.stringify({ error: `Failed to read body: ${err}` }), {
      status: 400,
      headers: { "Content-Type": "application/json" },
    });
  }

  const headers = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  };
  if (secret) headers["X-API-Key"] = secret;

  const controller = new AbortController();
  const onAbort = () => controller.abort();
  if (request.signal) {
    request.signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    const upstream = await fetch(`${baseUrl}/api/generate`, {
      method: "POST",
      headers,
      body,
      signal: controller.signal,
    });

    if (!upstream.ok || !upstream.body) {
      const errText = await upstream.text().catch(() => "Upstream error");
      return new Response(errText, {
        status: upstream.status || 502,
        headers: {
          "Content-Type": upstream.headers.get("content-type") || "application/json",
        },
      });
    }

    // Stream SSE directly without buffering
    return new Response(upstream.body, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
      },
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      return new Response(null, { status: 499 });
    }
    return new Response(
      JSON.stringify({ error: `Mac backend unreachable: ${err?.message || err}` }),
      {
        status: 502,
        headers: { "Content-Type": "application/json" },
      }
    );
  }
}
