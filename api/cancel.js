export const config = {
  runtime: "nodejs",
};

function getBackendConfig() {
  const baseUrl = (process.env.BACKEND_URL || "").trim().replace(/\/+$/, "");
  const secret = (process.env.BACKEND_SECRET || "").trim();
  return { baseUrl, secret };
}

export async function POST(request) {
  const { baseUrl, secret } = getBackendConfig();
  if (!baseUrl) {
    return new Response(JSON.stringify({ error: "BACKEND_URL is not configured." }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });
  }

  const url = new URL(request.url);
  let jobId = url.searchParams.get("job_id") || "";
  if (!jobId) {
    try {
      const data = await request.json();
      jobId = data?.job_id || "";
    } catch {
      // ignore empty body
    }
  }

  if (!jobId) {
    return new Response(JSON.stringify({ error: "Missing job_id" }), {
      status: 400,
      headers: { "Content-Type": "application/json" },
    });
  }

  try {
    const headers = {};
    if (secret) headers["X-API-Key"] = secret;
    const upstream = await fetch(
      `${baseUrl}/api/cancel/${encodeURIComponent(jobId)}`,
      { method: "POST", headers, signal: AbortSignal.timeout(10000) }
    );
    const text = await upstream.text();
    return new Response(text, {
      status: upstream.status,
      headers: { "Content-Type": "application/json" },
    });
  } catch (err) {
    return new Response(JSON.stringify({ error: String(err?.message || err) }), {
      status: 502,
      headers: { "Content-Type": "application/json" },
    });
  }
}
