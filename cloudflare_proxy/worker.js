/**
 * Causal Lab — $0/month Cloudflare Worker Public Edge Proxy & Keep-Alive Relay
 *
 * Serves your private Hugging Face Space (`singhkingop/causal-lab-analyst`) on a fast,
 * shareable `https://causal-lab.<your-subdomain>.workers.dev` URL while keeping both
 * HF Spaces and HF Datasets strictly PRIVATE.
 *
 * Required Cloudflare Secret (store a READ-ONLY token from singhkingop):
 *   npx wrangler secret put HF_TOKEN
 *
 * Safety & Security:
 *   - Read-only public surface: allows GET/HEAD only (blocks POST/PUT/DELETE mutations).
 *   - Blocks private internal routes (`/_internal/*`, `/api/v1/vault/*`, `/_gradio*`).
 *   - Never leaks HF_TOKEN or upstream Authorization headers to browsers.
 *   - Caches static assets at Cloudflare's edge (24h) and keeps both Spaces awake (cron).
 */

const BLOCKED_PREFIXES = ["/_internal", "/api/v1/vault", "/gradio_api", "/queue", "/_gradio"];

function isBlockedPath(pathname) {
  return BLOCKED_PREFIXES.some((prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`));
}

function isStaticAsset(pathname) {
  return (
    pathname.startsWith("/static/") ||
    pathname === "/manifest.json" ||
    pathname === "/favicon.ico" ||
    pathname === "/robots.txt"
  );
}

export default {
  async fetch(request, env, ctx) {
    const reqUrl = new URL(request.url);
    const pathname = reqUrl.pathname;

    // Only allow safe read-only browsing on the shared public URL
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(JSON.stringify({ error: "Read-only public gateway" }), {
        status: 405,
        headers: { "content-type": "application/json", "allow": "GET, HEAD" },
      });
    }

    if (isBlockedPath(pathname)) {
      return new Response("Not Found", { status: 404 });
    }

    const upstreamBase = (env.ANALYST_SPACE_URL || "").replace(/\/$/, "");
    if (!upstreamBase) {
      return new Response(JSON.stringify({ error: "ANALYST_SPACE_URL not configured" }), {
        status: 500,
        headers: { "content-type": "application/json" },
      });
    }

    // Edge cache check for static assets and public GET pages
    const cache = caches.default;
    const isStatic = isStaticAsset(pathname);
    const cacheKey = new Request(reqUrl.toString(), { method: "GET" });
    if (request.method === "GET" && isStatic) {
      const cached = await cache.match(cacheKey);
      if (cached) return cached;
    }

    const targetUrl = `${upstreamBase}${pathname}${reqUrl.search}`;
    const fwdHeaders = new Headers();
    const accept = request.headers.get("accept");
    const acceptLang = request.headers.get("accept-language");
    const secFetchSite = request.headers.get("sec-fetch-site");
    const browserReferer = request.headers.get("referer");
    if (accept) fwdHeaders.set("Accept", accept);
    if (acceptLang) fwdHeaders.set("Accept-Language", acceptLang);
    if (secFetchSite) fwdHeaders.set("Sec-Fetch-Site", secFetchSite);
    if (browserReferer && browserReferer.startsWith(reqUrl.origin)) {
      fwdHeaders.set("Referer", browserReferer.replace(reqUrl.origin, upstreamBase));
    }
    fwdHeaders.set("X-Forwarded-Host", reqUrl.host);
    fwdHeaders.set("X-Forwarded-Proto", "https");
    fwdHeaders.set("User-Agent", "CausalLab-CloudflareEdge/1.0");
    if (env.HF_TOKEN) {
      fwdHeaders.set("Authorization", `Bearer ${env.HF_TOKEN}`);
    }

    const startMs = Date.now();
    let upstreamResp;
    try {
      upstreamResp = await fetch(targetUrl, {
        method: request.method,
        headers: fwdHeaders,
        redirect: "manual",
      });
    } catch (err) {
      console.log(JSON.stringify({
        event: "upstream_error",
        path: pathname,
        error: String(err),
      }));
      return new Response("Causal Lab upstream is waking up — please retry in a few seconds.", {
        status: 502,
        headers: { "content-type": "text/plain; charset=utf-8" },
      });
    }

    const respHeaders = new Headers(upstreamResp.headers);
    // Rewrite any upstream absolute redirects back to this public Worker origin
    const loc = respHeaders.get("location");
    if (loc && loc.startsWith(upstreamBase)) {
      respHeaders.set("location", loc.replace(upstreamBase, reqUrl.origin));
    }
    respHeaders.delete("set-cookie");
    respHeaders.delete("www-authenticate");
    respHeaders.set("x-served-by", "causal-lab-edge");

    if (isStatic && upstreamResp.ok) {
      respHeaders.set("cache-control", "public, max-age=86400, s-maxage=86400");
    } else if (pathname.startsWith("/api/v1/") && upstreamResp.ok) {
      respHeaders.set("cache-control", "public, max-age=30, s-maxage=60");
    }

    const out = new Response(upstreamResp.body, {
      status: upstreamResp.status,
      headers: respHeaders,
    });

    if (request.method === "GET" && isStatic && upstreamResp.ok) {
      ctx.waitUntil(cache.put(cacheKey, out.clone()));
    }

    console.log(JSON.stringify({
      event: "edge_request",
      path: pathname,
      status: upstreamResp.status,
      ms: Date.now() - startMs,
    }));

    return out;
  },

  async scheduled(_event, env, ctx) {
    const targets = [env.COLLECTOR_SPACE_URL, env.ANALYST_SPACE_URL].filter(Boolean);
    const headers = {
      "User-Agent": "CausalLab-KeepAlive/1.0",
      "Accept-Language": "en-US,en;q=0.9",
    };
    if (env.HF_TOKEN) {
      headers["Authorization"] = `Bearer ${env.HF_TOKEN}`;
    }
    ctx.waitUntil(
      Promise.allSettled(
        targets.map(async (base) => {
          const url = `${base.replace(/\/$/, "")}/api/v1/health`;
          const resp = await fetch(url, { headers });
          console.log(JSON.stringify({ event: "keepalive_ping", url, status: resp.status }));
        })
      )
    );
  },
};
