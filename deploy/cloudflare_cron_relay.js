/**
 * Causal Lab — Optional $0/month Cloudflare Worker Keep-Alive & Health Relay
 * Bind a Cron Trigger in Cloudflare Dashboard (e.g. `*/30 * * * *`) with Secrets:
 *   SPACE1_URL = https://<your-space1>.hf.space
 *   SPACE2_URL = https://<your-space2>.hf.space
 *   HF_TOKEN   = hf_... (optional; required if your HF Spaces are set to Private)
 */
export default {
  async scheduled(_event, env, ctx) {
    const targets = [env.SPACE1_URL, env.SPACE2_URL].filter(Boolean);
    const headers = {
      "User-Agent": "CausalLab-CronRelay/1.0",
      "Accept-Language": "en-US,en;q=0.9",
    };
    if (env.HF_TOKEN) {
      headers["Authorization"] = `Bearer ${env.HF_TOKEN}`;
    }
    ctx.waitUntil(
      Promise.allSettled(
        targets.map((base) =>
          fetch(`${base.replace(/\/$/, "")}/api/v1/health`, { headers })
        )
      )
    );
  },

  async fetch(_request, env) {
    return new Response(
      JSON.stringify({
        service: "Causal Lab $0 Cron Relay",
        configured_spaces: [Boolean(env.SPACE1_URL), Boolean(env.SPACE2_URL)],
      }),
      { headers: { "content-type": "application/json" } }
    );
  },
};
