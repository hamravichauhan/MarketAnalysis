# Dual 16 GB Free Hugging Face Spaces Deployment Guide (`$0/month`, Zero External LLM APIs)

Causal Lab runs identically either **locally on Mac (`standalone`)** OR split across **two free 16 GB RAM Hugging Face CPU Spaces** backed by **private HF Dataset snapshots** (`private=True`).

---

## Architecture & 16 GB RAM Safety Budgets

| Space | Role Env | Target Peak RAM | OOM Margin | Primary Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **Space 1: Collector & Vault API** | `CAUSAL_SPACE_ROLE=collector` | `~11.0–12.2 GB` | `~3.8 GB` | 15-sector Harvester (Meridian + ExtrovertNerd + 48 RSS + 7 Tier C wires), 5Y Macro & 78-Co OHLCV, SEC EDGAR / NSE / TWSE deep filings, optional local CPU `BGE-M3` + `FinBERT` + `GLiNER` + background `Qwen3-4B`/`Qwen2.5-7B` GGUF behind Number Lock, `/api/v1/vault/*`, and private HF Dataset sync. |
| **Space 2: Deep Causal & Trust Lab** | `CAUSAL_SPACE_ROLE=analyst` | `~11.2 GB` | `~4.8 GB` | Pulls clean Vault from Space 1 / private HF Dataset, keeps 5-year Historical Analog index hot in RAM, runs nightly batch `Qwen3-8B` Q4 GGUF (load → run → `gc.collect()` unload), runs EOD Backtracking, Source Trust Governance, Immutable `T=0` Paper Scorecard, and serves the full Editorial UI (`/briefing`, `/`, `/dossiers`, `/scorecard`, `/lab`, `/sources`, `/filings`, `/macro`, `/companies`). |

---

## Step-by-Step `$0/month` Setup

### 1. Create Two Private HF Datasets (Zero Public Exposure)
Create two **private** Hugging Face Dataset repos:
- `<your-hf-user>/causal-lab-vault` (Space 1 clean vault snapshots)
- `<your-hf-user>/causal-lab-scorecard` (Space 2 immutable `T=0` Scorecard + Trust Governance snapshots)

### 2. Deploy Space 1 (`collector`)
1. Create a **Docker** HF Space (CPU Basic — 2 vCPU / 16 GB RAM, `$0/mo`, set **Private**).
2. Copy `deploy/space1_collector/Dockerfile` to the Space root `Dockerfile`.
3. Add Space Secrets:
   - `HF_TOKEN` (Write token for your private datasets)
   - `CAUSAL_HF_VAULT_REPO=<your-hf-user>/causal-lab-vault`
   - `CAUSAL_SPACE_ROLE=collector`
   - `CAUSAL_LOCAL_MODELS_ENABLED=false` (flip to `true` after uncommenting `requirements-nlp.txt` in Dockerfile)

### 3. Deploy Space 2 (`analyst`)
1. Create a second **Docker** HF Space (CPU Basic — 2 vCPU / 16 GB RAM, `$0/mo`, set **Private**).
2. Copy `deploy/space2_analyst/Dockerfile` to the Space root `Dockerfile`.
3. Add Space Secrets:
   - `HF_TOKEN`
   - `CAUSAL_HF_VAULT_REPO=<your-hf-user>/causal-lab-vault`
   - `CAUSAL_HF_SCORECARD_REPO=<your-hf-user>/causal-lab-scorecard`
   - `SPACE1_VAULT_URL=https://<your-space1>.hf.space`
   - `CAUSAL_SPACE_ROLE=analyst`
   - Optional quiet morning brief push: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`

### 4. Enable `$0` Automated Daily Runs & Keep-Alive
- **GitHub Actions:** `.github/workflows/causal_cron.yml` runs on weekdays pre-Asia/India open (`02:30 UTC`) and pre-US open (`13:30 UTC`), verifying `TESTING=1 pytest`, syncing private snapshots, and pinging both Spaces.
- **Optional Cloudflare Worker Relay:** Deploy `deploy/cloudflare_cron_relay.js` with a `*/30 * * * *` cron trigger for `$0` keep-alive.
