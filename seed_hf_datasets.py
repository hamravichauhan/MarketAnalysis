"""
One-command seeder to upload your local verified `data/causal_lab.db` + `data/proof_ledger/`
to your PRIVATE Hugging Face datasets (`singhkingop/causal-lab-vault` & `causal-lab-scorecard`).

Uses your logged-in `hf auth login` token OR `HF_TOKEN` env var — NEVER hardcodes any token.
Strictly refuses to upload if either target dataset is not private or if integrity_check fails.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from huggingface_hub import HfApi, get_token  # type: ignore[import-not-found]

import config as _cfg
from hf_sync import backup_to_hf_dataset, verify_sqlite_integrity


def main() -> None:
    if _cfg.is_testing_mode():
        raise SystemExit("Refusing to seed HF Datasets while TESTING=1.")

    vault_repo = os.getenv("CAUSAL_HF_VAULT_REPO", "singhkingop/causal-lab-vault").strip()
    score_repo = os.getenv("CAUSAL_HF_SCORECARD_REPO", "singhkingop/causal-lab-scorecard").strip()
    token = (os.getenv("HF_TOKEN") or get_token() or "").strip()
    if not token:
        raise SystemExit("No HF token found. Run `hf auth login` first.")
    os.environ["HF_TOKEN"] = token

    db_path = _cfg.get_db_path()
    if not verify_sqlite_integrity(db_path):
        raise SystemExit(f"DB integrity check failed on {db_path}")

    api = HfApi(token=token)
    me = api.whoami()
    print(f"Authenticated as: {me.get('name')}")

    # Strict privacy check on both target datasets before uploading a single byte
    for rid in (vault_repo, score_repo):
        info = api.repo_info(repo_id=rid, repo_type="dataset")
        if not info.private:
            raise SystemExit(f"REFUSED: Dataset {rid} is PUBLIC! Switch it to Private first.")
        print(f"Confirmed PRIVATE dataset: {rid}")

    os.environ["CAUSAL_HF_VAULT_REPO"] = vault_repo
    os.environ["CAUSAL_HF_SCORECARD_REPO"] = score_repo

    res_vault = backup_to_hf_dataset(role="collector")
    print("Vault backup:", json.dumps(res_vault, indent=2))

    res_score = backup_to_hf_dataset(role="analyst")
    print("Scorecard backup:", json.dumps(res_score, indent=2))


if __name__ == "__main__":
    main()
