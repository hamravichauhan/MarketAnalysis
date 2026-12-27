"""
One-command deployer for BOTH private Hugging Face Gradio Spaces:
  - singhkingop/causal-lab-collector (Space 1: FinBERT + GLiNER + Multilingual Embeddings)
  - singhkingop/causal-lab-analyst   (Space 2: ZeroGPU A10G Number-Locked Qwen + Full UI)

Strictly ignores `data/*.db`, `.venv/`, `.env`, `dist/`, and caches — zero secret or DB leaks!
Uses your logged-in `hf auth login` token OR `HF_TOKEN` env var (never hardcoded).
"""

import argparse
import os
import shutil
import tempfile

from huggingface_hub import HfApi  # type: ignore[import-not-found]

ROOT = os.path.dirname(os.path.abspath(__file__))

IGNORE_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", "dist", "data", "cache", "tmp"}
IGNORE_EXTS = {".pyc", ".pyo", ".db", ".db-wal", ".db-shm", ".db-journal", ".log"}
IGNORE_FILES = {".env", ".DS_Store"}

EXTRA_REQS = {
    "collector": [
        "transformers>=4.46.0",
        "sentence-transformers>=3.0.0",
        "gliner>=0.2.10",
        "accelerate>=0.34.0",
    ],
    "analyst": [
        "transformers>=4.46.0",
        "sentence-transformers>=3.0.0",
        "accelerate>=0.34.0",
        "sentencepiece>=0.2.0",
    ],
}


def _copy_clean_app(dest_dir: str, readme_src: str, role: str, include_models: bool = True) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    for cur_root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        rel_root = os.path.relpath(cur_root, ROOT)
        target_root = dest_dir if rel_root == "." else os.path.join(dest_dir, rel_root)
        os.makedirs(target_root, exist_ok=True)
        for fn in files:
            if fn in IGNORE_FILES:
                continue
            if any(fn.endswith(ext) for ext in IGNORE_EXTS):
                continue
            src = os.path.join(cur_root, fn)
            dst = os.path.join(target_root, fn)
            shutil.copy2(src, dst)
    shutil.copy2(readme_src, os.path.join(dest_dir, "README.md"))

    if include_models and role in EXTRA_REQS:
        req_path = os.path.join(dest_dir, "requirements.txt")
        with open(req_path, "r", encoding="utf-8") as rf:
            base_reqs = rf.read().rstrip()
        extra_block = "\n".join(EXTRA_REQS[role])
        with open(req_path, "w", encoding="utf-8") as wf:
            wf.write(f"{base_reqs}\n\n# Space-specific open-weight local models ({role})\n{extra_block}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Causal Lab to HF Gradio Spaces")
    parser.add_argument("--collector", default="singhkingop/causal-lab-collector")
    parser.add_argument("--analyst", default="singhkingop/causal-lab-analyst")
    parser.add_argument("--only", choices=("both", "collector", "analyst"), default="both")
    parser.add_argument("--enable-models", action="store_true", help="Flip CAUSAL_LOCAL_MODELS_ENABLED=true on Spaces")
    args = parser.parse_args()

    token = (os.getenv("HF_TOKEN") or "").strip() or None
    api = HfApi(token=token)
    me = api.whoami()
    print(f"Authenticated as: {me.get('name')}")

    targets = []
    if args.only in ("both", "collector"):
        targets.append((args.collector, os.path.join(ROOT, "deploy/space1_gradio_README.md"), "collector"))
    if args.only in ("both", "analyst"):
        targets.append((args.analyst, os.path.join(ROOT, "deploy/space2_gradio_README.md"), "analyst"))

    for repo_id, readme_path, role in targets:
        if args.enable_models:
            try:
                api.add_space_secret(repo_id=repo_id, key="CAUSAL_LOCAL_MODELS_ENABLED", value="true")
                api.add_space_secret(repo_id=repo_id, key="CAUSAL_SPACE_ROLE", value=role)
                print(f"Set CAUSAL_LOCAL_MODELS_ENABLED=true & CAUSAL_SPACE_ROLE={role} on {repo_id}")
            except Exception as exc:
                print(f"Warning updating secret on {repo_id}: {exc}")

        with tempfile.TemporaryDirectory() as tmpdir:
            _copy_clean_app(tmpdir, readme_path, role=role, include_models=True)
            print(f"Uploading clean app + open-weight model deps ({role}) -> {repo_id} ...")
            api.upload_folder(
                folder_path=tmpdir,
                repo_id=repo_id,
                repo_type="space",
                commit_message=f"Deploy Causal Lab ({role}) with open-weight models + ZeroGPU slots",
                delete_patterns="*",
            )
            print(f"DONE: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
