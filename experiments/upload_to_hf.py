"""Upload OpenQuil paraphraser-v8 model weights and Docker Space backend to Hugging Face.

Uses your local Hugging Face CLI login (run `backend\\.venv\\Scripts\\hf.exe auth login`
or `huggingface-cli login` once in your terminal — never paste tokens into chat).

Usage:
  backend\\.venv\\Scripts\\python.exe experiments\\upload_to_hf.py \\
    --username YOUR_HF_USERNAME \\
    --cors-origin https://openquil.vercel.app
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload OpenQuil model & Space to Hugging Face.")
    parser.add_argument("--username", required=True, help="Your Hugging Face username.")
    parser.add_argument("--model-repo", default="openquil-paraphraser-v8")
    parser.add_argument("--space-repo", default="openquil-backend")
    parser.add_argument("--cors-origin", default="https://openquil.vercel.app")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    model_id = f"{args.username}/{args.model_repo}"
    space_id = f"{args.username}/{args.space_repo}"

    model_dir = REPO_ROOT / "models" / "paraphraser-v8"
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    print(f"1/2 Creating & uploading model repo: https://huggingface.co/{model_id}")
    api.create_repo(repo_id=model_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_id,
        repo_type="model",
        commit_message="Upload OpenQuil paraphraser-v8 weights (100% human datasets)",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "experiments" / "HF_MODEL_CARD_v8.md"),
        path_in_repo="README.md",
        repo_id=model_id,
        repo_type="model",
        commit_message="Add OpenQuil paraphraser-v8 model card",
    )

    print(f"2/2 Creating & uploading Docker Space: https://huggingface.co/spaces/{space_id}")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
        private=False,
    )
    backend_dir = REPO_ROOT / "backend"
    for filename in ("Dockerfile", "requirements-ml.txt", "main.py", "providers.py", "README.md"):
        api.upload_file(
            path_or_fileobj=str(backend_dir / filename),
            path_in_repo=filename,
            repo_id=space_id,
            repo_type="space",
            commit_message=f"Upload {filename} for OpenQuil backend Space",
        )

    api.add_space_variable(repo_id=space_id, key="HF_MODEL_REPO", value=model_id)
    api.add_space_variable(repo_id=space_id, key="REWRITE_ENGINE", value="t5")
    api.add_space_variable(repo_id=space_id, key="CORS_ORIGINS", value=args.cors_origin.rstrip("/"))

    space_url = f"https://{args.username}-{args.space_repo}.hf.space".lower()
    print("\n=== DONE! ===")
    print(f"Model: https://huggingface.co/{model_id}")
    print(f"Space: https://huggingface.co/spaces/{space_id}")
    print(f"\nFinal step in Vercel (openquil -> Settings -> Environment Variables):")
    print(f"  VITE_API_BASE_URL = {space_url}")
    print("Then click Redeploy in Vercel once!")


if __name__ == "__main__":
    main()
