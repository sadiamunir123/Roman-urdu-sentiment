"""Upload the fine-tuned model folder to the Hugging Face Hub.

Usage (PowerShell on Windows):
    $env:HF_TOKEN = "hf_xxx"          # a token with WRITE access; paste it in the terminal only
    python publish_model.py your-username/roman-urdu-sentiment

Usage (Linux / macOS / Colab):
    export HF_TOKEN=hf_xxx
    python publish_model.py your-username/roman-urdu-sentiment

Add --public to create the repo as public right away. Without it the repo is PRIVATE; check it on the Hub and
switch it to public in the repo settings. The Streamlit app needs either a public repo or an HF_TOKEN secret.

The token is read from the environment. Never write it into a file and never commit it to GitHub.
"""
import os
import sys

from huggingface_hub import HfApi

FOLDER = "roman_urdu_best_model"      # the unzipped model folder from Day 11
MODEL_CARD = "MODEL_CARD.md"          # optional: uploaded as README.md of the model repo

args = [a for a in sys.argv[1:] if not a.startswith("--")]
make_public = "--public" in sys.argv
if len(args) != 1 or "/" not in args[0]:
    sys.exit("Usage: python publish_model.py your-username/repo-name [--public]")
repo_id = args[0]

token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("Set the HF_TOKEN environment variable first (a token with write access).")
if not os.path.isdir(FOLDER):
    sys.exit(f"Folder '{FOLDER}' not found. Unzip roman_urdu_best_model.zip into that folder first.")

api = HfApi(token=token)
api.create_repo(repo_id, repo_type="model", private=not make_public, exist_ok=True)
api.upload_folder(folder_path=FOLDER, repo_id=repo_id, repo_type="model")

if os.path.exists(MODEL_CARD):
    api.upload_file(path_or_fileobj=MODEL_CARD, path_in_repo="README.md",
                    repo_id=repo_id, repo_type="model")
    print("Model card uploaded.")
else:
    print(f"No {MODEL_CARD} found, so the repo has no model card yet.")

print(f"Done: https://huggingface.co/{repo_id} ({'public' if make_public else 'private'})")
