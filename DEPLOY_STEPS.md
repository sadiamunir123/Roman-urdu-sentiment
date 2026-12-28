# Deploy steps (GitHub + Streamlit Community Cloud)

Two options. **Option A is the simple one and needs no Hugging Face account.**

| | Option A: classical model | Option B: transformer |
|---|---|---|
| Model | TF-IDF words + characters + Logistic Regression | fine-tuned DistilBERT / XLM-R |
| Where the model file lives | in the GitHub repo (`models/`, a few MB) | on the Hugging Face Hub (public repos are free) |
| `requirements.txt` | light (no PyTorch) | `requirements-transformer.txt` renamed |
| Secret needed | none | `MODEL_ID` |
| Memory on Streamlit Cloud | tiny | can be a problem for big models |

Accounts needed (all free): GitHub, and Streamlit Community Cloud (sign in there with GitHub).

---

## Option A: classical model, no Hugging Face

### A1. Train and save the model (on your computer)
1. Put `capstone_splits.csv` (from the Day 10 notebook) in the project folder, next to `train_baseline.py`.
2. `pip install -r requirements.txt` (if you get an error about `streamlit`, install it with `pip install streamlit`)
3. `python train_baseline.py`
   - It prints the **validation** scores (they should be close to the 0.758 macro-F1 of Day 10).
   - It saves `models/tfidf_word_char_lr.joblib` and `models/model_info.json` and prints the file size.
   - At the end it prints a line like `scikit-learn==1.x.y`. **Put that line into `requirements.txt`** (replace the plain `scikit-learn` line). The version must match, otherwise the saved model may not load online.
4. When you are completely done with the experiments, run it **once** with the test split: `python train_baseline.py --test`. It prints the final test macro-F1 with a 95% interval. Copy this into `README.md` (the `[fill in]` cell). Do not change the model after that.

### A2. Test the app on your computer
```
streamlit run streamlit_app.py
```
Try the example buttons and 3 messages of your own. The yellow/blue box at the top tells you which model is loaded ("classical").

### A3. Push to GitHub
1. On github.com click New repository. Name: `roman-urdu-sentiment`. Public. **Do not** add a README or .gitignore there.
2. In PowerShell, inside the project folder:
   ```
   git init
   git add .
   git status
   ```
   Read the `git status` list. It must show `models/tfidf_word_char_lr.joblib` and `models/model_info.json`. It must **not** show `capstone_splits.csv`, any `.zip`, or `secrets.toml`.
   ```
   git commit -m "Roman Urdu sentiment: baselines, transformer and Streamlit demo"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/roman-urdu-sentiment.git
   git push -u origin main
   ```
3. Possible problems:
   - `git` is not recognized: install Git for Windows, then open a new terminal.
   - "Please tell me who you are": run `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`, then commit again.
   - Login window or password prompt: sign in through the browser window that opens. GitHub does not accept your account password in the terminal; if you are asked for a password, use a personal access token.
   - Push rejected because a file is larger than 100 MB: a big file was added by mistake. Run `git rm -r --cached <that file or folder>` and commit again.

### A4. Deploy on Streamlit Community Cloud
1. Go to share.streamlit.io and sign in with GitHub.
2. Create app, deploy from GitHub. Repository `roman-urdu-sentiment`, branch `main`, main file path `streamlit_app.py`.
3. Open **Advanced settings** and choose the same Python version as on your computer (3.12). No secrets are needed for Option A.
4. Deploy. The first build takes a few minutes. If it fails, open the logs (Manage app).
5. Test the public link with the example messages. Copy the link into the `README.md` (Demo section).

---

## Option B: transformer (needs the Hugging Face Hub)
Hosting a **public** model repo on the Hub is free. You only need a free account.
1. huggingface.co > Settings > Access Tokens > create a token with **write** access.
2. Unzip the model into a folder called `roman_urdu_best_model` next to `publish_model.py`. In PowerShell:
   ```
   $env:HF_TOKEN = "hf_xxx"
   python publish_model.py your-username/roman-urdu-sentiment --public
   ```
   (The token lives only in this terminal window. Never put it in a file.)
3. Fill in `MODEL_CARD.md` before uploading (it becomes the model page).
4. Replace `requirements.txt` by the transformer version: `Copy-Item requirements-transformer.txt requirements.txt -Force`.
5. Push to GitHub as in A3 (the model itself is not pushed).
6. On Streamlit Community Cloud, in Advanced settings > Secrets paste:
   ```
   MODEL_ID = "your-username/roman-urdu-sentiment"
   ```
   If `MODEL_ID` is set, the app uses the transformer; if not, it uses the classical model.
7. Update the constants at the top of `streamlit_app.py` (`TRANSFORMER_*`) with your numbers.

---

## Update later
- **Change the code:** edit, then `git add .`, `git commit -m "message"`, `git push`. The app updates by itself.
- **Change the model:** retrain (`python train_baseline.py`), commit the new `models/` files and push; or for the transformer, upload to the Hub again. Then in the app choose Manage app > Reboot, because the app keeps the old model in memory until it restarts.

## Troubleshooting
| What I see | What to check |
|---|---|
| "The model could not be loaded ... No such file ... tfidf_word_char_lr.joblib" | `models/` was not pushed to GitHub (check `git status`, and that `.gitignore` does not exclude it). |
| Warning "The model was saved with scikit-learn X, but this app runs Y" | Put `scikit-learn==X` into `requirements.txt`, push, reboot the app. |
| Build fails while installing packages | Read the log. Check the Python version and the `requirements.txt` lines. |
| "Oh no" page or "over its resource limits" | Only possible with big models (Option B). Use a smaller model, or deploy the same app on Hugging Face Spaces. |
| First visit is very slow | The app was asleep. Wait; then it is fast. |
| Everything works locally but not online | A package is missing from `requirements.txt`, or a file or secret is missing. |
