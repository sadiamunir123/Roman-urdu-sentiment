# Roman Urdu Sentiment Analysis

Sentiment classification (negative / neutral / positive) for **Roman Urdu**, Urdu written in English letters, the way people chat. This is the capstone of a 12-day NLP learning roadmap: preprocessing, TF-IDF, word embeddings, transformers.


> **Preliminary results:** the transformer run below was a small CPU run (3,000 training messages, 1 epoch). It is not the final comparison.

## Demo
- **Live app (Streamlit):** [link, after deployment]
- **Model used in the demo:** a classical model, TF-IDF (words + characters) with Logistic Regression, trained on the full training split (28,000 messages). It is the best of the models I trained on the full training split (validation macro-F1 0.758, Day 10). It needs no GPU, no PyTorch and no Hugging Face account. The fine-tuned transformer can replace it later (see "Project status and next steps").
- **Run it yourself:** see "Run the demo" below.

## Why this project
Most NLP demos use English movie reviews. Roman Urdu is how many people actually write online, but it has no standard spelling (`acha`, `achaa`, `achcha`) and is mixed with English. I wanted to see how classical methods and transformers cope with it, and how far I can trust the data.

## Data
- **Source:** [`Inferencelab/RomanUrdu-NLP-Sentiment-Corpus`](https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus) (Apache-2.0 according to its dataset card). The data is **not** included in this repo; see "Reproduce".
- **Audit before training (Day 10):** of 134,053 raw rows, I removed 130 empty texts, 53 rows with phone numbers or e-mail addresses, 9,001 rows (3,830 distinct texts) whose duplicates had conflicting labels and 22,879 exact duplicates, leaving 101,990 unique texts. I then used a stratified sample of 40,000 rows (41% negative, 34% neutral, 25% positive).
- **Label quality:** the dataset card says the labels are LLM-assisted with human validation, and that part of the data was labelled by a trained model. Several confident model-vs-label disagreements look debatable; I have not yet counted label errors systematically.
- **Split:** one stratified 70/15/15 split (28,000 / 6,000 / 6,000 rows), made after cleaning and saved once. The CPU run used stratified subsets of it (3,000 / 1,000 / 1,000).

## Methods
1. **Baselines:** TF-IDF (words, characters) and averaged Word2Vec / FastText vectors trained on the training texts, each with Logistic Regression (class-weighted).
2. **Transformers:** fine-tuned with class-weighted loss; the best epoch and the final model are chosen on the validation set. **Run so far:** multilingual DistilBERT only (small CPU run). **Planned for a GPU run:** English-only DistilBERT and XLM-RoBERTa base.
3. **Metric:** macro-F1 (three classes, unequal sizes), plus accuracy and per-class F1. Uncertainty is shown with bootstrap intervals.

## Results
Baselines on the **validation** set (6,000 messages, Logistic Regression):

| features | macro-F1 | accuracy |
|---|---|---|
| TF-IDF words + characters | 0.758 | 0.762 |
| TF-IDF characters (2-5 grams) | 0.750 | 0.754 |
| TF-IDF words (1-2 grams) | 0.733 | 0.738 |
| Average FastText | 0.657 | 0.663 |
| Average Word2Vec | 0.652 | 0.656 |
| Average English GloVe (control) | 0.557 | 0.561 |
| Dummy (most frequent) | 0.194 | 0.412 |

**Model used in the demo (trained on the full training split, 28,000 messages):**

| model | validation macro-F1 | test macro-F1 (95% interval) |
|---|---|---|
| TF-IDF words + characters + Logistic Regression | 0.758 | [fill in: run `python train_baseline.py --test` once] |

The tables above and below are separate experiments: the first uses the full training set (28,000 messages) and the validation set. The table below comes from the small CPU run (3,000 training messages) and the test subset, so **the two tables are not comparable with each other**.

### Small CPU run, test subset (1,000 messages)
Trained on 3,000 messages; transformer: 1 epoch, maximum length 48.

| model | macro-F1 | 95% interval | accuracy |
|---|---|---|---|
| TF-IDF characters (best baseline) | 0.665 | 0.634 to 0.690 | 0.672 |
| TF-IDF words | 0.654 | 0.622 to 0.680 | 0.657 |
| Average FastText | 0.585 | 0.555 to 0.615 | 0.590 |
| Multilingual DistilBERT | 0.575 | 0.543 to 0.608 | 0.582 |
| Average Word2Vec | 0.567 | 0.535 to 0.595 | 0.572 |
| Dummy (most frequent) | 0.195 | 0.184 to 0.205 | 0.412 |

English-only DistilBERT and XLM-RoBERTa were not run.

**What I can say:** in this small setup, multilingual DistilBERT was worse than TF-IDF characters by 0.090 macro-F1 (paired bootstrap interval -0.125 to -0.057).

**What I cannot say:** that transformers are worse than classical methods on Roman Urdu. The model had one epoch on 3,000 messages. The numbers also depend on this dataset and its noisy labels.

## Error analysis
Multilingual DistilBERT:
- The largest test confusion is true negative predicted as neutral (126 of 412). Positive is the weakest class (F1 0.525).
- On validation, accuracy was 0.54 to 0.58 for messages up to 16 words and 0.67 for longer ones. It was 0.37 on messages with emojis (only 49 examples).
- **Topic shortcut:** on 127 validation messages with a political word, 83% were truly negative but 94% were predicted negative. Accuracy was 0.83 with such words and 0.54 without.
- **Spelling variants are not stable:** `yeh film bohat acha thi` was predicted positive, but `ye film boht achi thi` neutral. Three of four "bakwas film" variants were neutral and one was positive.

## Limitations and responsible use
- Noisy and partly model-assisted labels; scores are optimistic or pessimistic in ways I cannot fully measure.
- Social-media text with slang, political content and abusive language; the model may have learned topic shortcuts and biases.
- One dataset, one time period, no human re-annotation by me beyond small spot checks.
- Educational demo. **Not** for content moderation or decisions about people.
- Personal data: rows with phone numbers or e-mail addresses were removed before training, and I do not publish the data or the test predictions.

## Reproduce
1. `pip install -r requirements.txt`
2. Run the notebooks in order: `day10_capstone_data_baselines.ipynb` (audit, split, baselines), then `day11_capstone_transformers.ipynb` (fine-tuning and final evaluation; use a GPU, for example Google Colab). The dataset is downloaded automatically from the Hugging Face Hub.

Repo structure:
```
notebooks/                        day10 and day11 notebooks (earlier learning notebooks optional)
streamlit_app.py                  Streamlit demo (classical model, or a transformer if MODEL_ID is set)
train_baseline.py                 trains the classical model from capstone_splits.csv and saves it in models/
models/                           tfidf_word_char_lr.joblib and model_info.json (created by train_baseline.py)
requirements.txt                  light dependencies for the classical model (used by Streamlit Community Cloud)
requirements-transformer.txt      dependencies if the transformer is deployed instead
publish_model.py                  optional: upload the transformer to the Hugging Face Hub (token via environment variable)
MODEL_CARD.md                     optional: model card for the transformer on the Hub
.streamlit/config.toml            Streamlit settings
.streamlit/secrets.toml.example   template for the secrets (the real secrets.toml is never committed)
```

## Run the demo
1. `pip install -r requirements.txt`
2. Put `capstone_splits.csv` (from the Day 10 notebook) next to `train_baseline.py` and run `python train_baseline.py`. It trains the classical model on the train split, prints the validation scores and saves `models/tfidf_word_char_lr.joblib`.
3. `streamlit run streamlit_app.py`

## Deploy on Streamlit Community Cloud
**Option A (recommended, no Hugging Face account needed):** the classical model is small, so it is stored in the repo.
1. Run `python train_baseline.py --test` once, at the end, to get the final test score. Write it in this README. Put the printed `scikit-learn==...` line into `requirements.txt`.
2. Push the repo to GitHub, including the `models/` folder.
3. On [share.streamlit.io](https://share.streamlit.io): New app, choose the repo, branch `main` and main file `streamlit_app.py`. In Advanced settings choose the same Python version as locally (3.12).
4. Deploy, then test the app with the example messages.

**Option B (transformer):** the model is too big for GitHub, so it is loaded from the Hugging Face Hub (public repos are free). Publish it with `publish_model.py`, copy `requirements-transformer.txt` over `requirements.txt`, and set the secret `MODEL_ID = "your-username/roman-urdu-sentiment"`. Details: `DEPLOY_STEPS.md`.

Limits to know: Community Cloud apps have limited memory and go to sleep after a period without visitors, so the first visit after a pause is slow. The classical model is tiny; a larger transformer such as XLM-RoBERTa base may exceed the memory limit.

## Project status and next steps
1. Run `day11_capstone_transformers.ipynb` on a GPU (Google Colab) with all three models and the full split.
2. Copy the new numbers into this README, `MODEL_CARD.md` and the constants at the top of `streamlit_app.py`.
3. If the transformer clearly beats the classical model on the test set, switch the demo to it (Option B above); otherwise keep the classical model in the demo and report the transformer results in this README.
4. Count the label errors among the most confident model-vs-label disagreements, as planned in the notebook.

## License
Code: [choose a license, for example MIT, and add a `LICENSE` file; without one, nobody is allowed to reuse the code]. Dataset: Apache-2.0 according to its dataset card. Model weights: they are derived from the base model, so check its license first.

## Credits
- Dataset: Inferencelab/RomanUrdu-NLP-Sentiment-Corpus
- Base model: [distilbert-base-multilingual-cased](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)
- Libraries: Hugging Face Transformers, scikit-learn, gensim, Streamlit
