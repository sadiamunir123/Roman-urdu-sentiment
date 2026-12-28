---
language:
- ur
pipeline_tag: text-classification
base_model: distilbert/distilbert-base-multilingual-cased
datasets:
- Inferencelab/RomanUrdu-NLP-Sentiment-Corpus
metrics:
- f1
tags:
- text-classification
- sentiment-analysis
- roman-urdu
# license: copy the license shown on the base model's page (and check the dataset's), then uncomment this line
---

# Roman Urdu Sentiment (learning project)

A fine-tuned transformer that classifies Roman Urdu messages (Urdu written in English letters) as **negative, neutral or positive**.

## Model details
- **Base model:** distilbert/distilbert-base-multilingual-cased. Check the base model's page for its license.
- **Fine-tuning:** 1 epoch, learning rate 2e-5, maximum length 48, class-weighted cross-entropy loss, best epoch chosen on a validation set. Trained on a CPU.
- **Training data:** the public dataset `Inferencelab/RomanUrdu-NLP-Sentiment-Corpus` (Apache-2.0 according to its dataset card), after my own cleaning: removal of empty texts, rows with phone numbers or e-mail addresses, duplicate texts and texts with conflicting labels. Then a stratified 70/15/15 split. **This is a preliminary CPU run trained on only 3,000 messages.**

## Results (1,000-message test subset)
| model | macro-F1 | 95% bootstrap interval |
|---|---|---|
| This model | 0.575 | 0.543 to 0.608 |
| Best baseline (TF-IDF characters + Logistic Regression) | 0.665 | 0.634 to 0.690 |

These numbers describe performance **on this dataset only**.

## Intended use
Educational demo and a starting point for experiments with Roman Urdu text.

## Limitations and risks
- The training labels are partly model-assisted and contain noise. Label errors have not been counted systematically.
- It is weaker than the TF-IDF baseline, unstable across spellings, weak on the positive class and tends to read political messages as negative.
- The data comes from social media and contains slang, political content and abusive language. The model may reflect biases in this data, including topic shortcuts (for example, reacting to political names instead of sentiment).
- Not suitable for content moderation or for decisions about people.

## Labels
`negative`, `neutral`, `positive` (stored in the model config, so the pipeline returns these names).

## How to use
Replace `your-username/roman-urdu-sentiment` with the real repo id. Use the same maximum length (48) as in training for the best match with my results.
```python
from transformers import pipeline
clf = pipeline("text-classification", model="your-username/roman-urdu-sentiment", top_k=None,
               truncation=True, max_length=48)
print(clf("yeh film bohat zabardast thi"))
```

## Demo
[Link to the Streamlit app, after deployment]
