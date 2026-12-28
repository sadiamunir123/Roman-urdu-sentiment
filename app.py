"""Roman Urdu sentiment demo (Gradio).

Run locally:
    python app.py

Where the model comes from (set the MODEL_ID environment variable):
    - a local folder, for example the unzipped "roman_urdu_multi_distilbert" from Day 11 (default), or
    - a Hugging Face Hub id such as "your-username/roman-urdu-sentiment" (used when the app is deployed).
"""
import os

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = os.environ.get("MODEL_ID", "roman_urdu_multi_distilbert")
MAX_LEN = int(os.environ.get("MAX_LEN", "64"))   # must be the same MAX_LEN that was used for training (Day 11)

# ---- edit these lines with my real numbers from Day 11 -------------------------------------------
TEST_MACRO_F1 = "[fill in]"
MODEL_NAME = "[fill in, e.g. XLM-RoBERTa base fine-tuned on Roman Urdu]"
# ---------------------------------------------------------------------------------------------------

EXAMPLES = [
    ["yeh film bohat zabardast thi"],
    ["bakwas service thi, paisay zaya"],
    ["kal meeting 5 baje hai"],
    ["khana theek tha, na acha na bura"],
    ["mujhe ye pasand nahi aaya"],
    ["boht zbrdst 😍"],
]

ABOUT = f"""
**Model:** {MODEL_NAME}  
**Held-out test macro-F1:** {TEST_MACRO_F1} (on one public dataset; see the README for uncertainty and details)

**Please keep in mind**
- The model was trained on a public social-media dataset whose labels are partly model-assisted and noisy, so it is wrong on a real share of messages, especially sarcasm, mixed opinions and the neutral class.
- It is a learning project and a demo. Do not use it to make decisions about people or for content moderation.
- Please do not type personal information (phone numbers, e-mail addresses, names).
"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()
id2label = {int(k): v for k, v in model.config.id2label.items()}


def predict(text):
    """Return {class name: probability} for one message."""
    text = (text or "").strip()
    if not text:
        return {}
    enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        probs = model(**enc).logits.softmax(-1)[0].tolist()
    return {id2label[i].capitalize(): float(p) for i, p in enumerate(probs)}


with gr.Blocks(title="Roman Urdu Sentiment") as demo:
    gr.Markdown("# Roman Urdu Sentiment Analysis\n"
                "Type a message in Roman Urdu (Urdu written in English letters) and see the predicted sentiment.")
    box = gr.Textbox(label="Message", lines=3, placeholder="for example: yeh film bohat zabardast thi")
    button = gr.Button("Analyze")
    result = gr.Label(num_top_classes=3, label="Predicted sentiment")
    gr.Examples(examples=EXAMPLES, inputs=box)
    button.click(predict, inputs=box, outputs=result)
    box.submit(predict, inputs=box, outputs=result)
    gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()


