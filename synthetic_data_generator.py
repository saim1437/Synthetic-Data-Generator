""" Building a Synthetic Data Generator using Hugging face transformers """

# Run every time the kernel resets
#!pip install -q --upgrade bitsandbytes accelerate transformers==4.57.6 gradio huggingface_hub

import json
import re
import pandas as pd
import gradio as gr
from openai import OpenAI
import threading
import torch
from google.colab import userdata
from huggingface_hub import login
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer,
    BitsAndBytesConfig,
)

hf_token = userdata.get('HF_TOKEN')
login(token=hf_token)

Model = "meta-llama/Llama-3.2-3B-Instruct"

# Quantization config
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
    )

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(Model)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    Model,
    trust_remote_code=True,
    quantization_config=quant_config,
    device_map="auto",
    )

memory = model.get_memory_footprint()
print(f"Memory footprint: {memory} bytes")

# Build the prompt we send to the model
def build_messages(description, columns, num_rows):
    system_message = (
        "You produce synthetic tabular datasets. Reply with ONLY a valid "
        "JSON array of objects - no markdown, no explanation."
    )
    user_prompt = f"""Dataset description: {description}
Columns: {columns}

Generate exactly {num_rows} rows of realistic, varied synthetic data
matching those columns. Return ONLY a JSON array of objects.
"""
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt},
    ]

# Cleaning model's raw text
def extract_json(text):
  text = text.strip()
  text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
  match = re.search(r"\[.*\]", text, re.DOTALL)
  return match.group(0) if match else text

def generate_stream(message, max_new_tokens = 1500):
  input_ids = tokenizer.apply_chat_template(
        message, return_tensors="pt", add_generation_prompt=True
    ).to("cuda")
  attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="cuda")
  streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
  # generation runs in a background thread so we can read the streamer
  # at the same time, instead of waiting for it to finish
  thread = threading.Thread(
     target=model.generate,
     kwargs=dict(
          input_ids=input_ids,
          attention_mask=attention_mask,
          max_new_tokens=max_new_tokens,
          streamer=streamer,
        ),
  )
  thread.start()

  partial_text = ""
  for new_text in streamer:
    partial_text += new_text
    yield partial_text

# The function Gradio calls when you click "Generate"
def generate_synthetic_data(description, columns, num_rows):
    messages = build_messages(description, columns, int(num_rows))
    final_text = ""

    for partial_text in generate_stream(messages):
        final_text = partial_text
        yield partial_text, None, None

    try:
        data = json.loads(extract_json(final_text))
        df = pd.DataFrame(data)
        csv_path = "synthetic_dataset.csv"
        df.to_csv(csv_path, index=False)
        yield final_text, df, csv_path
    except json.JSONDecodeError:
        yield final_text + "\n\n[Could not parse valid JSON - try again]", None, None

# Building the Gradio
with gr.Blocks(title="Synthetic Data Generator") as demo:
    gr.Markdown("## Synthetic Data Generator")
    gr.Markdown(f"Powered by `{Model}` (4-bit quantized) running on this Colab GPU.")

    description = gr.Textbox(
       label="Dataset description",
        placeholder="e.g. E-commerce customer orders for a shoe store",
        lines=2,
    )
    columns = gr.Textbox(
        label="Columns (comma-separated)",
        placeholder="order_id, customer_name, product, price, order_date",
    )
    num_rows = gr.Slider(5, 50, value=15, step=5, label="Number of rows")
    generate_btn = gr.Button("Generate Dataset", variant="primary")
    raw_output = gr.Textbox(label="Model output (streaming)", lines=8)
    output_table = gr.Dataframe(label="Parsed preview")
    download_file = gr.File(label="Download CSV")

    generate_btn.click(
        fn=generate_synthetic_data,
        inputs=[description, columns, num_rows],
        outputs=[raw_output, output_table, download_file],
    )

demo.launch(debug=True, share = True)