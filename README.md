# Synthetic Data Generator

Generates realistic synthetic tabular datasets from a user provided description and column names using the **Llama 3.2 3B Instruct** model. The generated data is displayed in a table and can be downloaded as a CSV file.

## How it works

1. **Llama 3.2 3B Instruct** generates synthetic tabular data based on the dataset description and column names.
2. The model returns the data in **JSON** format.
3. The JSON is converted into a **Pandas DataFrame** and saved as a CSV file.
4. A **Gradio** web interface allows users to generate, preview and download the dataset.

## Built with

- Python
- Google Colab (GPU runtime)
- Hugging Face Transformers
- Gradio
- Pandas
- PyTorch
- Hugging Face access token (HF_TOKEN in Colab secrets) required for the gated `meta-llama/Llama-3.2-3B-Instruct` model

## To run it

1. Add your Hugging Face token as a Colab secret named `HF_TOKEN`, and accept the license for `meta-llama/Llama-3.2-3B-Instruct` on Hugging Face.
2. Install the required Python packages:
   - bitsandbytes
   - accelerate
   - transformers
   - gradio
   - huggingface_hub
   - pandas
   - torch
3. Run the script or notebook on a GPU runtime.
4. Enter a dataset description, specify the column names, choose the number of rows, and click **Generate Dataset**.

**Output:** The generated dataset is streamed to the interface, displayed as a table and can be downloaded as a CSV file.
