# Setup Instructions
1. Upload `sentiment_analysis.ipynb` and `Corona_NLP_train.csv` to Google Colab (GPU: T4).
2. Run all cells to train and save `saved_models/`.
3. Download `saved_models/` and place it next to `app.py` and `requirements.txt`.
4. Run:
   pip install -r requirements.txt
   streamlit run app.py
## Saved Models & Submission Bundle
Due to GitHub file size limits, the trained models and submission archive are attached to the release rather than committed directly to the repository:

- **Release:** [v1.0 Models & Bundle](https://github.com/RanaYasser-AI/NLP/releases)
- **Contents:** `rnn_model.keras`, `lstm_model.keras`, `keras_tokenizer.pkl`, `label_encoder.pkl`, `sequence_config.json`, and `NLP_Assignment_Submission.zip`

After downloading, extract the files into `saved_models/` next to `app.py` before running Streamlit.
