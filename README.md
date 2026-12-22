# Setup Instructions
1. Upload `sentiment_analysis.ipynb` and `Corona_NLP_train.csv` to Google Colab (GPU: T4).
2. Run all cells to train and save `saved_models/`.
3. Download `saved_models/` and place it next to `app.py` and `requirements.txt`.
4. Run:
   pip install -r requirements.txt
   streamlit run app.py
