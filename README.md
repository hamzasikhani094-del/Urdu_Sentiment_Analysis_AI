Markdown
# UrduSense AI
### Intelligent Urdu Sentiment Analysis System

**Student Name:** Muhammad Hamza Shahid  
**Registration Number:** 2024-UAM-4637  
**University:** MNS University of Agriculture, Multan  

---

## Project Introduction
**UrduSense AI** ek Machine Learning aur NLP based web application hai jo Urdu jumlon (sentences) ke jazbat (**Positive**, **Negative**, ya **Neutral**) ko analyze karta hai aur har class ka **confidence score** dikhata hai.

## Features
- Urdu text input support
- Instant Sentiment Prediction (Positive / Negative / Neutral)
- Har sentiment ka Confidence Score (Probability)
- Local machine par run hota hai (Google Colab ki zaroorat nahi)
- Clean aur easy-to-use Gradio web interface

## Libraries Used
- **Python**
- **Pandas** (Dataset handling ke liye)
- **Scikit-learn** (TF-IDF Vectorizer aur Logistic Regression model ke liye)
- **Joblib** (Trained model ko save aur load karne ke liye)
- **Gradio** (Web interface banane ke liye)

## Installation Instructions
1. VS Code mein project folder open karein aur Terminal kholein.
2. Required libraries install karne ke liye ye command chalayein:
   ```bash
   pip install -r requirements.txt
How to Run the Project
Model ko train aur save karne ke liye:

Bash
python model.py
Web interface run karne ke liye:

Bash
python app.py
Terminal mein diye gaye local link (http://127.0.0.1:7860) par Ctrl + Click karein.
