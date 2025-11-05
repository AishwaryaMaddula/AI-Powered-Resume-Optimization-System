#  Resume Optimization with NLP & Deep Learning

This project is a complete resume enhancement toolkit using Machine Learning, BERT, DeepSeek, and Streamlit. It predicts resume categories, detects skill gaps based on job descriptions, rewrites resumes using LLMs
---
## Dataset sources:

- Resume Dataset1: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset 
- Resume Dataset2: https://www.kaggle.com/datasets/jithinjagadeesh/resume-dataset 
- Resume Dataset3: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset 
- Resume Dataset4: https://www.kaggle.com/datasets/wahib04/multilabel-resume-dataset 
---

## Folder Structure

```
Code/
├── backend/
│   ├── DatasetCleaning.py              # Downloads & merges resume datasets from Google Drive
│   ├── ContentExtractionAndCleaning.py # Extracts text from PDF resumes
│   ├── CategoryPredictionClassicalModel.py  # TF-IDF + RandomForest training
│   ├── CategoryPredictionBertModel.py       # Fine-tunes BERT model
│   ├── ResumeOptimiser.py              # JD matching + skill gap detection (spaCy + DeepSeek)
│   ├── ResumeRewriterDeepSeek.py       # AI-powered resume rewriting using DeepSeek API
│   ├── models.py                       # Loads models from Google Drive using gdown
│   └── Evaluation.py                   # Visual comparision of models
│
├── streamlit-app/
│   ├── Home.py                         # Streamlit home interface
│   └── pages/
│       ├── 1_Analyse_Resume.py         # Resume upload + job match + skill gap
│       └── 2_Rewrite_Resume.py         # DeepSeek-based rewriting + PDF export
│
├── requirements.txt                    # All dependencies
└── .env                                # Srore OpenRouter API key (haven't uploaded on github but for reference)
```

---

## Run Order & Script Descriptions

### Dataset Preparation
- **`DatasetCleaning.py`**  
  Downloads and merges multiple resume datasets from Google Drive into a unified cleaned CSV.

- **`ContentExtractionAndCleaning.py`**  
  Handles PDF resume parsing and light text cleaning.

### Modeling
- **`CategoryPredictionClassicalModel.py`**  
  Trains a classical model (TF-IDF + Random Forest) on cleaned resumes.

- **`CategoryPredictionBertModel.py`**  
  Fine-tunes `bert-base-uncased` for multi-class job category prediction.

- **`models.py`**  
  Loads trained models and encoders are saved on Google Drive. so those are downloaded here from Google Drive using `gdown`.

### Resume Analysis & Optimization

- **`ResumeOptimiser.py`**  
  Matches resume with job description using sentence similarity and detects missing skills via:
  - `spaCy` Matcher
  - `DeepSeek` API

- **`ResumeRewriterDeepSeek.py`**  
  Rewrites resumes using DeepSeek’s LLM for better Job Description alignment.

### Interactive Web App (Streamlit)

- **`Home.py`**  
  Launches Streamlit landing page and navigation

- **`1_Analyse_Resume.py`**  
  Upload resume → paste JD → predict category → match score → skill gap detection (spaCy or DeepSeek)

- **`2_Rewrite_Resume.py`**  
  Rewrites resume using DeepSeek API and allows downloading in `.txt` or `.pdf`

## Environment Variables

Create a `.env` file and add your OpenRouter API key:
```
OPENROUTER_API_KEY= key_value_here
```

## 🚀 How to Run the Project

Run following commands from project root directory:

1. **Install dependencies** : 
   ```
   pip install -r Code/requirements.txt
   ```

2. **Launch the Streamlit App**  
   ```
   streamlit run Code/streamlit-app/Home.py
   ```
   
3. Enter pdf format resume and job description text in description box and click ok to check results of analysis

NOTE: Few files will be seen downloading while streamlit app is running, codes are written to clear them immediately once session is closed.
---
