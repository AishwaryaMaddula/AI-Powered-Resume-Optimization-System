import streamlit as st
import tempfile
import os, sys, torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'backend')))

from models import classical_model, bert_model
from ContentExtractionAndCleaning import extract_pdf, cleantxt
from ResumeOptimiser import match_resume_job, find_missing_skills_spacy
from ResumeRewriterDeepSeek import find_missing_skills_deepseek

st.set_page_config(page_title="Analyse Resume", layout="centered")
st.title("Analyse Resume")

st.header(":blue[Upload your Resume and Paste your Job Description]", divider="blue")

st.subheader("Upload Resume")
uploaded_resume = st.file_uploader("", type=["pdf"])
if "resume_uploaded" not in st.session_state:
    st.session_state.resume_uploaded = False
if uploaded_resume and not st.session_state.resume_uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_resume.read())
        tmp_path = tmp.name
    resume_text = extract_pdf(tmp_path)
    resume_cleaned = cleantxt(resume_text)
    os.remove(tmp_path)
    st.session_state.resume_uploaded = True
    st.session_state.resume_text = resume_text
    st.session_state.resume_cleanedtext = resume_cleaned
    st.success("Resume uploaded and cleaned!")

st.subheader("Paste Job Description")
job_description_input = st.text_area("", height=100)

if st.button("OK"):
    job_cleaned = cleantxt(job_description_input)
    st.session_state.job_description_input = job_description_input
    st.session_state.job_cleanedtext = job_cleaned
    st.success("Job description processed.")

st.divider()
st.header(":green[Analysis Results]", divider="green")

st.subheader("Predicted Resume Categories(top 3)")
selected_model = st.radio("Select model for category prediction", ["Classical Model", "BERT Model"], index=0)

if st.session_state.get("resume_uploaded"):
    if selected_model == "Classical Model":
        model, vectorizer, label_encoder = classical_model()
        features = vectorizer.transform([st.session_state.resume_cleanedtext])
        pred = model.predict_proba(features)[0]
        top3_indices = pred.argsort()[::-1][:3]
        top3_labels = label_encoder.inverse_transform(top3_indices)
        top3_scores = pred[top3_indices]
    else:
        model, tokenizer, label_encoder = bert_model()
        tokens = tokenizer(st.session_state.resume_cleanedtext, return_tensors="pt", truncation=True, padding=True,max_length=512)
        with torch.no_grad():
            outputs = model(**tokens)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0].numpy()
        top3_indices = probs.argsort()[::-1][:3]
        top3_labels = label_encoder.inverse_transform(top3_indices)
        top3_scores = probs[top3_indices]

    for i in range(3):
        st.success(f"**{top3_labels[i]}** - Confidence: `{top3_scores[i] * 100:.2f}%`")
else:
    st.info("Please upload your resume first.")

st.subheader("Resume - Job Description Match Score")
if st.session_state.get("resume_uploaded") and st.session_state.get("job_cleanedtext"):
    score = match_resume_job(st.session_state.resume_cleanedtext, st.session_state.job_cleanedtext)
    st.success(f"Match Score: {score}%")
else:
    st.info("Please upload both resume and job description.")

st.subheader("Missing Skills Detected")
method = st.radio("Select method to detect missing skills", ["spaCy Matcher", "DeepSeek AI"], index=0)
if st.session_state.get("resume_uploaded") and st.session_state.get("job_cleanedtext"):
    with st.spinner("Analyzing skill gaps..."):
        if method == "spaCy Matcher":
            missing_skills = find_missing_skills_spacy(
                st.session_state.resume_cleanedtext,
                st.session_state.job_cleanedtext)
        else:
            missing_skills = find_missing_skills_deepseek(
                st.session_state.resume_cleanedtext,
                st.session_state.job_cleanedtext)
    if missing_skills and not (isinstance(missing_skills[0], str) and missing_skills[0].startswith("Error")):
        st.warning("Suggested skills: " + ", ".join(skill.title() for skill in missing_skills))
    else:
        st.success("Your resume already aligns well with the job description!")
else:
    st.info("Please upload both resume and job description.")
