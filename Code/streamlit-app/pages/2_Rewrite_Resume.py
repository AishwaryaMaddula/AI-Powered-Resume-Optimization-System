import streamlit as st
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'backend')))
from ResumeRewriterDeepSeek import rewrite_resume, save_as_docx, generate_pdf
from ContentExtractionAndCleaning import extract_pdf, cleantxt
import tempfile

st.set_page_config(page_title="Rewrite Resume", layout="centered")
st.title("Rewrite Resume using AI")

if not st.session_state.get("resume_uploaded") or not st.session_state.get("job_cleanedtext"):
    st.warning("Resume and/or Job Description not found. You can upload them below if you missed the 'Analyse Resume' page.")

    uploaded_resume = st.file_uploader("Upload Resume (.pdf)", type=["pdf"])
    job_description_input = st.text_area("Paste Job Description", height=150)

    if uploaded_resume and job_description_input:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_resume.read())
            tmp_path = tmp.name

        resume_text = extract_pdf(tmp_path)
        resume_cleaned = cleantxt(resume_text)
        os.remove(tmp_path)

        job_cleaned = cleantxt(job_description_input)

        st.session_state.resume_text = resume_text
        st.session_state.resume_cleanedtext = resume_cleaned
        st.session_state.job_description_input = job_description_input
        st.session_state.job_cleanedtext = job_cleaned
        st.session_state.resume_uploaded = True

        st.success("Resume and Job Description uploaded successfully.")

if st.session_state.get("resume_uploaded") and st.session_state.get("job_cleanedtext"):
    if st.button("Rewrite My Resume"):
        with st.spinner("Rewriting your resume..."):
            rewritten = rewrite_resume(
                st.session_state.resume_text,
                st.session_state.job_description_input
            )
        if rewritten.startswith("Error"):
            st.error(rewritten)
        else:
            st.success("Resume rewritten successfully.")
            st.session_state.rewritten_resume = rewritten
        if "rewritten_resume" in st.session_state:
            st.text_area("AI-Optimized Resume", st.session_state.rewritten_resume, height=400)
            st.download_button(
                label="Download Optimized Resume (Text)",
                data=st.session_state.rewritten_resume,
                file_name="optimized_resume.txt",
                mime="text/plain"
            )
            pdf_buffer = generate_pdf(st.session_state.rewritten_resume)
            st.download_button(
                label="Download Optimized Resume (PDF)",
                data=pdf_buffer,
                file_name="optimized_resume.pdf",
                mime="application/pdf"
            )
            docx_buffer = save_as_docx(st.session_state.rewritten_resume)
            st.download_button(
                label="Download Optimized Resume (Word)",
                data=docx_buffer,
                file_name="optimized_resume.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )