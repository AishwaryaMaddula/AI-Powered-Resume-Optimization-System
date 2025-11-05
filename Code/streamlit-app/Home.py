import streamlit as st

st.set_page_config(page_title="Resume Optimizer", layout="centered")
st.title("Resume _Optimizer_")
st.divider()
st.markdown("""
Welcome! This streamlit-app helps you optimize your resume for specific job descriptions.

All you have to do is just upload your Resume and Paste a Job Description in the sidebar.

We will:
- Show the Category to which your resume belongs
- Show Resume - Job Description Match Score
- Suggest Missing Keywords related to Job Description in your Resume
- Rewrite your Resume using AI!
""")