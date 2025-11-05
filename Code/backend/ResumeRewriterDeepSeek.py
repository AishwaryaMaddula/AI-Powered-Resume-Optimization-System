from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import io
from io import BytesIO
import os
import requests
from dotenv import load_dotenv
from docx import Document

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

def find_missing_skills_deepseek(resume_text, job_description):
    try:
        prompt = f"""
        You are a resume optimization assistant.

        Below is a Job Description:
        {job_description}
        
        Below is a Candidate's Resume:
        {resume_text}
        
        List the top 5 most relevant skills, tools, or technologies that are missing or underrepresented in the resume but are expected in the job description.
        
        Return them as a plain, comma-separated list.
        """
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Skill Gap Detector"
        }
        data = {
            "model": "deepseek/deepseek-r1",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        skills = [s.strip() for s in content.split(",") if s.strip()]
        return skills
    except Exception as e:
        return [f"Error fetching AI skills: {str(e)}"]


def rewrite_resume(resume_text, job_description):
    try:
        prompt = (
            f"You are a highly skilled Resume Optimization Assistant.\n\n"
            f"Here is the Job Description:\n{job_description}\n\n"
            f"Here is the User's current Resume:\n{resume_text}\n\n"
            f"Your task:\n"
            f"- Rewrite and professionally improve the resume to better match the job description.\n"
            f"- Add any missing skills, tools, or responsibilities from the job description.\n"
            f"- Use a clean and formal tone suitable for ATS (Applicant Tracking Systems).\n"
            f"- Keep resume sections like Professional Summary, Skills, Experience.\n"
            f"- Do not invent fake experiences, but enhance existing points.\n"
            f"- Return ONLY the improved resume in a structured format with sections and bullet points.\n"
        )
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Resume Rewriter"
        }
        data = {
            "model": "deepseek/deepseek-r1",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
        response.raise_for_status()
        rewritten_resume = response.json()["choices"][0]["message"]["content"].strip()
        if not rewritten_resume:
            return "Error: Failed to rewrite resume"

        return rewritten_resume

    except Exception as e:
        return f"Error rewriting resume: {str(e)}"

def save_as_docx(text):
    buffer = BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buffer)
    buffer.seek(0)
    return buffer

def generate_pdf(text, filename="updated_resume.pdf"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(line, styles["Normal"]) for line in text.split("\n") if line.strip()]
    doc.build(story)
    buffer.seek(0)
    return buffer