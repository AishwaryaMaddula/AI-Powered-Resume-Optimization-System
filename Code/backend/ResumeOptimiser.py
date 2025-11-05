import re
import spacy
from spacy.matcher import Matcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer, util

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer('all-MiniLM-L6-v2')

def match_resume_job(resume, job_description):
    embeddings = model.encode([resume, job_description], convert_to_tensor=True)
    similarity_score = util.cos_sim(embeddings[0], embeddings[1])
    match_percentage = round(float(similarity_score) * 100, 2)
    return match_percentage

def extract_technical_phrases(text):
    doc = nlp(text)
    matcher = Matcher(nlp.vocab)
    skills = set()
    TECH_SKILL_PATTERNS = [
        [{"POS": "NOUN"}, {"POS": "NOUN"}],
        [{"POS": "ADJ"}, {"POS": "NOUN"}],
        [{"POS": "PROPN"}, {"POS": "PROPN"}]
    ]
    for pattern in TECH_SKILL_PATTERNS:
        matcher.add("TECH_SKILL", [pattern])
    for chunk in doc.noun_chunks:
        if 2 <= len(chunk.text.split()) <= 4:
            skills.add(chunk.text.lower())
    for match_id, start, end in matcher(doc):
        skills.add(doc[start:end].text.lower())

    return skills

def find_missing_skills_spacy(resume_text, jd_text, top_k=5):
    resume_skills = extract_technical_phrases(resume_text)
    jd_skills = list(extract_technical_phrases(jd_text))
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([jd_text])
    jd_vocab_scores = dict(zip(vectorizer.get_feature_names_out(), tfidf.toarray()[0]))
    ranked = sorted(
        jd_skills,
        key=lambda phrase: sum(jd_vocab_scores.get(word.lower(), 0) for word in phrase.split()),
        reverse=True
    )
    missing = []
    for phrase in ranked:
        if not any(util.cos_sim(
            model.encode(phrase, convert_to_tensor=True),
            model.encode(rs, convert_to_tensor=True)
        ) > 0.6 for rs in resume_skills):
            missing.append(phrase)
        if len(missing) >= top_k:
            break

    return missing