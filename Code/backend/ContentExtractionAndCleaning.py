import re
from nltk.corpus import stopwords
from langchain_community.document_loaders import PyPDFLoader

def extract_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    raw_text = "\n".join(page.page_content for page in pages)
    return raw_text

stop_words = set(stopwords.words('english'))
custom_stopwords = {
    'resume', 'curriculum', 'vitae', 'objective', 'education', 'skills', 'summary', 'profile', 'projects',
    'company', 'company name', 'employer', 'city', 'state', 'address', 'location', 'zip', 'code',
    'bachelor', 'degree', 'college', 'high school', 'graduated', 'awarded', 'scholarship',
    'work experience', 'employment', 'specialist'
}
all_stopwords = stop_words.union(custom_stopwords)

def cleantxt(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [word for word in tokens if word not in all_stopwords and len(word) > 2]
    return " ".join(tokens)

