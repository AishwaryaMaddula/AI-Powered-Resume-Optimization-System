import os, re, joblib, numpy as np
from nltk.corpus import stopwords
from Code.backend.DatasetCleaning import clean_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score

df = clean_dataset()
print(df.head(5))

stop_words = set(stopwords.words('english'))
custom_stopwords = {
    'resume', 'curriculum', 'vitae', 'objective',
    'education', 'skills', 'summary', 'profile', 'objective', 'objectives', 'projects', 'accomplishments', 'certification',  'course', 'highlights',
    'company', 'company name', 'employer', 'city', 'state', 'address', 'location', 'zip', 'code',
    'bachelor', 'degree', 'college', 'high school', 'graduated', 'awarded', 'scholarship',
    'work experience', 'employment', 'specialist'}
all_stopwords = stop_words.union(custom_stopwords)

def pre_clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [word for word in tokens if word not in all_stopwords and len(word) > 2]
    return " ".join(tokens)

df["Resume_cleaned"] = df["Resume_text"].apply(pre_clean)
vectorizer = TfidfVectorizer(stop_words=None, max_features=10000, ngram_range=(1, 2), min_df=2)
X = vectorizer.fit_transform(df["Resume_cleaned"])

le = LabelEncoder()
y = le.fit_transform(df["Category"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

print("Macro F1 Score:", f1_score(y_test, y_pred, average='macro'))
print("Micro F1 Score:", f1_score(y_test, y_pred, average='micro'))
print("Weighted F1 Score:", f1_score(y_test, y_pred, average='weighted'))

'''
joblib.dump(model, "../Code/models/resume_category_model.pkl")
joblib.dump(vectorizer, "..Code/models/resume_vectorizer.pkl")
joblib.dump(le, "../Code/models/label_encoder.pkl")

np.save("classical_preds.npy", y_pred)
np.save("classical_labels.npy", y_test)
'''

