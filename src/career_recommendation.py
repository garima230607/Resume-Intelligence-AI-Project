import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from text_preprocessing import preprocess_text

JOB_ROLES_DATA = [
    {"role": "Machine Learning Engineer", "description": "python machine learning deep learning scikit-learn tensorflow pytorch feature engineering model deployment fastapi docker aws sql git", "avg_salary": "$110,000 - $150,000"},
    {"role": "Data Scientist", "description": "python r sql statistics probability machine learning pandas numpy data analysis data visualization matplotlib seaborn a/b testing", "avg_salary": "$105,000 - $145,000"},
    {"role": "NLP / Generative AI Engineer", "description": "python nlp natural language processing generative ai llm prompt engineering langchain hugging face pytorch deep learning spacy nltk", "avg_salary": "$120,000 - $165,000"},
    {"role": "Data Analyst", "description": "sql excel python pandas data analysis data visualization tableau power bi statistics reporting matplotlib", "avg_salary": "$75,000 - $105,000"},
    {"role": "Backend Python Developer", "description": "python django flask fastapi sql postgresql mysql mongodb docker git linux rest api aws", "avg_salary": "$90,000 - $130,000"},
    {"role": "Full Stack Web Developer", "description": "javascript typescript html css react node.js sql mongodb git docker rest api", "avg_salary": "$85,000 - $125,000"},
    {"role": "Computer Vision Engineer", "description": "python computer vision opencv deep learning pytorch tensorflow image processing c++", "avg_salary": "$110,000 - $150,000"},
    {"role": "Cloud & DevOps Engineer", "description": "aws azure gcp docker kubernetes linux ci/cd git python bash automation", "avg_salary": "$105,000 - $145,000"}
]

def recommend_careers(extracted_skills, resume_text, top_n=3):
    df_roles = pd.DataFrame(JOB_ROLES_DATA)
    df_roles['processed_desc'] = df_roles['description'].apply(preprocess_text)
    skill_boost = " ".join(extracted_skills) * 3
    candidate_profile = preprocess_text(skill_boost + " " + resume_text)

    vectorizer = TfidfVectorizer()
    role_vectors = vectorizer.fit_transform(df_roles['processed_desc'])
    candidate_vector = vectorizer.transform([candidate_profile])

    os.makedirs('models', exist_ok=True)
    joblib.dump(vectorizer, 'models/tfidf_career_vectorizer.pkl')

    similarities = cosine_similarity(candidate_vector, role_vectors).flatten()
    df_roles['match_score'] = [round(score * 100, 2) for score in similarities]

    recommendations = df_roles.sort_values(by='match_score', ascending=False).head(top_n)
    return recommendations[['role', 'match_score', 'avg_salary']].to_dict(orient='records')
