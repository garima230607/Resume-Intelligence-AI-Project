import os
import subprocess
import sys

# Ensure reportlab is installed so we can generate a valid sample_resume.pdf automatically
try:
    from reportlab.pdfgen import canvas
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "reportlab", "-q"])
    from reportlab.pdfgen import canvas

os.makedirs("src", exist_ok=True)
os.makedirs("sample_data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

files = {
    "requirements.txt": """PyMuPDF==1.24.2
nltk==3.8.1
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
joblib==1.4.2
python-dotenv==1.0.1
google-genai==0.3.0
reportlab==4.1.0
""",
    ".env.example": """# Copy this file to .env and add your actual Google Gemini API Key
GEMINI_API_KEY=your_google_gemini_api_key_here
""",
    ".gitignore": """.env
__pycache__/
*.pyc
.DS_Store
""",
    "sample_data/sample_job_description.txt": """Job Title: Junior Machine Learning Engineer
Requirements:
We are looking for a motivated Junior Machine Learning Engineer with strong skills in Python, SQL, Pandas, NumPy, and Scikit-Learn. Experience with Natural Language Processing (NLP), Deep Learning (PyTorch or TensorFlow), Git, Docker, and cloud platforms (AWS or GCP) is highly desirable. The candidate will build predictive models, preprocess large datasets, and deploy REST APIs using FastAPI or Flask.
""",
    "src/resume_parser.py": """import os
import re
import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")
    if not pdf_path.lower().endswith('.pdf'):
        raise ValueError("Invalid file format. Please provide a .pdf file.")

    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            if len(doc) == 0:
                raise ValueError("The uploaded PDF file is empty.")
            for page in doc:
                text += page.get_text("text") + "\\n"
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF file: {str(e)}")

    if not text.strip():
        raise ValueError("No readable text found in PDF. Ensure it is not a scanned image.")
    return text.strip()

def extract_resume_sections(raw_text):
    email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}', raw_text)
    phone_match = re.search(r'(\\+?\\d{1,3}[-.\\s]?)?\\(?\\d{3}\\)?[-.\\s]?\\d{3}[-.\\s]?\\d{4}', raw_text)

    sections = {
        "email": email_match.group(0) if email_match else "Not found",
        "phone": phone_match.group(0) if phone_match else "Not found",
        "education": "",
        "experience": "",
        "projects": "",
        "certifications": "",
        "interests": "",
        "raw_text": raw_text
    }

    section_headers = {
        "education": r"(education|academic|qualification|degree)",
        "experience": r"(experience|employment|work history|internship)",
        "projects": r"(projects|personal projects|academic projects)",
        "certifications": r"(certifications|certificates|achievements|awards)",
        "interests": r"(interests|hobbies|activities)"
    }

    lines = raw_text.split('\\n')
    current_section = None

    for line in lines:
        clean_line = line.strip()
        if not clean_line:
            continue

        if len(clean_line.split()) <= 5:
            matched_header = False
            for sec_key, pattern in section_headers.items():
                if re.search(pattern, clean_line, re.IGNORECASE):
                    current_section = sec_key
                    matched_header = True
                    break
            if matched_header:
                continue

        if current_section:
            sections[current_section] += clean_line + " "

    for key in ["education", "experience", "projects", "certifications", "interests"]:
        sections[key] = sections[key].strip() if sections[key].strip() else "Not explicitly sectioned"

    return sections
""",
    "src/text_preprocessing.py": """import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def ensure_nltk_resources():
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet']
    for res in resources:
        try:
            nltk.data.find(f'tokenizers/{res}' if 'punkt' in res else f'corpora/{res}')
        except LookupError:
            nltk.download(res, quiet=True)

ensure_nltk_resources()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\\+\\#\\.\\s]', ' ', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 1
    ]
    return " ".join(cleaned_tokens)
""",
    "src/skill_extraction.py": """import re

SKILL_DATABASE = {
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "r", "go", "rust",
    "html", "css", "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "opencv", "nltk", "spacy",
    "generative ai", "llm", "prompt engineering", "langchain", "hugging face",
    "data analysis", "data visualization", "matplotlib", "seaborn", "tableau", "power bi", "excel",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "github", "linux", "ci/cd",
    "mysql", "postgresql", "mongodb", "sqlite", "redis", "spark", "hadoop",
    "statistics", "probability", "linear algebra", "a/b testing", "feature engineering"
}

def extract_skills(text):
    text_lower = text.lower()
    found_skills = set()
    for skill in SKILL_DATABASE:
        escaped_skill = re.escape(skill)
        pattern = r'(?<![a-z0-9])' + escaped_skill + r'(?![a-z0-9])'
        if re.search(pattern, text_lower):
            found_skills.add(skill)
    return sorted(list(found_skills))
""",
    "src/career_recommendation.py": """import os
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
""",
    "src/job_matching.py": """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from skill_extraction import extract_skills
from text_preprocessing import preprocess_text

def analyze_job_match(resume_text, candidate_skills, jd_text):
    jd_skills = extract_skills(jd_text)
    candidate_set = set(candidate_skills)
    jd_set = set(jd_skills)

    matching_skills = sorted(list(candidate_set.intersection(jd_set)))
    missing_skills = sorted(list(jd_set.difference(candidate_set)))

    skill_match_pct = round((len(matching_skills) / len(jd_set) * 100), 2) if jd_set else 0.0

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([preprocess_text(resume_text), preprocess_text(jd_text)])
    semantic_score = round(cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100, 2)

    overall_score = round((0.7 * skill_match_pct) + (0.3 * semantic_score), 2)

    return {
        "overall_match_score": overall_score,
        "skill_match_percentage": skill_match_pct,
        "semantic_similarity": semantic_score,
        "required_jd_skills": jd_skills,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills
    }
""",
    "src/ai_suggestions.py": """import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_google_gemini_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or invalid. Please create a '.env' file and set GEMINI_API_KEY."
        )
    return genai.Client(api_key=api_key)

def generate_ai_career_insights(resume_sections, candidate_skills, target_role=None, missing_skills=None):
    client = get_gemini_client()
    role_context = f"Target Role: {target_role}" if target_role else "Target Role: Best aligned tech/AI role"
    gap_context = f"Identified Missing Skills: {', '.join(missing_skills)}" if missing_skills else "No specific skill gap provided."

    prompt = f\"\"\"
    You are an expert Technical Recruiter and AI Career Coach. Analyze the following candidate resume data strictly without inventing any fake work experience, metrics, or achievements.

    Candidate Extracted Skills: {', '.join(candidate_skills)}
    Education: {resume_sections.get('education')}
    Projects: {resume_sections.get('projects')}
    Experience: {resume_sections.get('experience')}
    {role_context}
    {gap_context}

    Provide a structured response covering these 4 sections:
    1. **Tailored Professional Summary** (3-4 impactful lines based strictly on their real skills).
    2. **Resume & Project Description Improvements** (Actionable ways to rephrase existing projects using strong action verbs without fabricating facts).
    3. **Recommended Skills to Learn Next** (Prioritized list based on market demand and their gaps).
    4. **4-Week Personalized Learning Roadmap** (Week-by-week practical study and mini-project plan).
    \"\"\"

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"[API ERROR] Could not generate AI insights: {str(e)}"
""",
    "src/chatbot.py": """from ai_suggestions import get_gemini_client

def start_career_chatbot(resume_sections, candidate_skills, recommended_roles):
    try:
        client = get_gemini_client()
    except EnvironmentError as e:
        print(f"\\n[ERROR] {e}")
        return

    roles_str = ", ".join([f"{r['role']} ({r['match_score']}%)" for r in recommended_roles])

    system_context = f\"\"\"
    You are a personalized AI Career Mentor. Answer the candidate's career, interview, and skill-building questions using their actual profile below. Do not invent achievements they don't have. Keep answers clear, encouraging, and concise for terminal reading.

    [CANDIDATE PROFILE]
    - Skills: {', '.join(candidate_skills)}
    - Education: {resume_sections.get('education')}
    - Projects: {resume_sections.get('projects')}
    - Experience: {resume_sections.get('experience')}
    - Top Recommended Roles: {roles_str}
    \"\"\"

    chat_history = [system_context]

    print("\\n========================================================")
    print("   INTERACTIVE AI CAREER MENTOR (Type 'exit' to quit)")
    print("========================================================")
    print("Ask anything about interview prep, skill roadmaps, or your resume!\\n")

    while True:
        user_query = input("You: ").strip()
        if not user_query:
            continue
        if user_query.lower() in ['exit', 'quit', 'bye']:
            print("AI Mentor: Best of luck with your career journey! Goodbye.")
            break

        chat_history.append(f"Candidate: {user_query}")
        full_prompt = "\\n".join(chat_history) + "\\nAI Mentor:"

        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=full_prompt,
            )
            reply = response.text.strip()
            print(f"\\nAI Mentor:\\n{reply}\\n")
            chat_history.append(f"AI Mentor: {reply}")
        except Exception as e:
            print(f"\\n[API ERROR] {str(e)}\\n")
""",
    "main.py": """import os
import sys
import json

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from resume_parser import extract_text_from_pdf, extract_resume_sections
from skill_extraction import extract_skills
from career_recommendation import recommend_careers
from job_matching import analyze_job_match
from ai_suggestions import generate_ai_career_insights
from chatbot import start_career_chatbot

def main():
    print("\\n================================================================")
    print("   AI-POWERED CAREER GUIDANCE & RESUME INTELLIGENCE SYSTEM")
    print("================================================================")

    while True:
        pdf_path = input("\\nEnter path to candidate Resume PDF (e.g., sample_data/sample_resume.pdf): ").strip().strip('"')
        try:
            raw_text = extract_text_from_pdf(pdf_path)
            sections = extract_resume_sections(raw_text)
            skills = extract_skills(raw_text)
            print("\\n[SUCCESS] Resume parsed successfully!")
            break
        except Exception as e:
            print(f"[ERROR] {e}")

    print("\\n--- EXTRACTED CANDIDATE PROFILE ---")
    print(f"Email          : {sections['email']}")
    print(f"Phone          : {sections['phone']}")
    print(f"Identified Skills ({len(skills)}): {', '.join(skills) if skills else 'None detected'}")
    print(f"Education      : {sections['education'][:150]}...")
    print(f"Projects       : {sections['projects'][:150]}...")

    recommendations = recommend_careers(skills, raw_text, top_n=3)
    last_jd_analysis = None

    while True:
        print("\\n================================================================")
        print("                         MAIN MENU")
        print("================================================================")
        print("1. View Top Career Recommendations (TF-IDF + Cosine Similarity)")
        print("2. Job Description (JD) Matching & Skill-Gap Analysis")
        print("3. Generate AI Resume Improvements & Learning Roadmap (Gemini)")
        print("4. Launch Interactive AI Career Chatbot")
        print("5. Save Full Analysis Report to 'reports/'")
        print("6. Exit")
        print("================================================================")

        choice = input("Select an option (1-6): ").strip()

        if choice == '1':
            print("\\n--- TOP RECOMMENDED CAREER PATHS ---")
            for idx, rec in enumerate(recommendations, 1):
                print(f"{idx}. {rec['role']} | Match Score: {rec['match_score']}% | Est. Salary: {rec['avg_salary']}")

        elif choice == '2':
            print("\\nProvide Job Description via:")
            print("  [1] Text file path (e.g., sample_data/sample_job_description.txt)")
            print("  [2] Paste text directly in terminal")
            jd_mode = input("Select (1 or 2): ").strip()

            jd_text = ""
            if jd_mode == '1':
                jd_path = input("Enter JD file path: ").strip().strip('"')
                if os.path.exists(jd_path):
                    with open(jd_path, 'r', encoding='utf-8') as f:
                        jd_text = f.read()
                else:
                    print("[ERROR] File not found.")
                    continue
            elif jd_mode == '2':
                print("Paste Job Description below (press Enter twice when finished):")
                lines = []
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                jd_text = "\\n".join(lines)
            else:
                print("[ERROR] Invalid option.")
                continue

            if not jd_text.strip():
                print("[ERROR] Job description cannot be empty.")
                continue

            last_jd_analysis = analyze_job_match(raw_text, skills, jd_text)
            print("\\n--- JOB DESCRIPTION MATCH & SKILL-GAP REPORT ---")
            print(f"Overall Match Score     : {last_jd_analysis['overall_match_score']}%")
            print(f"Explicit Skill Match    : {last_jd_analysis['skill_match_percentage']}%")
            print(f"Semantic Similarity     : {last_jd_analysis['semantic_similarity']}%")
            print(f"Matching Skills         : {', '.join(last_jd_analysis['matching_skills']) or 'None'}")
            print(f"Missing Skills (Gaps)   : {', '.join(last_jd_analysis['missing_skills']) or 'None!'}")

        elif choice == '3':
            print("\\n[INFO] Contacting Google Gemini AI for personalized guidance...")
            target = recommendations[0]['role'] if recommendations else None
            missing = last_jd_analysis['missing_skills'] if last_jd_analysis else None
            insights = generate_ai_career_insights(sections, skills, target_role=target, missing_skills=missing)
            print("\\n================ AI CAREER & RESUME INSIGHTS ================\\n")
            print(insights)
            print("\\n=============================================================")

        elif choice == '4':
            start_career_chatbot(sections, skills, recommendations)

        elif choice == '5':
            os.makedirs('reports', exist_ok=True)
            report_path = 'reports/career_analysis_report.json'
            report_data = {
                "extracted_skills": skills,
                "top_career_recommendations": recommendations,
                "job_match_analysis": last_jd_analysis
            }
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=4)
            print(f"\\n[SUCCESS] Report saved to '{report_path}'.")

        elif choice == '6':
            print("Exiting application. Goodbye!")
            break
        else:
            print("[ERROR] Invalid choice. Please select 1-6.")

if __name__ == "__main__":
    main()
""",
    "README.md": """# AI-Powered Career Guidance and Resume Intelligence System

## Overview
A command-line AI/ML and Generative AI application that parses PDF resumes, extracts candidate skills using NLP, recommends optimal career roles via TF-IDF and Cosine Similarity, performs Job Description skill-gap analysis, and provides a personalized Google Gemini AI career mentor.

## Setup & Execution
1. Install dependencies: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add `GEMINI_API_KEY=your_key`
3. Run: `python main.py`
"""
}

for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

# Generate a ready-to-test sample_data/sample_resume.pdf
c = canvas.Canvas("sample_data/sample_resume.pdf")
lines = [
    "GARIMA YADAV",
    "Email: garima.yadav@example.com | Phone: +91-9876543210",
    "",
    "EDUCATION",
    "B.Tech in Computer Science and Engineering (AI & ML) - 2026",
    "",
    "TECHNICAL SKILLS",
    "Python, SQL, Pandas, NumPy, Scikit-Learn, NLP, Machine Learning, Flask, Git, Matplotlib, Seaborn",
    "",
    "PROJECTS",
    "1. AI-Powered Student Performance Prediction System: Built ML pipeline with Random Forest and Logistic Regression.",
    "2. Resume Intelligence & NLP Matcher: Extracted technical skills using NLTK and TF-IDF Cosine Similarity.",
    "",
    "CERTIFICATIONS",
    "AI/ML with Python Training Program - Interns Elite"
]
y = 780
for line in lines:
    c.drawString(50, y, line)
    y -= 20
c.save()

print("[SUCCESS] All Major Project files and sample_data/sample_resume.pdf created!")