# AI-Powered Career Guidance & Resume Intelligence System

A command-line **AI/ML and Generative AI** application built in Python that parses PDF resumes, extracts technical skills with NLP, recommends aligned career paths via TF-IDF and Cosine Similarity, analyzes Job Description (JD) skill gaps, and provides personalized career coaching powered by **Google Gemini**.

## Key Features
* **PDF Resume Parsing & Section Extraction (`src/resume_parser.py`):** Extracts text and identifies contact details, education, projects, experience, and certifications using `PyMuPDF` and regular expressions.
* **NLP Preprocessing & Skill Extraction (`src/text_preprocessing.py`, `src/skill_extraction.py`):** Tokenizes text, removes stopwords, lemmatizes tokens via `NLTK`, and detects technical skills using boundary-aware matching.
* **Career Role Recommendations (`src/career_recommendation.py`):** Ranks top-matching tech roles using `TfidfVectorizer` and `cosine_similarity`.
* **Job Description Skill-Gap Analysis (`src/job_matching.py`):** Compares a resume against a target JD to highlight matching skills, missing skill gaps, semantic similarity, and an overall match score.
* **AI Resume Improvements & Career Mentor (`src/ai_suggestions.py`, `src/chatbot.py`):** Uses Google Gemini (`google-genai`) with environment-variable configuration to suggest factual resume phrasing improvements, a 4-week learning roadmap, and interactive career Q&A.
* **JSON Report Export (`main.py`):** Saves structured analysis results to `reports/career_analysis_report.json`.

## Project Structure
```text
Resume_Intelligence_AI_Project/
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── models/
│   └── tfidf_career_vectorizer.pkl
├── reports/
│   └── career_analysis_report.json
├── sample_data/
│   ├── sample_job_description.txt
│   └── sample_resume.pdf
└── src/
    ├── ai_suggestions.py
    ├── career_recommendation.py
    ├── chatbot.py
    ├── job_matching.py
    ├── resume_parser.py
    ├── skill_extraction.py
    └── text_preprocessing.py
