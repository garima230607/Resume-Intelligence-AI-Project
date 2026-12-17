import re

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
