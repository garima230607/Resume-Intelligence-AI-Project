from sklearn.feature_extraction.text import TfidfVectorizer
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
