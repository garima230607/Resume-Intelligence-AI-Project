import os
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

    prompt = f"""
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
    """

    try:
        response = client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"[API ERROR] Could not generate AI insights: {str(e)}"
