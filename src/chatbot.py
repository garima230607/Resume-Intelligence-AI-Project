from ai_suggestions import get_gemini_client

def start_career_chatbot(resume_sections, candidate_skills, recommended_roles):
    try:
        client = get_gemini_client()
    except EnvironmentError as e:
        print(f"\n[ERROR] {e}")
        return

    roles_str = ", ".join([f"{r['role']} ({r['match_score']}%)" for r in recommended_roles])

    system_context = f"""
    You are a personalized AI Career Mentor. Answer the candidate's career, interview, and skill-building questions using their actual profile below. Do not invent achievements they don't have. Keep answers clear, encouraging, and concise for terminal reading.

    [CANDIDATE PROFILE]
    - Skills: {', '.join(candidate_skills)}
    - Education: {resume_sections.get('education')}
    - Projects: {resume_sections.get('projects')}
    - Experience: {resume_sections.get('experience')}
    - Top Recommended Roles: {roles_str}
    """

    chat_history = [system_context]

    print("\n========================================================")
    print("   INTERACTIVE AI CAREER MENTOR (Type 'exit' to quit)")
    print("========================================================")
    print("Ask anything about interview prep, skill roadmaps, or your resume!\n")

    while True:
        user_query = input("You: ").strip()
        if not user_query:
            continue
        if user_query.lower() in ['exit', 'quit', 'bye']:
            print("AI Mentor: Best of luck with your career journey! Goodbye.")
            break

        chat_history.append(f"Candidate: {user_query}")
        full_prompt = "\n".join(chat_history) + "\nAI Mentor:"

        try:
            response = client.models.generate_content(
                model='gemini-3.5-flash-lite',
                contents=full_prompt,
            )
            reply = response.text.strip()
            print(f"\nAI Mentor:\n{reply}\n")
            chat_history.append(f"AI Mentor: {reply}")
        except Exception as e:
            print(f"\n[API ERROR] {str(e)}\n")
