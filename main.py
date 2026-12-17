import os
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
    print("\n================================================================")
    print("   AI-POWERED CAREER GUIDANCE & RESUME INTELLIGENCE SYSTEM")
    print("================================================================")

    while True:
        pdf_path = input("\nEnter path to candidate Resume PDF (e.g., sample_data/sample_resume.pdf): ").strip().strip('"')
        try:
            raw_text = extract_text_from_pdf(pdf_path)
            sections = extract_resume_sections(raw_text)
            skills = extract_skills(raw_text)
            print("\n[SUCCESS] Resume parsed successfully!")
            break
        except Exception as e:
            print(f"[ERROR] {e}")

    print("\n--- EXTRACTED CANDIDATE PROFILE ---")
    print(f"Email          : {sections['email']}")
    print(f"Phone          : {sections['phone']}")
    print(f"Identified Skills ({len(skills)}): {', '.join(skills) if skills else 'None detected'}")
    print(f"Education      : {sections['education'][:150]}...")
    print(f"Projects       : {sections['projects'][:150]}...")

    recommendations = recommend_careers(skills, raw_text, top_n=3)
    last_jd_analysis = None

    while True:
        print("\n================================================================")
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
            print("\n--- TOP RECOMMENDED CAREER PATHS ---")
            for idx, rec in enumerate(recommendations, 1):
                print(f"{idx}. {rec['role']} | Match Score: {rec['match_score']}% | Est. Salary: {rec['avg_salary']}")

        elif choice == '2':
            print("\nProvide Job Description via:")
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
                jd_text = "\n".join(lines)
            else:
                print("[ERROR] Invalid option.")
                continue

            if not jd_text.strip():
                print("[ERROR] Job description cannot be empty.")
                continue

            last_jd_analysis = analyze_job_match(raw_text, skills, jd_text)
            print("\n--- JOB DESCRIPTION MATCH & SKILL-GAP REPORT ---")
            print(f"Overall Match Score     : {last_jd_analysis['overall_match_score']}%")
            print(f"Explicit Skill Match    : {last_jd_analysis['skill_match_percentage']}%")
            print(f"Semantic Similarity     : {last_jd_analysis['semantic_similarity']}%")
            print(f"Matching Skills         : {', '.join(last_jd_analysis['matching_skills']) or 'None'}")
            print(f"Missing Skills (Gaps)   : {', '.join(last_jd_analysis['missing_skills']) or 'None!'}")

        elif choice == '3':
            print("\n[INFO] Contacting Google Gemini AI for personalized guidance...")
            target = recommendations[0]['role'] if recommendations else None
            missing = last_jd_analysis['missing_skills'] if last_jd_analysis else None
            insights = generate_ai_career_insights(sections, skills, target_role=target, missing_skills=missing)
            print("\n================ AI CAREER & RESUME INSIGHTS ================\n")
            print(insights)
            print("\n=============================================================")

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
            print(f"\n[SUCCESS] Report saved to '{report_path}'.")

        elif choice == '6':
            print("Exiting application. Goodbye!")
            break
        else:
            print("[ERROR] Invalid choice. Please select 1-6.")

if __name__ == "__main__":
    main()
