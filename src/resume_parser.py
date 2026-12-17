import os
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
                text += page.get_text("text") + "\n"
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF file: {str(e)}")

    if not text.strip():
        raise ValueError("No readable text found in PDF. Ensure it is not a scanned image.")
    return text.strip()

def extract_resume_sections(raw_text):
    email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', raw_text)
    phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', raw_text)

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

    lines = raw_text.split('\n')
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
