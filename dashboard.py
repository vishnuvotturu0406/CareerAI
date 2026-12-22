from pathlib import Path
import re

import gradio as gr
from docx import Document
from pypdf import PdfReader


def generate_resume_score_dashboard(report_text):

    if not report_text:
        return "### 📊 Resume Score\nNo score available."

    score_match = re.search(
        r"Total\s*(?:Score)?\s*[:\-]?\s*(\d{1,3})\s*/\s*100",
        report_text,
        re.IGNORECASE
    )

    if not score_match:
        score_match = re.search(
            r"Resume Score\s*[:\-]?\s*(\d{1,3})\s*/\s*100",
            report_text,
            re.IGNORECASE
        )

    if not score_match:
        return (
            "### 📊 Resume Score\n"
            "Score could not be extracted. "
            "Please check the Resume Scorecard in the full report."
        )

    score = min(100, int(score_match.group(1)))

    if score >= 90:
        rating = "Excellent 🌟"
    elif score >= 75:
        rating = "Very Good 👍"
    elif score >= 60:
        rating = "Good"
    elif score >= 40:
        rating = "Needs Improvement"
    else:
        rating = "Poor"

    return f"""
## 📊 Resume Performance Dashboard

# {score}/100

**Overall Rating:** {rating}

<progress value="{score}" max="100"></progress>

Your resume has received an estimated score of {score} out of 100.
"""

def extract_resume_text(file_path):
    if not file_path:
        raise gr.Error("Please upload your resume first.")

    extension = Path(file_path).suffix.lower()

    try:
        if extension == ".pdf":
            reader = PdfReader(file_path)
            extracted_text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )

        elif extension == ".docx":
            document = Document(file_path)
            parts = [paragraph.text for paragraph in document.paragraphs]

            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))

            extracted_text = "\n".join(parts)

        else:
            raise gr.Error("Please upload a PDF or DOCX file.")

        if not extracted_text.strip():
            raise gr.Error(
                "No readable text was found. Scanned PDFs may require OCR."
            )

        print("CareerAI: Resume text extracted successfully.")
        return extracted_text

    except gr.Error:
        raise

    except Exception as error:
        print("RESUME EXTRACTION ERROR:", repr(error))
        raise gr.Error(f"Resume extraction failed: {error}")
