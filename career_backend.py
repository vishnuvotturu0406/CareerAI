
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Get API key
API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.8-flash"


def get_career_guidance(name, skills, interest):

    # Validate input
    if not name.strip():
        return "Please enter your name."

    if not skills.strip():
        return "Please enter your skills."

    if not API_KEY:
        return "Gemini API key is missing."

    try:

        # Connect to Gemini
        client = genai.Client(api_key=API_KEY)

        # Prepare prompt
        prompt = f"""
        You are an expert AI career guidance assistant.

        Analyze the following student information.

        Student Name: {name}

        Student Skills:
        {skills}

        Career Interest:
        {interest}

        Provide the following:

        1. Student Profile Summary
        2. Identified Technical Skills
        3. Suitable Top 5 Career Roles
        4. Explanation for Each Career Role
        5. Skills Missing for These Roles
        6. Recommended Technologies to Learn
        7. A Personalized 3-Month Learning Roadmap
        8. Five Interview Preparation Questions

        Important:
        - Use simple English.
        - Do not invent student qualifications.
        - Separate existing skills from suggested skills.
        - Do not guarantee employment.
        """

        # Send prompt to Gemini
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        return response.text or "No response generated."

    except Exception as error:

        return f"Gemini API Error: {str(error)}"
