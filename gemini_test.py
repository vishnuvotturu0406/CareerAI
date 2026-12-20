
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Check API key
if not api_key:
    print("API key not found. Check your .env file.")
    raise SystemExit

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Send a question to Gemini
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain Artificial Intelligence in 5 simple sentences."
)

# Display Gemini response
print("\nGemini AI Response:\n")
print(response.text)
