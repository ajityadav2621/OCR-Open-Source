from dotenv import load_dotenv
load_dotenv()

from google import genai
import os

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("=== Models available on your API key ===\n")
for model in client.models.list():
    print(f"  {model.name}")