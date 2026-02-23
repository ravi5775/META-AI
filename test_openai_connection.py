
from dotenv import load_dotenv
import os
from openai import OpenAI

# Load environment variables (override system envs to ensure .env is used)
load_dotenv(override=True)

def test_connection():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found.")
        return

    print(f"Checking OpenAI API connection...")

    try:
        client = OpenAI(api_key=api_key)
        # Simple call to list models to verify auth
        models = client.models.list()
        print("SUCCESS: OpenAI API connection established.")
        print(f"Retrieved {len(list(models))} models.")
    except Exception as e:
        print(f"FAILED: Connection error - {e}")

if __name__ == "__main__":
    test_connection()
