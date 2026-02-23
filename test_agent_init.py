import os
import sys

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(__file__))

try:
    from chatbot.google_adk_agent import GoogleADKMetaAgent
    agent = GoogleADKMetaAgent()
    print("Agent initialized successfully. Model 'gemini-flash-latest' is available.")
except Exception as e:
    print(f"Error initializing agent: {e}")
