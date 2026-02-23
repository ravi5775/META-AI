import os
import sys

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(__file__))

from chatbot.google_adk_agent import GoogleADKMetaAgent

def test_agent_initialization():
    try:
        agent = GoogleADKMetaAgent()
        print("Agent initialized successfully!")
        print(f"Model: {agent.model.model_name}")
        return True
    except Exception as e:
        print(f"Error initializing agent: {e}")
        return False

if __name__ == "__main__":
    test_agent_initialization()
