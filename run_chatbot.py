from chatbot.bot import ResultsChatbot
import sys

def main():
    print("Initializing Meta AI Chatbot...")
    try:
        bot = ResultsChatbot()
        print("\n" + "="*50)
        print(" META AI RESULTS ASSISTANT")
        print("="*50)
        print("I have analyzed the latest engineering report.")
        print("You can ask me about:")
        print(" - Model Accuracy")
        print(" - Identified Risks")
        print(" - Final Decision")
        print("Type 'exit' or 'quit' to stop.")
        print("-" * 50 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()
                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue

                response = bot.answer(user_input)
                print(f"\n{response}\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

    except Exception as e:
        print(f"Failed to start chatbot: {e}")

if __name__ == "__main__":
    main()
