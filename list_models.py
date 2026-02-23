import os
import google.generativeai as genai

# Configure the API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# List available models
models = genai.list_models()
for model in models:
    print(f"Model: {model.name}")
    print(f"Description: {model.description}")
    print(f"Supported methods: {model.supported_generation_methods}")
    print("-" * 50)
