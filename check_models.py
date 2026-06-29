import os
import google.generativeai as genai

api_key = os.environ.get("GEMINI_API_KEY", "")
if not api_key:
    print("ERROR: GEMINI_API_KEY not set")
    input("Press Enter to exit...")
else:
    genai.configure(api_key=api_key)
    print("Available models that support generateContent:\n")
    with open("available_models.txt", "w") as f:
        for m in genai.list_models():
            if "generateContent" in m.supported_generation_methods:
                print(" -", m.name)
                f.write(m.name + "\n")
    print("\nSaved to available_models.txt")
    input("Press Enter to exit...")
