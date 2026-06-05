from models.gemini import model_call
from models.groq import groq_model_call
# from models.openai import openai_model_call

def main():
    print("Hello from genai!")


if __name__ == "__main__":
    main()
    # print(model_call())
    # print(openai_model_call())
    # print(groq_model_call())
    print(rag_model_call())