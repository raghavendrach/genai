import os
from pyexpat import model
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

# Search for and load the .env file
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")  # Set the GOOGLE_API_KEY environment variable

def model_call():
    model = init_chat_model("google_genai:gemini-2.5-flash-lite")
    response = model.invoke("What is the capital of Andhra Pradesh?")

    # print(model.profile)

    return response.content
