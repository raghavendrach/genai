import os
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

os.environ["OPENAI_API_KEY"] =  os.getenv("OPENAI_API_KEY")  # Set the OPENAI_API_KEY environment variable

model = init_chat_model("gpt-5.4")

def openai_model_call():
    model = init_chat_model("openai:gpt-5.4")
    response = model.invoke("Why do parrots talk?")

    return response.content



