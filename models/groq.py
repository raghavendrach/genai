import os
from dotenv import load_dotenv

load_dotenv()

if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] =  os.getenv("GROQ_API_KEY")


from langchain_groq import ChatGroq

def groq_model_call():
    llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
        # other params...
    )

    messages = [
        (
            "system",
            "You are a helpful assistant that answers questions of user",
        ),
        ("human", "myself raghu"),
    ]
    ai_msg = llm.invoke(messages)
    ai_msg

    return ai_msg.content


print(groq_model_call())