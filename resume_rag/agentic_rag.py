from typing import TypedDict, List

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ====================================================
# LLM
# ====================================================

# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash-lite",
#     temperature=0
# )

from langchain_groq import ChatGroq
llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
        # other params...
    )

# ====================================================
# EMBEDDINGS
# ====================================================

embeddings = DeterministicFakeEmbedding(size=4096)

# ====================================================
# LOAD RESUME
# ====================================================

loader = TextLoader("resume.txt")
documents = loader.load()

# ====================================================
# SPLIT DOCUMENTS
# ====================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# ====================================================
# VECTOR STORE
# ====================================================

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ====================================================
# STATE
# ====================================================

class AgentState(TypedDict):
    question: str
    documents: List[Document]
    answer: str

# ====================================================
# RETRIEVE NODE
# ====================================================

def retrieve_documents(state: AgentState):

    question = state["question"]

    retrieved_docs = retriever.invoke(question)

    return {
        **state,
        "documents": retrieved_docs
    }

# ====================================================
# GENERATE NODE
# ====================================================

def generate_answer(state: AgentState):

    question = state["question"]

    documents = state["documents"]

    context = "\n\n".join(
        doc.page_content
        for doc in documents
    )

    prompt = f"""
You are a resume assistant.

Answer ONLY from the resume context below.

If the answer is not present in the resume,
say:

'I could not find that information in the resume.'

Resume Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return {
        **state,
        "answer": response.content
    }

# ====================================================
# GRAPH
# ====================================================

workflow = StateGraph(AgentState)

workflow.add_node(
    "retrieve",
    retrieve_documents
)

workflow.add_node(
    "generate",
    generate_answer
)

workflow.set_entry_point("retrieve")

workflow.add_edge(
    "retrieve",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)

app = workflow.compile()

# ====================================================
# CHAT LOOP
# ====================================================

while True:

    question = input("\nAsk Question: ")

    if question.lower() == "exit":
        break

    result = app.invoke(
        {
            "question": question,
            "documents": [],
            "answer": ""
        }
    )

    print("\nAnswer:")
    print(result["answer"])