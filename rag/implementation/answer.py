from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_core.documents import Document
from pathlib import Path

import os


load_dotenv(override=True)

nvidia_api_key = os.environ['NVIDIA_NIM_API_KEY']
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
RETRIEVAL_K = 5


embeddings = NVIDIAEmbeddings(
  model="nvidia/llama-nemotron-embed-1b-v2", 
  api_key=nvidia_api_key, 
  truncate="NONE", 
)

llm = ChatNVIDIA(
  model="openai/gpt-oss-20b",
  api_key=nvidia_api_key, 
  temperature=0,
)

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever()


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    return retriever.invoke(question, k=RETRIEVAL_K)


def combined_question(question: str, history: list[dict] = []) -> str:
    """
    Combine all the user's messages into a single string.
    """
    prior = "\n".join(m["content"] for m in history if m["role"] == "user")
    return prior + "\n" + question

def answer_question(question: str, history: list[dict] = [])->tuple[str, list[Document]]:
    combined_query = combined_question(question, history)
    docs = fetch_context(combined_query)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content, docs
