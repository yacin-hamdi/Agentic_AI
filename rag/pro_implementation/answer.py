from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pathlib import Path
from chromadb import PersistentClient
from litellm import completion
from openai import OpenAI
import os


load_dotenv(override=True)

NVIDIA_API_KEY = os.environ['NVIDIA_NIM_API_KEY']   
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = Path(__file__).parent.parent / "knowledge"
MODEL = "nvidia_nim/openai/gpt-oss-120b"
EMBEDDING_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
COLLECTION_NAME = "docs"
RETRIEVAL_K = 5



chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(COLLECTION_NAME)

openai = OpenAI(
  api_key=NVIDIA_API_KEY,
  base_url="https://integrate.api.nvidia.com/v1"
)

class RankOrder(BaseModel):
    order: list[int] = Field(description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number")

class Result(BaseModel):
    page_content: str
    metadata: dict

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""




def rerank(question, chunks):
    system_prompt = """
    You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
    """

    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance \
    to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"

    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = completion(model=MODEL, messages=messages, response_format=RankOrder)
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    print(order)
    return [chunks[i-1] for i in order]


def fetch_context_unranked(question):
    query = openai.embeddings.create(
        input=question, 
        model=EMBEDDING_MODEL, 
        extra_body={"input_type": "query", "truncate": "NONE"}).data[0].embedding
    results = collection.query(
        query_embeddings=[query], 
        n_results=RETRIEVAL_K

    )   

    chunks = []

    for result in zip(results['documents'][0], results['metadatas'][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))

    return chunks


def fetch_context(question):
    chunks = fetch_context_unranked(question)
    return rerank(question, chunks)

def make_rag_message(question, history, chunks):
    context = "\n\n".join(f"Extracted from {chunk.metadata['source']}\n {chunk.page_content}" for chunk in chunks)
    system_prompt = SYSTEM_PROMPT.format(context=context)

    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": question}]

    return messages

def rewrite_query(question, history=[]):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    message = f"""
You are in a conversation with a user, answering questions about the company Insurellm.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Respond only with a single, refined question that you will use to search the Knowledge Base.
It should be a VERY short specific question most likely to surface content. Focus on the question details.
Don't mention the company name unless it's a general question about the company.
IMPORTANT: Respond ONLY with the knowledgebase query, nothing else.
"""
    response = completion(model=MODEL, messages=[{"role": "user", "content": message}])
    return response.choices[0].message.content

def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    query = rewrite_query(question, history)
    reranked_chunks = fetch_context(query)
    messages = make_rag_message(question, history, reranked_chunks)
    results = completion(model=MODEL, messages=messages)
    return results.choices[0].message.content, reranked_chunks

