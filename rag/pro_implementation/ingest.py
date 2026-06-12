from dotenv import load_dotenv
import os, glob
from pathlib import Path
from tqdm import tqdm
from litellm import completion
from pydantic import BaseModel, Field
from openai import OpenAI
from chromadb import PersistentClient

load_dotenv(override=True)
NVIDIA_API_KEY = os.environ['NVIDIA_NIM_API_KEY']   
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = Path(__file__).parent.parent / "knowledge"

MODEL = "nvidia_nim/openai/gpt-oss-120b"
EMBEDDING_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
COLLECTION_NAME = "docs"
AVERAGE_CHUNK_SIZE = 500

openai = OpenAI(
  api_key=NVIDIA_API_KEY,
  base_url="https://integrate.api.nvidia.com/v1"
)

def fetch_document():
    """
    homemade version of the langchain document loader
    """

    documents = []
    for folder in KNOWLEDGE_BASE.iterdir():
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": doc_type, "source": file.as_posix(), "text": f.read()})
    print(f"Fetched {len(documents)} documents")

    return documents

class Result(BaseModel):
    page_content: str
    metadata: dict

class chunk(BaseModel):
    headline: str = Field(description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query")
    summary: str = Field(description="A few sentences summarizing the content of this chunk to answer common questions")
    original_text: str = Field(description="The original text of this chunk from the provided document, exactly as is, not changed in any way")

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text, metadata=metadata)
    
class Chunks(BaseModel):
    chunks: list[chunk]



def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned in the chunks - don't leave anything out.
This document should probably be split into {how_many} chunks, but you can have more or less as appropriate.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""

def make_message(document: dict):
    return [{"role": "user", "content": make_prompt(document)}]

def process_document(document):
    messages = make_message(document)
    response = completion(model=MODEL, messages=messages, response_format=Chunks)
    reply = response.choices[0].message.content
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    return [chunk.as_result(document) for chunk in doc_as_chunks]

def create_chunks(documents):
    chunks = []
    for doc in tqdm(documents):
        chunks.extend(process_document(doc))
    return chunks

def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)
    if COLLECTION_NAME in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION_NAME)

    texts = [chunk.page_content for chunk in chunks]
    emb = openai.embeddings.create(
        input=texts, 
        model=EMBEDDING_MODEL, 
        extra_body={"input_type": "query", "truncate": "NONE"}).data
    
    vectors = [e.embedding for e in emb]
    collection = chroma.get_or_create_collection(COLLECTION_NAME)
    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(
        ids=ids,
        embeddings=vectors,
        metadatas=metas,
        documents=texts,
    )

    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")

def main():
    docs = fetch_document()
    chunks = create_chunks(docs)
    create_embeddings(chunks)
    

if __name__ == "__main__":
    main()
