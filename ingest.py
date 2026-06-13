import os
import json
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_nebius import NebiusEmbeddings
from langchain_pinecone import PineconeVectorStore
# Step 1: Load API keys
load_dotenv()

# Step 2: Load all JSON files from corpus
corpus_path = "corpus"
documents = []

for filename in os.listdir(corpus_path):
    if filename.endswith(".json"):
        with open(os.path.join(corpus_path, filename), "r") as f:
            data = json.load(f)
            documents.append(data)

print(f"Loaded {len(documents)} documents")
print(f"First file keys: {list(documents[0].keys())}")
# Step 3: Clean — strip headers except for QBR summaries
cleaned_documents = []

for doc in documents:
    content = doc["content"]
    metadata = doc["metadata"]

    if metadata["doc_type"] == "qbr_summary":
        cleaned = content.strip()
    else:
        parts = content.split("\n\n")
        cleaned = "\n\n".join(parts[1:]).strip()

    cleaned = cleaned.replace("\n\n\n", "\n\n")

    cleaned_documents.append({
        "content": cleaned,
        "metadata": metadata
    })

print(f"Cleaned {len(cleaned_documents)} documents")
print(f"\nSample cleaned content (first 200 chars):")
print(cleaned_documents[0]["content"][:200])

# Step 4: Chunk documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = []

for doc in cleaned_documents:
    splits = text_splitter.split_text(doc["content"])
    for i, split in enumerate(splits):
        chunks.append(Document(
            page_content=split,
            metadata={**doc["metadata"], "chunk_index": i}
        ))

print(f"Created {len(chunks)} chunks from {len(cleaned_documents)} documents")
print(f"\nSample chunk content (first 300 chars):")
print(chunks[0].page_content[:300])
print(f"\nSample chunk metadata:")
print(chunks[0].metadata)

# Step 5: Embed and store in Pinecone
embeddings = NebiusEmbeddings(
    model="Qwen/Qwen3-Embedding-8B",
    nebius_api_key=os.getenv("NEBIUS_API_KEY")
)
vector_store = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=os.getenv("PINECONE_INDEX")
)

print(f"Stored {len(chunks)} chunks in Pinecone")