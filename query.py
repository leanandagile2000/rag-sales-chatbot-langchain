import os
from dotenv import load_dotenv
from langchain_nebius import NebiusEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nebius import ChatNebius
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
import json
from langchain.retrievers import EnsembleRetriever
from langchain_cohere import CohereRerank
# Step 1: Load API keys
load_dotenv()

# Step 2: Connect to Pinecone with the same embedding model
embeddings = NebiusEmbeddings(
    model="Qwen/Qwen3-Embedding-8B",
    nebius_api_key=os.getenv("NEBIUS_API_KEY")
)

vector_store = PineconeVectorStore(
    index_name=os.getenv("PINECONE_INDEX"),
    embedding=embeddings
)

# Step 3: Test a simple semantic search
query = "Why did Crestline Manufacturing churn?"
results = vector_store.similarity_search(query, k=5)

print(f"Query: {query}\n")
for i, doc in enumerate(results):
    print(f"--- Result {i+1} ---")
    print(f"Content: {doc.page_content[:200]}...")
    print(f"Metadata: {doc.metadata}\n")
    

# Step 4: Set up BM25 keyword search
# Load all chunks for BM25 (it searches in memory, not Pinecone)
corpus_path = "corpus"
all_chunks = []


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)

for filename in os.listdir(corpus_path):
    if filename.endswith(".json"):
        with open(os.path.join(corpus_path, filename), "r") as f:
            data = json.load(f)
            content = data["content"]
            metadata = data["metadata"]
            
            if metadata["doc_type"] != "qbr_summary":
                parts = content.split("\n\n")
                content = "\n\n".join(parts[1:]).strip()
            
            splits = text_splitter.split_text(content)
            for i, split in enumerate(splits):
                all_chunks.append(Document(
                    page_content=split,
                    metadata={**metadata, "chunk_index": i}
                ))

bm25_retriever = BM25Retriever.from_documents(all_chunks, k=10)

# Test BM25
bm25_results = bm25_retriever.invoke(query)

print(f"\n--- BM25 Results ---")
for i, doc in enumerate(bm25_results):
    print(f"Result {i+1}: {doc.page_content[:100]}...")
    print(f"Metadata: {doc.metadata}\n")
    

# Step 5: Combine semantic + BM25 with Ensemble Retriever
semantic_retriever = vector_store.as_retriever(search_kwargs={"k": 10})

ensemble_retriever = EnsembleRetriever(
    retrievers=[semantic_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)

# Step 6: Rerank with Cohere
reranker = CohereRerank(
    model="rerank-v3.5",
    top_n=5,
    cohere_api_key=os.getenv("COHERE_API_KEY")
)

# Get combined results, then rerank
ensemble_results = ensemble_retriever.invoke(query)
reranked_results = reranker.compress_documents(ensemble_results, query)

print(f"\n--- Reranked Results (Top 5) ---")
for i, doc in enumerate(reranked_results):
    print(f"Result {i+1} (score: {doc.metadata.get('relevance_score', 'N/A')}):")
    print(f"Content: {doc.page_content[:200]}...")
    print(f"Metadata: {doc.metadata}\n")
    

# Step 7: Set up the LLM
llm = ChatNebius(
    model="meta-llama/Llama-3.3-70B-Instruct",
    api_key=os.getenv("NEBIUS_API_KEY")
)

# Step 8: Build the prompt
system_prompt = """You are a sales intelligence assistant for a B2B SaaS company. 
Answer questions using ONLY the provided context. Never answer from general knowledge.
If the context doesn't contain the answer, say "I don't have information about that in our records."

When answering:
- Cite the document type and date
- Include the customer name and account executive
- Be specific and factual"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

# Step 9: Format context from reranked results
context = "\n\n---\n\n".join([
   f"[{doc.metadata.get('doc_type', 'unknown')} | {doc.metadata.get('date', 'unknown')} | {doc.metadata.get('customer_name', 'unknown')} | AE: {doc.metadata.get('account_executive', 'unknown')}]\n{doc.page_content}"
    for doc in reranked_results
])

# Step 10: Generate answer
chain = prompt | llm
response = chain.invoke({"context": context, "question": query})

print(f"\n{'='*50}")
print(f"QUESTION: {query}")
print(f"{'='*50}")
print(f"ANSWER:\n{response.content}")