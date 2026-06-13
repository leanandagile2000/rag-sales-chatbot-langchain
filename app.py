import os
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_nebius import NebiusEmbeddings, ChatNebius
from langchain_pinecone import PineconeVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Page config
st.set_page_config(page_title="Sales Intelligence RAG", page_icon="💼")
st.title("💼 Sales Intelligence RAG Chatbot")
st.caption("Ask questions about customers, deals, churn, and QBRs")

# Load everything once using Streamlit's cache
@st.cache_resource
def setup_pipeline():
    # Embeddings + Pinecone
    embeddings = NebiusEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        nebius_api_key=os.getenv("NEBIUS_API_KEY")
    )
    
    vector_store = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX"),
        embedding=embeddings
    )
    
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    
    # BM25
    corpus_path = "corpus"
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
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
    
    # Ensemble
    ensemble_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )
    
    # Reranker
    reranker = CohereRerank(
        model="rerank-v3.5",
        top_n=5,
        cohere_api_key=os.getenv("COHERE_API_KEY")
    )
    
    # LLM + Prompt
    llm = ChatNebius(
        model="meta-llama/Llama-3.3-70B-Instruct",
        api_key=os.getenv("NEBIUS_API_KEY")
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a sales intelligence assistant for a B2B SaaS company.
Answer questions using ONLY the provided context. Never answer from general knowledge.
If the context doesn't contain the answer, say "I don't have information about that in our records."

When answering:
- Cite the document type and date
- Include the customer name and account executive
- Be specific and factual"""),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    
    chain = prompt | llm
    
    return ensemble_retriever, reranker, chain

ensemble_retriever, reranker, chain = setup_pipeline()
# Structured data tool
contracts = [
    {"customer":"Meridian Health Systems","customer_id":"C001","product":"InsightIQ","tier":"Enterprise","users":30,"ppu":120,"discount":0,"ae":"Sarah Chen","year":2023,"annual":43200,"start":"2023-03-01","end":"2024-02-29"},
    {"customer":"Apex Logistics Co.","customer_id":"C002","product":"DataSync Pro","tier":"Starter","users":10,"ppu":50,"discount":0,"ae":"James Okafor","year":2023,"annual":6000,"start":"2023-01-15","end":"2024-01-14"},
    {"customer":"Bluewater Financial","customer_id":"C003","product":"InsightIQ","tier":"Starter","users":5,"ppu":80,"discount":0,"ae":"Sarah Chen","year":2023,"annual":4800,"start":"2023-07-01","end":"2024-06-30"},
    {"customer":"Crestline Manufacturing","customer_id":"C004","product":"DataSync Pro","tier":"Starter","users":12,"ppu":50,"discount":10,"ae":"Tom Rivera","year":2023,"annual":6480,"start":"2023-06-01","end":"2024-05-31"},
    {"customer":"Harmon Retail Group","customer_id":"C005","product":"DataSync Pro","tier":"Enterprise","users":50,"ppu":75,"discount":0,"ae":"James Okafor","year":2023,"annual":45000,"start":"2023-11-01","end":"2024-10-31"},
    {"customer":"Summit Tech Partners","customer_id":"C008","product":"InsightIQ","tier":"Enterprise","users":25,"ppu":120,"discount":0,"ae":"James Okafor","year":2023,"annual":36000,"start":"2023-05-01","end":"2024-04-30"},
    {"customer":"NorthBridge Consulting","customer_id":"C010","product":"DataSync Pro","tier":"Starter","users":10,"ppu":50,"discount":5,"ae":"Sarah Chen","year":2023,"annual":5700,"start":"2023-03-01","end":"2024-02-29"},
    {"customer":"Redstone Energy","customer_id":"C007","product":"DataSync Pro","tier":"Enterprise","users":55,"ppu":75,"discount":0,"ae":"Sarah Chen","year":2023,"annual":49500,"start":"2023-09-01","end":"2024-08-31"},
    {"customer":"Pinnacle Education","customer_id":"C006","product":"DataSync Pro","tier":"Starter","users":10,"ppu":50,"discount":10,"ae":"Tom Rivera","year":2023,"annual":5400,"start":"2023-02-01","end":"2024-01-31"},
    {"customer":"Fairview Legal Group","customer_id":"C009","product":"InsightIQ","tier":"Starter","users":5,"ppu":80,"discount":0,"ae":"Tom Rivera","year":2023,"annual":4800,"start":"2023-05-01","end":"2024-04-30"},
    {"customer":"Irongate Construction","customer_id":"C011","product":"DataSync Pro","tier":"Starter","users":15,"ppu":50,"discount":0,"ae":"Tom Rivera","year":2023,"annual":9000,"start":"2023-04-01","end":"2024-03-31"},
    {"customer":"Castlepoint Media","customer_id":"C012","product":"InsightIQ","tier":"Starter","users":8,"ppu":80,"discount":5,"ae":"James Okafor","year":2023,"annual":7296,"start":"2023-08-01","end":"2024-07-31"},
    {"customer":"Meridian Health Systems","customer_id":"C001","product":"InsightIQ","tier":"Enterprise","users":35,"ppu":120,"discount":5,"ae":"Sarah Chen","year":2024,"annual":47880,"start":"2024-03-01","end":"2025-02-28"},
    {"customer":"Apex Logistics Co.","customer_id":"C002","product":"DataSync Pro","tier":"Enterprise","users":50,"ppu":75,"discount":0,"ae":"James Okafor","year":2024,"annual":45000,"start":"2024-01-15","end":"2025-01-14"},
    {"customer":"Bluewater Financial","customer_id":"C003","product":"InsightIQ","tier":"Enterprise","users":25,"ppu":120,"discount":0,"ae":"Sarah Chen","year":2024,"annual":36000,"start":"2024-07-01","end":"2025-06-30"},
    {"customer":"Harmon Retail Group","customer_id":"C005","product":"DataSync Pro","tier":"Enterprise","users":60,"ppu":75,"discount":0,"ae":"James Okafor","year":2024,"annual":54000,"start":"2024-11-01","end":"2025-10-31"},
    {"customer":"Pinnacle Education","customer_id":"C006","product":"DataSync Pro","tier":"Enterprise","users":50,"ppu":75,"discount":5,"ae":"Tom Rivera","year":2024,"annual":42750,"start":"2024-02-01","end":"2025-01-31"},
    {"customer":"Summit Tech Partners","customer_id":"C008","product":"InsightIQ","tier":"Enterprise","users":30,"ppu":120,"discount":0,"ae":"James Okafor","year":2024,"annual":43200,"start":"2024-05-01","end":"2025-04-30"},
    {"customer":"Fairview Legal Group","customer_id":"C009","product":"InsightIQ","tier":"Enterprise","users":25,"ppu":120,"discount":5,"ae":"Tom Rivera","year":2024,"annual":34200,"start":"2024-05-01","end":"2025-04-30"},
    {"customer":"NorthBridge Consulting","customer_id":"C010","product":"DataSync Pro","tier":"Enterprise","users":50,"ppu":75,"discount":0,"ae":"Sarah Chen","year":2024,"annual":45000,"start":"2024-03-01","end":"2025-02-28"},
    {"customer":"Meridian Health Systems","customer_id":"C001","product":"InsightIQ","tier":"Enterprise","users":40,"ppu":120,"discount":5,"ae":"Sarah Chen","year":2025,"annual":54720,"start":"2025-03-01","end":"2025-12-31"},
    {"customer":"Apex Logistics Co.","customer_id":"C002","product":"DataSync Pro","tier":"Enterprise","users":55,"ppu":75,"discount":0,"ae":"James Okafor","year":2025,"annual":49500,"start":"2025-01-15","end":"2025-12-31"},
    {"customer":"Bluewater Financial","customer_id":"C003","product":"InsightIQ","tier":"Enterprise","users":30,"ppu":120,"discount":0,"ae":"Sarah Chen","year":2025,"annual":43200,"start":"2025-07-01","end":"2025-12-31"},
    {"customer":"Harmon Retail Group","customer_id":"C005","product":"DataSync Pro","tier":"Enterprise","users":65,"ppu":75,"discount":0,"ae":"James Okafor","year":2025,"annual":58500,"start":"2025-11-01","end":"2025-12-31"},
    {"customer":"Pinnacle Education","customer_id":"C006","product":"DataSync Pro","tier":"Enterprise","users":55,"ppu":75,"discount":5,"ae":"Tom Rivera","year":2025,"annual":47025,"start":"2025-02-01","end":"2025-12-31"},
    {"customer":"Summit Tech Partners","customer_id":"C008","product":"InsightIQ","tier":"Enterprise","users":35,"ppu":120,"discount":0,"ae":"James Okafor","year":2025,"annual":50400,"start":"2025-05-01","end":"2025-12-31"},
    {"customer":"Fairview Legal Group","customer_id":"C009","product":"InsightIQ","tier":"Enterprise","users":30,"ppu":120,"discount":0,"ae":"Tom Rivera","year":2025,"annual":43200,"start":"2025-05-01","end":"2025-12-31"},
    {"customer":"NorthBridge Consulting","customer_id":"C010","product":"DataSync Pro","tier":"Enterprise","users":60,"ppu":75,"discount":0,"ae":"Sarah Chen","year":2025,"annual":54000,"start":"2025-03-01","end":"2025-12-31"}
]

STRUCTURED_KEYWORDS = ["revenue", "total", "how much", "cost", "pricing", "users", "user count",
    "expiring", "renewal", "contract end", "discount", "arr", "annual", "monthly"]

def needs_structured_data(question):
    return any(kw in question.lower() for kw in STRUCTURED_KEYWORDS)

def get_structured_context(question):
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    return f"Today's date: {today}\n\nContract data:\n{json.dumps(contracts, indent=2)}"

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if question := st.chat_input("Ask about customers, deals, or churn..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    
    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching records..."):
            use_structured = needs_structured_data(question)
            
            # Vector search context
            ensemble_results = ensemble_retriever.invoke(question)
            reranked_results = reranker.compress_documents(ensemble_results, question)
            rag_context = "\n\n---\n\n".join([
                f"[{doc.metadata.get('doc_type', 'unknown')} | {doc.metadata.get('date', 'unknown')} | {doc.metadata.get('customer_name', 'unknown')} | AE: {doc.metadata.get('account_executive', 'unknown')}]\n{doc.page_content}"
                for doc in reranked_results
            ])
            
            # Add structured data if needed
            if use_structured:
                structured_context = get_structured_context(question)
                context = f"STRUCTURED DATA:\n{structured_context}\n\nDOCUMENT CONTEXT:\n{rag_context}"
                source_note = "📊 Used structured data + document search"
            else:
                context = rag_context
                source_note = "📄 Used document search"
            
            response = chain.invoke({"context": context, "question": question})
            st.markdown(response.content)
            st.caption(source_note)
    
    st.session_state.messages.append({"role": "assistant", "content": response.content})