# Sales Leadership RAG Chatbot

A retrieval-augmented generation (RAG) system that answers natural language questions about a B2B SaaS company's sales history using call transcripts, deal notes, churn reports, and quarterly business reviews.

Built with LangChain, Pinecone, Nebius, and Cohere — featuring hybrid retrieval (semantic + keyword search) with reranking for high-precision answers.

## What it does

A sales leader can ask questions like:

- *"Why did Crestline Manufacturing churn?"*
- *"What is the total revenue from Meridian Health Systems across all years?"*
- *"Crestline Manufacturing churned — how much revenue did we lose?"*

The system identifies whether a question needs document search, structured data, or both — then retrieves, reranks, and generates a cited answer grounded in the actual records.

## Architecture

```
                         ┌──────────────────┐
                         │  User Question   │
                         └────────┬─────────┘
                                  │
                         ┌────────▼─────────┐
                         │  Route Question   │
                         │  (keyword detect) │
                         └──┬─────────────┬──┘
                            │             │
              Qualitative   │             │   Quantitative
              questions     │             │   questions
                            ▼             ▼
               ┌────────────────┐  ┌──────────────────┐
               │ Hybrid Search  │  │ Structured Data  │
               │                │  │ (contract JSON)  │
               │ ┌────────────┐ │  └──────────────────┘
               │ │  Semantic   │ │
               │ │  (Pinecone) │ │
               │ │  top 10     │ │
               │ └────────────┘ │
               │ ┌────────────┐ │
               │ │  Keyword   │ │
               │ │  (BM25)    │ │
               │ │  top 10    │ │
               │ └────────────┘ │
               └───────┬────────┘
                       │
              ┌────────▼─────────┐
              │  Cohere Rerank   │
              │  (top 5)         │
              └────────┬─────────┘
                       │
              ┌────────▼─────────┐
              │  Llama 3.3 70B   │
              │  (via Nebius)    │
              │  Generate answer │
              └────────┬─────────┘
                       │
              ┌────────▼─────────┐
              │  Cited Answer    │
              └──────────────────┘
```

## Why hybrid retrieval?

Most RAG tutorials use a single embedding search. This project uses three retrieval stages, each solving a different problem:

**Semantic search (Pinecone + Nebius embeddings)** finds chunks by meaning. A question about "low adoption" matches a chunk about "only 4 of 12 users logging in" even though the words are different.

**Keyword search (BM25)** finds chunks by exact word match. It catches results that semantic search misses — like a specific contract ID, a person's name, or a product name that the embedding model doesn't weight heavily.

**Cohere Rerank** reads the question and each candidate chunk together and scores how well each chunk actually answers the question. This is more accurate than embedding similarity because it considers the full context, not just vector distance.

The combination retrieves broadly (20 candidates) then filters precisely (top 5), giving the LLM cleaner context and better answers.

## Two retrieval paths

The system routes questions to the right data source automatically:

| Question type | Route | Example |
|---|---|---|
| Qualitative | Hybrid search → Rerank → LLM | "Why did Redstone Energy churn?" |
| Quantitative | Structured data → LLM | "Total revenue from Meridian Health Systems?" |
| Hybrid | Both paths → LLM | "Crestline churned — how much revenue did we lose?" |

Routing uses keyword detection — questions containing words like "revenue", "total", "expiring", "discount" trigger the structured data path. Qualitative questions go through the vector search pipeline. Questions that match both get context from both sources.

## Corpus

62 synthetic documents simulating 3 years (2023–2025) of sales activity for a fictional B2B SaaS company selling two products (DataSync Pro and InsightIQ) to 12 customers.

| Document type | Count | Description |
|---|---|---|
| Call transcripts | 24 | 2 per customer, spread across years |
| Deal notes | 16 | New business, renewals, and upsells |
| Churn reports | 4 | Crestline, Redstone, Irongate, Castlepoint |
| QBR summaries | 18 | Top 3 customers, semi-annual, 3 years |

All documents are JSON files with `content` and `metadata` fields. A structured data spreadsheet served as the single source of truth during generation to prevent conflicting information across documents.

## Tech stack

| Component | Tool | Purpose |
|---|---|---|
| Orchestration | LangChain | Pipeline framework |
| Vector store | Pinecone | Dense semantic search (4096 dimensions) |
| Embeddings | Nebius — Qwen3-Embedding-8B | Convert text to vectors |
| Keyword search | BM25Retriever | Sparse keyword matching |
| Retrieval fusion | EnsembleRetriever | Combine semantic + keyword results |
| Reranking | Cohere Rerank v3.5 | Score and reorder candidates |
| LLM | Nebius — Llama 3.3 70B Instruct | Answer generation |
| Frontend | Streamlit | Chat interface |

## Project structure

```
rag-sales-chatbot/
├── README.md
├── requirements.txt
├── .env                    ← API keys (not committed)
├── ingest.py               ← Ingestion pipeline
├── query.py                ← CLI query tool
├── app.py                  ← Streamlit chat frontend
├── corpus/                 ← 62 JSON documents
│   ├── call_transcript_C001_2023-05-15.json
│   ├── churn_report_C004.json
│   ├── deal_note_C001_2023.json
│   ├── qbr_C001_2023-07-18.json
│   └── ...
├── data/
│   └── sales_corpus_source_of_truth.xlsx
└── evals/
    └── rag_evals.xlsx
```

## Setup

### Prerequisites

- Python 3.9+
- Pinecone account (free tier works)
- Nebius Token Factory account
- Cohere account (free tier works)

### Installation

```bash
git clone https://github.com/your-username/rag-sales-chatbot.git
cd rag-sales-chatbot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
NEBIUS_API_KEY=your-nebius-api-key
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX=rag-sales-langchain
COHERE_API_KEY=your-cohere-api-key
```

### Create Pinecone index

In the Pinecone dashboard, create an index with:
- Name: `rag-sales-langchain`
- Dimensions: 4096
- Metric: cosine

### Run ingestion

```bash
python3 ingest.py
```

This loads 62 documents, cleans them, splits into ~166 chunks, embeds with Nebius, and stores in Pinecone.

### Run the chatbot

**Streamlit frontend:**
```bash
streamlit run app.py
```

**CLI version:**
```bash
python3 query.py
```

## Pipeline details

### Ingestion (ingest.py)

1. **Load** — reads 62 JSON files from the corpus folder
2. **Clean** — strips header blocks from all document types except QBR summaries (headers contain metadata already stored separately; QBR section labels aid chunking)
3. **Chunk** — RecursiveCharacterTextSplitter at 800 characters with 100 character overlap, splitting on paragraphs first, sentences as fallback
4. **Embed** — Nebius Qwen3-Embedding-8B converts each chunk to a 4096-dimension vector
5. **Store** — vectors and metadata upserted to Pinecone

### Query (app.py / query.py)

1. **Route** — keyword detection determines if the question needs structured data, document search, or both
2. **Retrieve** — semantic search (Pinecone, top 10) and keyword search (BM25, top 10) run in parallel via EnsembleRetriever
3. **Rerank** — Cohere Rerank v3.5 scores all candidates and returns top 5
4. **Generate** — Llama 3.3 70B (via Nebius) produces a cited answer using the retrieved context

## Sample output

**Question:** *"Why did Crestline Manufacturing churn?"*

**Answer:** According to the churn report dated June 10, 2024, for Crestline Manufacturing (account executive: Tom Rivera), the primary reason for churn was low platform adoption — fewer than 4 of 12 licensed users were logging in regularly by Q1 2024. Operations Manager Dale Pruitt stated the interface was too complex for their day-to-day workflows. Tom Rivera offered a downgrade and a 15% discount (~$5,500), which Crestline declined. A secondary factor was budget pressure after investing in new CNC equipment. No direct competitor was named — Crestline reverted to spreadsheets and their ERP. Final ARR lost: $6,480.

*📄 Used document search*

**Question:** *"What is the total revenue from Meridian Health Systems across all years?"*

**Answer:** Based on the structured contract data, Meridian Health Systems' total revenue across all years is $145,800, broken down as: 2023: $43,200 (30 users, InsightIQ Enterprise), 2024: $47,880 (35 users, 5% discount), 2025: $54,720 (40 users, 5% discount). Account executive: Sarah Chen.

*📊 Used structured data + document search*

## Eval framework

18 evaluation questions across three retrieval paths:

| Path | Count | Description |
|---|---|---|
| Vector Store | 8 | Answered from unstructured documents |
| Tool Call | 6 | Require calculation against structured data |
| Hybrid | 4 | Require both vector search and structured data |

Each eval is scored on correctness, completeness, and source accuracy.

## Design decisions

**Why Nebius over OpenAI?** Demonstrates the ability to work with open-source models via inference APIs, not just proprietary providers. The system is provider-agnostic by design.

**Why BM25 instead of Pinecone sparse vectors?** BM25 runs in-memory with no additional infrastructure. For a 62-document corpus, this is simpler and equally effective. At production scale, Pinecone's native sparse-dense hybrid would be the better path.

**Why keyword-based routing instead of LLM routing?** Faster and deterministic. LLM-based routing adds latency and cost for a classification task that keyword matching handles reliably for this use case.

**Why 800-character chunks?** The corpus contains well-structured paragraphs. 800 characters keeps each chunk focused on a single topic (one churn reason, one negotiation exchange, one QBR section) without splitting mid-thought.

## Roadmap

- [ ] Complete eval scoring across all 18 questions
- [ ] Metadata filtering at query time (scope search to specific customer or year)
- [ ] Conversation memory for follow-up questions
- [ ] Deploy Streamlit app to Streamlit Cloud
- [ ] Add LLM-based routing for more nuanced question classification

## License

This project uses synthetic data generated for demonstration purposes. No real customer or company data is included.
