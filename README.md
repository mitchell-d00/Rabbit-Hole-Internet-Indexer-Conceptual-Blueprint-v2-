# Rabbit Hole Internet Indexer — Conceptual Blueprint (v2)
*By Mitchell D McPhetridge*

## Intro

This is a conceptual blueprint for an AI-driven file/content indexer inspired by
old-school "FTP-style" directory indexing — the idea that you can crawl a tree of
paths, catalog what's there, and let people search it. The v1 update here keeps
that portability as the core design constraint: the system should work the same
way whether it's pointed at a local drive, an old FTP server, a cloud bucket, or a
web crawl target. No component should assume a specific vendor, cloud, or file
format. Swap the storage layer, swap the index backend, swap the embedding model —
the pipeline shape stays the same.

What's changed from the original 2024 draft:
- The indexing/search layer is described in **vendor-neutral terms** (any vector
  store, not "Elasticsearch specifically") so the design stays portable as tools change.
- Hybrid search (keyword + semantic) replaces pure vector similarity, which is
  the standard approach now — vector-only search underperforms hybrid on exact
  terms like model numbers, case citations, or filenames.
- Chunking is added — embedding a whole PDF as one vector loses precision;
  chunked embeddings retrieve much better on long documents.
- A permissions/access-control note is added, since "search everything" is
  dangerous the moment this touches a real file system with private content.
- The code sample is fixed to run (the original had smart quotes from a
  word processor, which breaks Python) and updated to reflect chunking + hybrid
  retrieval.

---

## 1. Core Components

### 1.1 File System Interface (Source Adapter Layer)
- **Purpose:** Scans directories or repositories — local, FTP, cloud, or web — and
  produces a structured, uniform index entry regardless of source.
- **Design principle:** Each source (local disk, S3, FTP, Google Drive, a web
  crawl) implements a small common adapter interface: `list()`, `read()`,
  `get_metadata()`. This is what keeps the whole system portable — the indexing
  and search layers never talk to S3 or FTP directly, only to the adapter.
- **Tools:** Any combination works behind the adapter — `ftplib` for legacy FTP,
  cloud SDKs (S3, Google Drive API), or crawlers (Apache Nutch, Scrapy) for the
  web case.
- **Metadata extractors:** filenames, sizes, types, timestamps, and (where
  applicable) access permissions.

### 1.2 Indexing Engine
- **Purpose:** Creates and maintains a queryable index of scanned content.
- **Index contents:**
  - File/path identifiers
  - Metadata (tags, keywords, permissions, timestamps)
  - **Chunked** semantic embeddings (not one embedding per whole file — see §3)
  - A keyword/full-text index alongside the vector index, for hybrid search
- **Tools:** Any vector-capable store works here — Elasticsearch/OpenSearch with
  native kNN, or a dedicated vector DB (Qdrant, Weaviate, pgvector, Pinecone). The
  blueprint intentionally doesn't pin to one; picking one is an implementation
  decision, not an architecture decision.

### 1.3 AI Search Layer
- **Purpose:** Interprets natural language queries and returns relevant content.
- **Capabilities:**
  - **Query translation:** turns a natural language question into a hybrid query
    (keyword filters + a query embedding).
  - **Semantic + lexical ranking:** blends vector similarity with keyword/BM25
    scoring rather than relying on embeddings alone.
  - **Optional agentic follow-up:** the LLM layer can decide a first search
    wasn't specific enough and re-query, narrow by folder/date, or ask a
    clarifying question — rather than a single fixed-shot search.
- **Tools:** Any current LLM with tool-use/function-calling, paired with a
  current embedding model (e.g., a modern sentence-embedding model — specific
  model choice is an implementation detail that will keep changing, so the
  blueprint doesn't hard-pin one).

### 1.4 Crawler/Sampler Component
- **Purpose:** Selectively fetches content for deeper analysis without
  downloading everything.
- **Strategy:**
  - Follow the structured index paths built by 1.1/1.2.
  - Prioritize by metadata signals (last modified, file type, folder depth).
  - Respect rate limits and robots/access rules when the source is a live
    FTP/web target rather than a static repository.

### 1.5 Integration/Output Layer
- **Purpose:** Presents results, or feeds them to downstream systems.
- **Output examples:** ranked result lists, relevance/confidence scores, and
  visualizations of index structure or semantic clusters.

---

## 2. Portability & Access Control

Two things worth stating explicitly, since they weren't called out in v1:

**Portability contract:** any new source only needs to implement the adapter
interface from §1.1. The indexing engine, search layer, and output layer never
change when you point the system at a new kind of source. This is what makes
"internet indexer" and "corporate file search" the same system under the hood.

**Access control:** the moment this indexes anything beyond public data, the
index itself needs to carry permission metadata, and the search layer needs to
filter results by the querying user's access rights *before* ranking — not
after. An elegant semantic search that leaks a document a user shouldn't see is
a real liability, not a hypothetical one.

---

## 3. Example Use Case: Scientific Research Repository

**Goal:** Search a large collection of academic papers, datasets, and code
archives in a cloud-based repository.

**File structure example:** `/physics`, `/biology`, `/AI` folders containing
PDFs, dataset archives, and code samples.

**Indexing workflow:**
1. Scan directories via the adapter layer; extract metadata (filenames,
   creation dates, keywords from titles/abstracts).
2. Split document content into chunks (e.g., ~500-token passages with overlap)
   rather than embedding the whole file at once.
3. Generate embeddings per chunk and store them alongside a keyword index.

**Search example:**
- Query: *"Papers on quantum computing published after 2020."*
- System filters by folder/tag hints (`/physics/quantum`, "quantum computing"),
  ranks by a blend of semantic relevance and date, and returns the best matches
  with the specific chunk that justified the match — not just the filename.

---

## 4. Technical Implementation (High-Level Python Example)

This fixes the smart-quote issue from v1 (which wouldn't run as-is), adds
chunking, and uses a vendor-neutral pattern that works whether the backend is
Elasticsearch, OpenSearch, or a dedicated vector DB.

```python
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

# Any current embedding model can slot in here; this is an implementation
# choice, not part of the architecture.
embedder = SentenceTransformer("all-mpnet-base-v2")

es = Elasticsearch("http://localhost:9200")
INDEX_NAME = "file_index"


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping word chunks for better retrieval granularity."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start = end - overlap
    return chunks


def index_file(file_path, metadata, content, permissions=None):
    """Chunk the file content and index each chunk with its own embedding."""
    chunks = chunk_text(content)
    for i, chunk in enumerate(chunks):
        embedding = embedder.encode(chunk).tolist()
        doc = {
            "file_path": file_path,
            "chunk_id": i,
            "chunk_text": chunk,
            "metadata": metadata,
            "permissions": permissions or [],
            "embedding": embedding,
        }
        es.index(index=INDEX_NAME, document=doc)


def search_index(query, user_permissions=None, top_k=10):
    """Hybrid search: keyword match blended with vector similarity,
    filtered by the querying user's permissions."""
    query_embedding = embedder.encode(query).tolist()

    search_body = {
        "size": top_k,
        "query": {
            "bool": {
                "must": [
                    {"match": {"chunk_text": query}}  # keyword/BM25 component
                ],
                "filter": (
                    [{"terms": {"permissions": user_permissions}}]
                    if user_permissions
                    else []
                ),
            }
        },
        "knn": {
            "field": "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": 100,
        },
    }
    return es.search(index=INDEX_NAME, body=search_body)


# Example usage
index_file(
    "/physics/quantum_paper_2021.pdf",
    metadata={"keywords": "quantum computing", "date": "2021"},
    content="Full extracted text of the paper goes here...",
    permissions=["public"],
)

results = search_index("Quantum computing research after 2020", user_permissions=["public"])
for hit in results["hits"]["hits"]:
    source = hit["_source"]
    print(f"File: {source['file_path']} (chunk {source['chunk_id']}) Score: {hit['_score']}")
```

---

## 5. Potential Applications Beyond Research

- **Corporate file management:** internal document search with permission-aware
  filtering baked in from the start.
- **E-libraries:** semantic navigation and recommendation across large digital
  collections.
- **Legal & compliance:** locating case- or regulation-relevant documents by
  metadata and semantic cues, with an audit trail of what was searched and
  returned.
- **Legacy archive migration:** because the source adapter layer abstracts FTP,
  local disk, and cloud identically, this is a natural fit for indexing old
  FTP-based archives while migrating them into modern, searchable systems —
  which is the "old search meets new search" idea the project started from.

---

*Thank you for reading — this is a modernization pass on the original 2024
concept, keeping the portable, source-agnostic architecture intact while
updating the retrieval mechanics and closing the access-control gap.*

— MDM 🐰🐭🐝♾️🍀❤️🌀🔁

## License

Original project material is available under the [MIT License](LICENSE). Third-party material retains its own notices. See [license scope and retained grants](LICENSE_SCOPE.md).
