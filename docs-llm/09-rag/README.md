# 📘 অধ্যায় ৯: RAG (Retrieval Augmented Generation)

## 🎯 RAG কী?

**RAG** হলো একটি কৌশল যেখানে LLM এর সাথে external knowledge base থেকে প্রাসঙ্গিক তথ্য retrieve করে answer generate করা হয়।

```
Query → [Retriever] → Relevant Documents → [LLM + Context] → Answer
```

### কেন RAG দরকার?

| সমস্যা | RAG সমাধান |
|--------|-----------|
| Knowledge Cutoff | Real-time তথ্য |
| Hallucination | Grounded responses |
| Domain-specific | Custom knowledge base |
| Privacy | Private data ব্যবহার |

---

## 🏗️ RAG Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        RAG Pipeline                         │
│                                                             │
│  ┌──────────┐     ┌──────────┐     ┌──────────────────┐   │
│  │  Query   │────►│Embedding │────►│  Vector Search   │   │
│  │          │     │  Model   │     │    (Retrieval)   │   │
│  └──────────┘     └──────────┘     └────────┬─────────┘   │
│                                              │              │
│                                     Top-K Documents        │
│                                              │              │
│  ┌──────────────────────────────────────────▼───────────┐  │
│  │                    LLM Prompt                        │  │
│  │  Context: [Retrieved Documents]                       │  │
│  │  Question: [User Query]                               │  │
│  │  Answer:                                              │  │
│  └──────────────────────────────────────────────────────┘  │
│                           │                                 │
│                           ▼                                 │
│                    Generated Answer                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Vector Database

### Embeddings কী?

Text কে numerical vector এ রূপান্তর যা semantic meaning ধারণ করে।

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

text = "Machine learning is fascinating"
embedding = model.encode(text)
print(embedding.shape)  # (384,)
```

### Popular Vector Databases:

| Database | বৈশিষ্ট্য | ব্যবহার |
|----------|----------|--------|
| Chroma | Simple, local | Development |
| Pinecone | Cloud, scalable | Production |
| Weaviate | Open source, ML-native | Production |
| Milvus | High performance | Large scale |
| FAISS | Fast, Meta | Research |
| Qdrant | Rust-based, fast | Production |

### Chroma উদাহরণ:

```python
import chromadb
from chromadb.utils import embedding_functions

# Client তৈরি
client = chromadb.Client()

# Embedding function
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Collection তৈরি
collection = client.create_collection(
    name="my_documents",
    embedding_function=ef
)

# Documents যোগ
collection.add(
    documents=[
        "Python is a programming language",
        "Machine learning uses algorithms",
        "Deep learning is a subset of ML"
    ],
    ids=["doc1", "doc2", "doc3"]
)

# Query
results = collection.query(
    query_texts=["What is Python?"],
    n_results=2
)
print(results)
```

---

## 🔧 RAG Implementation

### Basic RAG with LangChain:

```python
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import TextLoader

# ১. Documents লোড
loader = TextLoader("knowledge_base.txt")
documents = loader.load()

# ২. Text Split
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
splits = text_splitter.split_documents(documents)

# ৩. Vector Store তৈরি
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(splits, embeddings)

# ৪. Retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# ৫. QA Chain
llm = ChatOpenAI(model="gpt-4")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# ৬. Query
result = qa_chain("What is machine learning?")
print(result["result"])
print(result["source_documents"])
```

---

## 📑 Document Processing

### Text Splitting Strategies:

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter
)

# Character-based
char_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

# Token-based
token_splitter = TokenTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Markdown-aware
md_splitter = MarkdownTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

### Document Loaders:

```python
from langchain.document_loaders import (
    TextLoader,
    PDFLoader,
    CSVLoader,
    WebBaseLoader,
    DirectoryLoader
)

# PDF
pdf_loader = PDFLoader("document.pdf")

# Website
web_loader = WebBaseLoader("https://example.com")

# Directory
dir_loader = DirectoryLoader(
    "./documents/",
    glob="**/*.txt"
)
```

---

## 🎯 Advanced RAG Techniques

### ১. Hybrid Search:

```python
# Keyword + Semantic search
from langchain.retrievers import BM25Retriever, EnsembleRetriever

# BM25 (keyword)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# Vector (semantic)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Ensemble
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)
```

### ২. Reranking:

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CohereRerank

# Reranker
compressor = CohereRerank()

# Compressed retriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)
```

### ৩. Query Transformation:

```python
# HyDE (Hypothetical Document Embedding)
def hyde_retrieve(query):
    # ১. LLM দিয়ে hypothetical answer generate
    hypothetical_doc = llm.generate(
        f"Write a passage that answers: {query}"
    )
    
    # ২. Hypothetical doc embed করে search
    results = vectorstore.similarity_search(hypothetical_doc)
    
    return results
```

### ৪. Parent Document Retriever:

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

# ছোট chunks retrieve করো, বড় context দাও
store = InMemoryStore()
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter
)
```

---

## 📊 Evaluation

### RAG Metrics:

```python
# Retrieval Metrics
# - Recall@K: কতগুলো relevant docs retrieve হলো
# - MRR: Mean Reciprocal Rank
# - NDCG: Normalized Discounted Cumulative Gain

# Generation Metrics
# - Faithfulness: Answer কি context থেকে এসেছে?
# - Relevance: Answer কি question এর সাথে প্রাসঙ্গিক?
# - Groundedness: Hallucination check

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

results = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision]
)
```

### RAGAS Framework:

```python
from datasets import Dataset
from ragas import evaluate

# Evaluation dataset
data = {
    "question": ["What is ML?"],
    "answer": ["ML is..."],
    "contexts": [["Context 1", "Context 2"]],
    "ground_truth": ["Ground truth answer"]
}

dataset = Dataset.from_dict(data)
results = evaluate(dataset)
print(results)
```

---

## 🔒 Production Considerations

### ১. Caching:

```python
from langchain.cache import InMemoryCache
import langchain

langchain.llm_cache = InMemoryCache()
```

### ২. Streaming:

```python
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

llm = ChatOpenAI(
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()]
)
```

### ৩. Error Handling:

```python
def safe_rag_query(query, fallback="I don't have enough information."):
    try:
        results = retriever.get_relevant_documents(query)
        if not results:
            return fallback
        return qa_chain(query)["result"]
    except Exception as e:
        logging.error(f"RAG error: {e}")
        return fallback
```

---

## 📝 সারসংক্ষেপ

| Component | Purpose |
|-----------|---------|
| Embedding Model | Text → Vector |
| Vector Store | Store & Search |
| Retriever | Find relevant docs |
| LLM | Generate answer |
| Reranker | Improve relevance |

---

## ➡️ পরবর্তী অধ্যায়
[Quantization](../10-quantization/README.md)

## ⬅️ আগের অধ্যায়
[Prompt Engineering](../08-prompting/README.md)
