# Production-Grade RAG System

A comprehensive Retrieval Augmented Generation (RAG) system built for production use, featuring hybrid retrieval, cross-encoder reranking, citation enforcement, and versioned prompt management.

## 🎯 Features

- **Multi-Source Input**: Support for PDFs, DOCX, TXT files, and web pages
- **Intelligent Chunking**: 500-800 token chunks with 100-token overlap using smart boundaries
- **Hybrid Retrieval**: Combines BM25 keyword search with semantic search
- **Cross-Encoder Reranking**: Supports both sentence-transformers and Cohere rerankers
- **Citation Enforcement**: Automatic source tracking and citation enforcement
- **Versioned Prompts**: Configuration-driven prompt management with version control
- **Multiple LLM Support**: OpenAI, Cohere, and mock providers
- **Production Ready**: Logging, error handling, and monitoring throughout

## 📋 Architecture

```
┌─────────────────────────────────────────────────────┐
│         Input (PDFs, Docs, Web Pages)               │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Document Ingestion & Processing                │
├─────────────────────────────────────────────────────┤
│  • PDF extraction     • DOCX parsing                │
│  • Web scraping       • Text cleaning               │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Intelligent Chunking (500-800 tokens)          │
├─────────────────────────────────────────────────────┤
│  • Token-based sizing • 100-token overlap           │
│  • Semantic boundaries • Metadata preservation      │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Vector Store (FAISS)                           │
├──────────┬──────────────────────────────────────────┤
│ BM25     │      Semantic Search                     │
│ Index    │      (Embeddings Database)               │
└──────────┴──────────────────┬──────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Hybrid Retrieval (BM25 + Semantic)             │
├─────────────────────────────────────────────────────┤
│  • Weight: 0.4 BM25 + 0.6 Semantic (configurable)  │
│  • Retrieves top-10 candidates                      │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Cross-Encoder Reranking                        │
├─────────────────────────────────────────────────────┤
│  • Fine-tuned relevance scoring                     │
│  • Returns top-3 candidates                         │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Citation Tracking                              │
├─────────────────────────────────────────────────────┤
│  • Source metadata extraction                       │
│  • Chunk reference tracking                         │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      LLM Answer Generation                          │
├─────────────────────────────────────────────────────┤
│  • Context-aware generation (OpenAI/Cohere)        │
│  • Citation injection                               │
└────────────────────┬────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│      Output (Answer + Citations)                    │
└─────────────────────────────────────────────────────┘
```

## 📈 Performance Optimization

1. **Embedding Generation**: Pre-compute and cache embeddings
2. **Index Size**: Monitor FAISS index file size in `data/`
3. **Token Counting**: Use cached token counts when possible
4. **Batch Processing**: Use `add_documents()` with multiple documents
5. **Reranker**: Use faster cross-encoders for high throughput

## 🐛 Troubleshooting

### Out of Memory
- Reduce `max_chunk_size`
- Reduce `top_k_initial` in retrieval
- Use smaller embedding model

### Slow Reranking
- Reduce `top_k_initial` candidates
- Use lighter reranker model
- Batch reranking queries

### Poor Answer Quality
- Increase `max_chunk_size` and `chunk_overlap`
- Adjust BM25/semantic weights
- Use stronger embedding model
- Review and improve system prompts

### Citation Issues
- Enable citation enforcement in config
- Verify chunk metadata has source information
- Check citation format in prompts

## 📚 File Structure

```
production-grade-RAG/
├── config/
│   ├── base_config.yaml          # Main configuration
│   ├── prompts_v1.py             # Versioned prompts
│   └── prompts_v2.py             # (Future versions)
├── src/
│   ├── config.py                 # Configuration manager
│   ├── rag_pipeline.py           # Main pipeline
│   ├── ingestion/
│   │   └── document_ingestor.py  # Document loading
│   ├── chunking/
│   │   └── chunker.py            # Document chunking
│   ├── retrieval/
│   │   ├── vector_db.py          # Vector database
│   │   └── hybrid_retriever.py   # Hybrid retrieval
│   ├── reranking/
│   │   └── reranker.py           # Cross-encoder reranking
│   └── generation/
│       ├── citations.py          # Citation management
│       └── answer_generator.py   # LLM-based generation
├── data/                         # Data storage
├── logs/                         # Log files
├── examples.py                   # Usage examples
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment template
└── README.md                     # This file
```

## 🔄 Pipeline Workflow

1. **Initialization**: Load config and initialize components
2. **Ingestion**: Extract text from PDFs, DOCX, web
3. **Chunking**: Split into 500-800 token chunks with overlap
4. **Indexing**: Build BM25 and semantic search indexes
5. **Retrieval**: Hybrid search (BM25 + semantic)
6. **Reranking**: Cross-encoder relevance scoring
7. **Generation**: LLM generates answer with citations
8. **Output**: Return answer with source citations



## 🙏 Acknowledgments

- Sentence Transformers for embeddings
- FAISS for vector indexing
- rank-bm25 for BM25 implementation
- OpenAI and Cohere for LLM APIs
