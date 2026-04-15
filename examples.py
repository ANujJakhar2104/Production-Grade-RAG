"""
Example usage of RAG pipeline
Demonstrates end-to-end workflow
"""

import sys
import json
from pathlib import Path
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add("logs/rag_example.log", level="DEBUG")

from src.rag_pipeline import RAGPipelineBuilder


def example_basic_usage():
    """Basic usage example"""
    print("\n" + "="*60)
    print("RAG PIPELINE - BASIC EXAMPLE")
    print("="*60 + "\n")
    
    # Initialize pipeline
    print("1. Initializing RAG pipeline...")
    pipeline = RAGPipelineBuilder().build()
    
    # For this example, we'll create sample documents
    print("\n2. Creating sample documents...")
    sample_docs = [
        {
            'id': 0,
            'content': """
            Artificial Intelligence (AI) is revolutionizing multiple industries.
            Machine learning, a subset of AI, enables computers to learn from data
            without explicit programming. Deep learning uses neural networks to
            process complex patterns in data. Natural language processing allows
            computers to understand and generate human language.
            """,
            'source': 'AI_Overview.txt',
            'source_type': 'txt',
        },
        {
            'id': 1,
            'content': """
            Retrieval Augmented Generation (RAG) combines retrieval and generation models.
            RAG systems retrieve relevant documents and use them to augment the generation process.
            This improves answer accuracy and allows for source citations.
            Popular RAG implementations include OpenAI's GPT with retrieval and Google's REALM.
            """,
            'source': 'RAG_Techniques.txt',
            'source_type': 'txt',
        }
    ]
    
    # Chunk documents
    print("3. Chunking documents...")
    for doc in sample_docs:
        chunks = pipeline.chunker.chunk_text(
            doc['content'],
            source=doc['source']
        )
        print(f"   - {doc['source']}: {len(chunks)} chunks")
    
    # For simplicity, we'll demonstrate with mock data
    # In production, use: pipeline.ingest(['file.pdf', 'https://example.com'])
    print("\n4. Simulating chunking and indexing...")
    
    # Add sample chunks
    documents = []
    for doc in sample_docs:
        chunks = pipeline.chunker.chunk_text(
            doc['content'].strip(),
            source=doc['source']
        )
        for chunk in chunks:
            documents.append({
                'content': chunk.content,
                'source': chunk.source,
                'source_type': doc['source_type'],
                'chunk_id': chunk.chunk_id,
                'title': doc['source'],
                'token_count': chunk.token_count,
            })
    
    # Build indexes
    print(f"   - Built indexes for {len(documents)} chunks")
    pipeline.retriever.build_index(documents)
    
    # Query examples
    queries = [
        "What is machine learning?",
        "How does RAG work?",
        "Explain deep learning",
    ]
    
    print("\n5. Running queries...\n")
    
    for query in queries:
        print(f"📝 Query: {query}")
        print("-" * 60)
        
        result = pipeline.query(query, top_k=2)
        
        print(f"\n📌 Answer:")
        print(result['answer'][:500] + "..." if len(result['answer']) > 500 else result['answer'])
        
        print(f"\n📚 Sources ({result['num_sources']}):")
        for source in result['sources']:
            print(f"   - {source['source']} (Chunk {source['chunk_id']}, "
                  f"Score: {source['relevance_score']:.2f})")
        
        print("\n" + "="*60 + "\n")


def example_with_config():
    """Example showing configuration usage"""
    print("\n" + "="*60)
    print("RAG PIPELINE - CONFIGURATION EXAMPLE")
    print("="*60 + "\n")
    
    from src.config import ConfigManager
    
    # Load configuration
    config = ConfigManager("config/base_config.yaml")
    
    print("Configuration loaded:")
    print(f"  - Chunk size: {config.get_config('chunking.min_chunk_size')}-"
          f"{config.get_config('chunking.max_chunk_size')} tokens")
    print(f"  - Chunk overlap: {config.get_config('chunking.chunk_overlap')} tokens")
    print(f"  - Top-k results: {config.get_config('reranking.top_k_final')}")
    print(f"  - BM25 weight: {config.get_config('retrieval.hybrid.bm25_weight')}")
    print(f"  - Semantic weight: {config.get_config('retrieval.hybrid.semantic_weight')}")
    print(f"  - Citation enforcement: {config.get_config('citation.enforce_citations')}")
    
    # Get prompts
    print("\nPrompt templates available:")
    prompts = config.get_all_prompts()
    for prompt_name in prompts.keys():
        print(f"  - {prompt_name}")


def example_advanced_features():
    """Example showing advanced features"""
    print("\n" + "="*60)
    print("RAG PIPELINE - ADVANCED FEATURES")
    print("="*60 + "\n")
    
    from src.generation.citations import CitationTracker, CitationFormatter
    
    # Citation tracking
    print("1. Citation Tracking:")
    tracker = CitationTracker()
    
    tracker.add_citation(
        source="Document1.pdf",
        source_type="pdf",
        chunk_id=5,
        page_number=2,
        url="http://example.com"
    )
    
    citations = tracker.get_citations_dict()
    print(f"   Tracked {len(citations)} citation(s)")
    for citation in citations:
        print(f"   - {citation['source']} (page {citation['page_number']})")
    
    # Citation formatting
    print("\n2. Citation Formatting:")
    citation_inline = CitationFormatter.format_inline("Document1", chunk_id=5, page=2)
    print(f"   Inline: {citation_inline}")
    
    citation_apa = CitationFormatter.format_apa("Document1.pdf", url="http://example.com")
    print(f"   APA: {citation_apa}")


def example_pipeline_info():
    """Show pipeline information"""
    print("\n" + "="*60)
    print("RAG PIPELINE - SYSTEM INFORMATION")
    print("="*60 + "\n")
    
    from src.config import ConfigManager
    
    config_manager = ConfigManager("config/base_config.yaml")
    config = config_manager.get_all_config()
    
    print(f"Pipeline Configuration:")
    print(f"  - Chunking: {config['chunking']['min_chunk_size']}-{config['chunking']['max_chunk_size']} tokens")
    print(f"  - Chunk overlap: {config['chunking']['chunk_overlap']} tokens")
    print(f"  - Embedding model: {config['vector_db']['embedding_model']}")
    
    print(f"\nRetrieval Configuration:")
    retrieval = config['retrieval']['hybrid']
    print(f"  - BM25 weight: {retrieval['bm25_weight']}")
    print(f"  - Semantic weight: {retrieval['semantic_weight']}")
    print(f"  - Top-K initial: {config['retrieval']['top_k_initial']}")
    
    print(f"\nReranking Configuration:")
    print(f"  - Model: {config['reranking']['model_name']}")
    print(f"  - Top-K final: {config['reranking']['top_k_final']}")
    
    print(f"\nGeneration Configuration:")
    print(f"  - Model type: {config['generation']['model_type']}")
    print(f"  - Model name: {config['generation']['model_name']}")
    print(f"  - Temperature: {config['generation']['temperature']}")


if __name__ == "__main__":
    print("\n🚀 RAG PIPELINE EXAMPLES\n")
    
    # Run examples
    example_pipeline_info()
    example_with_config()
    example_advanced_features()
    example_basic_usage()
    
    print("\n✅ Examples completed!\n")
