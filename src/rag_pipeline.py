"""
Main RAG Pipeline
Orchestrates all components for end-to-end retrieval and generation
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from loguru import logger
import json

from src.config import ConfigManager, get_config_manager
from src.ingestion.document_ingestor import ingest_document, DocumentMetadata
from src.chunking.chunker import DocumentChunker, Chunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.reranker import RerankerFactory
from src.generation.answer_generator import AnswerGenerator, ProviderFactory
from src.generation.citations import CitationFormatter


class RAGPipeline:
    """Complete RAG pipeline"""
    
    def __init__(self, config_path: str = "config/base_config.yaml"):
        """
        Initialize RAG pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.get_all_config()
        
        # Initialize components
        self._initialize_components()
        
        logger.info("Initialized RAG pipeline")
    
    def _initialize_components(self) -> None:
        """Initialize all pipeline components"""
        
        # Chunker
        chunking_config = self.config.get('chunking', {})
        self.chunker = DocumentChunker(
            min_chunk_size=chunking_config.get('min_chunk_size', 500),
            max_chunk_size=chunking_config.get('max_chunk_size', 800),
            chunk_overlap=chunking_config.get('chunk_overlap', 100),
        )
        
        # Retriever
        retrieval_config = self.config.get('retrieval', {})
        hybrid_config = retrieval_config.get('hybrid', {})
        
        self.retriever = HybridRetriever(
            bm25_weight=hybrid_config.get('bm25_weight', 0.4),
            semantic_weight=hybrid_config.get('semantic_weight', 0.6),
        )
        
        # Reranker
        reranking_config = self.config.get('reranking', {})
        reranker_type = reranking_config.get('model_type', 'cross-encoder')
        
        self.reranker = RerankerFactory.create_reranker(
            reranker_type=reranker_type,
            model_name=reranking_config.get('model_name', 'ms-marco-MiniLM-L-12-v2')
        )
        
        # Answer Generator
        generation_config = self.config.get('generation', {})
        llm_provider = ProviderFactory.create_provider(
            provider_type=generation_config.get('model_type', 'mock'),
            model=generation_config.get('model_name', 'gpt2'),
            device='cuda'  # Use GPU
        )
        
        system_prompt = self.config_manager.get_prompt('system_prompt')
        
        self.answer_generator = AnswerGenerator(
            llm_provider=llm_provider,
            system_prompt=system_prompt,
            enforce_citations=self.config.get('citation', {}).get('enforce_citations', True)
        )
        
        # Document storage
        self.documents = []
        self.chunks = []
    
    def ingest_documents(self, sources: List[str]) -> None:
        """
        Ingest documents from files or URLs
        
        Args:
            sources: List of file paths or URLs
        """
        logger.info(f"Ingesting {len(sources)} documents")
        
        for source in sources:
            try:
                text_chunks, metadata = ingest_document(source)
                self.documents.append({
                    'source': metadata.source,
                    'title': metadata.title,
                    'text': ' '.join(text_chunks),
                    'metadata': metadata.to_dict(),
                })
                logger.info(f"Successfully ingested: {source}")
            except Exception as e:
                logger.error(f"Error ingesting {source}: {e}")
                continue
        
        logger.info(f"Ingested {len(self.documents)} documents total")
    
    def chunk_documents(self) -> None:
        """Chunk all ingested documents"""
        logger.info(f"Chunking {len(self.documents)} documents")
        
        self.chunks = []
        for doc in self.documents:
            chunks = self.chunker.chunk_text(
                text=doc['text'],
                source=doc['source']
            )
            
            # Add to chunks list
            for chunk in chunks:
                chunk.metadata.update({
                    'title': doc['title'],
                    'source_type': doc['metadata'].get('source_type', 'unknown'),
                    'url': doc['metadata'].get('url', None),
                })
                self.chunks.append(chunk)
        
        logger.info(f"Created {len(self.chunks)} chunks total")
    
    def build_indexes(self) -> None:
        """Build retrieval indexes"""
        logger.info("Building retrieval indexes")
        
        # Convert chunks to document dicts for retriever
        documents = []
        for chunk in self.chunks:
            documents.append({
                'content': chunk.content,
                'source': chunk.source,
                'source_type': chunk.metadata.get('source_type', 'unknown'),
                'chunk_id': chunk.chunk_id,
                'title': chunk.metadata.get('title', chunk.source),
                'url': chunk.metadata.get('url', None),
                'token_count': chunk.token_count,
            })
        
        # Build hybrid retriever index
        self.retriever.build_index(documents)
        logger.info("Built retrieval indexes")
    
    def query(self, query: str, top_k: int = 3, 
             return_context: bool = False) -> Dict[str, Any]:
        """
        Execute complete RAG pipeline for a query
        
        Args:
            query: User query
            top_k: Number of chunks to return after reranking
            return_context: Whether to return retrieved context
        
        Returns:
            Dict with 'answer', 'sources', and optionally 'context'
        """
        logger.info(f"Processing query: {query}")
        
        # Retrieve
        logger.debug("Stage 1: Retrieval")
        retrieved = self.retriever.search(query, top_k=top_k * 2)
        logger.info(f"Retrieved {len(retrieved)} candidates")
        
        # Rerank
        logger.debug("Stage 2: Reranking")
        reranked = self.reranker.rerank(query, retrieved, top_k=top_k)
        logger.info(f"Reranked to {len(reranked)} documents")
        
        # Generate
        logger.debug("Stage 3: Answer Generation")
        answer, context_chunks = self.answer_generator.generate_answer(
            query=query,
            context_chunks=reranked,
            generation_prompt_template=self.config_manager.get_prompt('answer_generation_prompt')
        )
        
        # Format sources
        sources = []
        for chunk in reranked:
            sources.append({
                'source': chunk.get('source', 'Unknown'),
                'title': chunk.get('metadata', {}).get('title', chunk.get('source')),
                'chunk_id': chunk.get('chunk_id', -1),
                'url': chunk.get('metadata', {}).get('url', None),
                'relevance_score': chunk.get('hybrid_score', 0.0),
                'reranker_score': chunk.get('reranker_score', 0.0),
            })
        
        result = {
            'query': query,
            'answer': answer,
            'sources': sources,
            'num_sources': len(sources),
        }
        
        if return_context:
            result['context'] = reranked
        
        logger.info(f"Query completed. Generated answer with {len(sources)} sources")
        
        return result
    
    def save_state(self, output_dir: str) -> None:
        """Save pipeline state"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        self.config_manager.save_config(output_dir / "config.yaml")
        
        # Save chunks metadata
        chunks_meta = []
        for chunk in self.chunks:
            chunks_meta.append({
                'chunk_id': chunk.chunk_id,
                'source': chunk.source,
                'token_count': chunk.token_count,
                'metadata': chunk.metadata,
            })
        
        with open(output_dir / "chunks_metadata.json", 'w') as f:
            json.dump(chunks_meta, f, indent=2)
        
        logger.info(f"Saved pipeline state to {output_dir}")
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about pipeline"""
        return {
            'documents': len(self.documents),
            'chunks': len(self.chunks),
            'retriever_config': self.retriever.get_retrieval_info(),
            'config_version': getattr(self.config_manager, 'prompt_version', 'unknown'),
        }


class RAGPipelineBuilder:
    """Builder pattern for RAG pipeline"""
    
    def __init__(self, config_path: str = "config/base_config.yaml"):
        self.config_path = config_path
        self.pipeline = RAGPipeline(config_path)
    
    def ingest(self, sources: List[str]) -> 'RAGPipelineBuilder':
        """Add documents"""
        self.pipeline.ingest_documents(sources)
        return self
    
    def chunk(self) -> 'RAGPipelineBuilder':
        """Chunk documents"""
        self.pipeline.chunk_documents()
        return self
    
    def build_indexes(self) -> 'RAGPipelineBuilder':
        """Build indexes"""
        self.pipeline.build_indexes()
        return self
    
    def build(self) -> RAGPipeline:
        """Return built pipeline"""
        return self.pipeline
    
    def query(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Execute query"""
        return self.pipeline.query(query, top_k)
