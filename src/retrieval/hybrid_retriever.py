"""
Hybrid retrieval module combining BM25 and semantic search
"""

from typing import List, Dict, Any, Optional
from loguru import logger
import numpy as np
from rank_bm25 import BM25Okapi
from .vector_db import VectorDatabase


class BM25Retriever:
    """BM25 keyword-based retrieval"""
    
    def __init__(self):
        self.bm25 = None
        self.documents = []
        self.doc_ids = []
    
    def build_index(self, documents: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index
        
        Args:
            documents: List of dicts with 'content' field
        """
        self.documents = documents
        self.doc_ids = list(range(len(documents)))
        
        # Tokenize documents
        corpus = []
        for doc in documents:
            text = doc.get('content', '')
            tokens = text.lower().split()
            corpus.append(tokens)
        
        # Build BM25 index
        self.bm25 = BM25Okapi(corpus)
        logger.info(f"Built BM25 index with {len(documents)} documents")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search using BM25
        
        Args:
            query: Query string
            top_k: Number of results
        
        Returns:
            List of results with score and metadata
        """
        if not self.bm25:
            logger.warning("BM25 index not built, returning empty results")
            return []
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    'id': idx,
                    'score': float(scores[idx]),
                    'content': self.documents[idx].get('content', ''),
                    'metadata': self.documents[idx],
                    'source': self.documents[idx].get('source', 'unknown'),
                    'chunk_id': self.documents[idx].get('chunk_id', -1),
                })
        
        return results


class HybridRetriever:
    """Combines BM25 and semantic search for hybrid retrieval"""
    
    def __init__(self, 
                 bm25_weight: float = 0.4,
                 semantic_weight: float = 0.6,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 device: str = "cpu"):
        """
        Initialize hybrid retriever
        
        Args:
            bm25_weight: Weight for BM25 scores (0-1)
            semantic_weight: Weight for semantic scores (0-1)
            embedding_model: Name of embedding model
            device: Computation device
        """
        assert abs(bm25_weight + semantic_weight - 1.0) < 0.01, \
            "Weights must sum to 1.0"
        
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        
        self.bm25_retriever = BM25Retriever()
        self.semantic_retriever = VectorDatabase(
            embedding_model_name=embedding_model,
            device=device
        )
        
        logger.info(f"Initialized HybridRetriever: BM25={bm25_weight}, Semantic={semantic_weight}")
    
    def build_index(self, documents: List[Dict[str, Any]]) -> None:
        """
        Build both BM25 and semantic indexes
        
        Args:
            documents: List of dicts with 'content' field and optional metadata
        """
        # Build BM25 index
        self.bm25_retriever.build_index(documents)
        
        # Build semantic index
        self.semantic_retriever.add_documents(documents)
        
        logger.info(f"Built hybrid indexes for {len(documents)} documents")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Hybrid search combining BM25 and semantic scores
        
        Args:
            query: Query string
            top_k: Number of results to return
        
        Returns:
            List of merged and scored results
        """
        # Get results from both retrievers
        bm25_results = self.bm25_retriever.search(query, top_k=top_k * 2)
        semantic_results = self.semantic_retriever.search(query, top_k=top_k * 2)
        
        # Normalize scores to [0, 1]
        bm25_max_score = max([r['score'] for r in bm25_results], default=1.0)
        if bm25_max_score > 0:
            for r in bm25_results:
                r['bm25_score'] = r['score'] / bm25_max_score
        
        semantic_max_score = max([r['similarity'] for r in semantic_results], default=1.0)
        if semantic_max_score > 0:
            for r in semantic_results:
                r['semantic_score'] = r['similarity'] / semantic_max_score
        
        # Merge results by document ID
        merged = {}
        
        for result in bm25_results:
            doc_id = result['id']
            if doc_id not in merged:
                merged[doc_id] = result.copy()
                merged[doc_id]['bm25_score'] = result.get('bm25_score', 0.0)
                merged[doc_id]['semantic_score'] = 0.0
        
        for result in semantic_results:
            doc_id = result['id']
            if doc_id not in merged:
                merged[doc_id] = result.copy()
                merged[doc_id]['semantic_score'] = result.get('semantic_score', 0.0)
                merged[doc_id]['bm25_score'] = 0.0
            else:
                merged[doc_id]['semantic_score'] = result.get('semantic_score', 0.0)
        
        # Calculate hybrid score
        for doc_id in merged:
            bm25_score = merged[doc_id].get('bm25_score', 0.0)
            semantic_score = merged[doc_id].get('semantic_score', 0.0)
            hybrid_score = (self.bm25_weight * bm25_score + 
                           self.semantic_weight * semantic_score)
            merged[doc_id]['hybrid_score'] = hybrid_score
        
        # Sort by hybrid score
        results = sorted(merged.values(), key=lambda x: x['hybrid_score'], reverse=True)
        results = results[:top_k]
        
        # Remove intermediate scores from output
        for result in results:
            result.pop('bm25_score', None)
            result.pop('semantic_score', None)
            result.pop('score', None)
            result.pop('similarity', None)
        
        logger.debug(f"Hybrid search returned {len(results)} results")
        return results
    
    def get_retrieval_info(self) -> Dict[str, Any]:
        """Get information about the retriever"""
        return {
            'bm25_weight': self.bm25_weight,
            'semantic_weight': self.semantic_weight,
            'bm25_docs': len(self.bm25_retriever.documents),
            'semantic_vectors': self.semantic_retriever.get_size(),
        }
