"""
Reranking module using cross-encoders
Reranks retrieved documents for better relevance
"""

from typing import List, Dict, Any, Optional
from loguru import logger
import numpy as np
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Reranks documents using cross-encoder model"""
    
    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2", device: str = "cpu"):
        """
        Initialize cross-encoder reranker
        
        Args:
            model_name: HuggingFace cross-encoder model name
            device: Computation device (cpu, cuda)
        """
        logger.info(f"Loading cross-encoder model: {model_name} on {device}")
        self.model = CrossEncoder(model_name, device=device)
        self.model_name = model_name
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Rerank documents for query
        
        Args:
            query: Query string
            documents: List of document dicts with 'content' field
            top_k: Number of top documents to return
        
        Returns:
            Reranked documents with reranker_score
        """
        if not documents:
            return []
        
        # Prepare query-document pairs
        pairs = []
        contents = []
        for doc in documents:
            content = doc.get('content', '')[:512]  # Limit content length
            pairs.append([query, content])
            contents.append(content)
        
        # Get reranking scores
        scores = self.model.predict(pairs)
        
        # Add scores to documents
        ranked_docs = []
        for i, doc in enumerate(documents):
            doc_copy = doc.copy()
            doc_copy['reranker_score'] = float(scores[i])
            ranked_docs.append(doc_copy)
        
        # Sort by score
        ranked_docs.sort(key=lambda x: x['reranker_score'], reverse=True)
        
        logger.debug(f"Reranked {len(documents)} documents using cross-encoder")
        
        return ranked_docs[:top_k]


class CohereReranker:
    """Reranks documents using Cohere API"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "rerank-english-v2.0"):
        """
        Initialize Cohere reranker
        
        Args:
            api_key: Cohere API key
            model: Cohere reranking model
        """
        import cohere
        
        self.api_key = api_key or None
        self.model_name = model
        
        if not self.api_key:
            logger.warning("Cohere API key not provided, some features may not work")
        
        self.client = cohere.Client(api_key=self.api_key) if self.api_key else None
        logger.info(f"Initialized Cohere reranker with model: {model}")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Rerank documents using Cohere API
        
        Args:
            query: Query string
            documents: List of document dicts with 'content' field
            top_k: Number of top documents to return
        
        Returns:
            Reranked documents with reranker_score
        """
        if not self.client:
            logger.warning("Cohere client not initialized, returning original order")
            return documents[:top_k]
        
        if not documents:
            return []
        
        try:
            # Prepare documents for Cohere
            doc_texts = [doc.get('content', '')[:500] for doc in documents]
            
            # Call Cohere rerank API
            response = self.client.rerank(
                query=query,
                documents=doc_texts,
                model=self.model_name,
                top_k=top_k
            )
            
            # Map back to original documents
            ranked_docs = []
            for result in response.results:
                original_idx = result.index
                doc = documents[original_idx].copy()
                doc['reranker_score'] = float(result.relevance_score)
                ranked_docs.append(doc)
            
            logger.debug(f"Reranked {len(documents)} documents using Cohere")
            
            return ranked_docs
        
        except Exception as e:
            logger.error(f"Cohere reranking failed: {e}")
            return documents[:top_k]


class RerankerFactory:
    """Factory for creating rerankers"""
    
    @staticmethod
    def create_cross_encoder_reranker(model_name: str = "ms-marco-MiniLM-L-12-v2",
                                     device: str = "cpu") -> CrossEncoderReranker:
        """Create cross-encoder reranker"""
        return CrossEncoderReranker(model_name, device)
    
    @staticmethod
    def create_cohere_reranker(api_key: Optional[str] = None,
                              model: str = "rerank-english-v2.0") -> CohereReranker:
        """Create Cohere reranker"""
        return CohereReranker(api_key, model)
    
    @staticmethod
    def create_reranker(reranker_type: str = "cross-encoder",
                       **kwargs) -> Any:
        """
        Factory method to create appropriate reranker
        
        Args:
            reranker_type: Type of reranker (cross-encoder, cohere)
            **kwargs: Additional arguments for reranker
        
        Returns:
            Reranker instance
        """
        if reranker_type.lower() == "cross-encoder":
            return RerankerFactory.create_cross_encoder_reranker(**kwargs)
        elif reranker_type.lower() == "cohere":
            return RerankerFactory.create_cohere_reranker(**kwargs)
        else:
            raise ValueError(f"Unknown reranker type: {reranker_type}")


class DefaultReranker:
    """Default no-op reranker that returns documents as-is"""
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k documents without reranking"""
        logger.debug(f"Using identity reranker (no reranking)")
        for doc in documents:
            doc['reranker_score'] = 1.0
        return documents[:top_k]
