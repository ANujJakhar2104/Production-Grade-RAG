"""
Vector database module for storing and retrieving embeddings
Supports FAISS for local storage and Redis for distributed setups
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from pathlib import Path
from loguru import logger
from sentence_transformers import SentenceTransformer
import json


class EmbeddingModel:
    """Wrapper for embedding models"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Initialize embedding model
        
        Args:
            model_name: HuggingFace model name
            device: Computation device (cpu, cuda)
        """
        logger.info(f"Loading embedding model: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for texts
        
        Args:
            texts: List of text strings
        
        Returns:
            Numpy array of embeddings (N, embedding_dim)
        """
        logger.debug(f"Generating embeddings for {len(texts)} texts")
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for single text"""
        return self.model.encode(text, convert_to_numpy=True)


class VectorStore(ABC):
    """Abstract base class for vector stores"""
    
    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> List[int]:
        """Add vectors to store"""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[int, float, Dict]]:
        """
        Search for similar vectors
        
        Returns:
            List of (id, score, metadata) tuples
        """
        pass
    
    @abstractmethod
    def get_vector(self, idx: int) -> Optional[np.ndarray]:
        """Retrieve vector by ID"""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save store to disk"""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load store from disk"""
        pass


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store for local storage"""
    
    def __init__(self, embedding_dim: int, index_type: str = "flat"):
        """
        Initialize FAISS vector store
        
        Args:
            embedding_dim: Dimension of embeddings
            index_type: Type of FAISS index (flat, ivf, hnsw)
        """
        import faiss
        
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        
        # Create FAISS index
        if index_type.lower() == "flat":
            self.index = faiss.IndexFlatL2(embedding_dim)
        elif index_type.lower() == "ivf":
            quantizer = faiss.IndexFlatL2(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, 100)
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        self.metadata_store = {}
        self.id_counter = 0
        logger.info(f"Initialized FAISS vector store with index type: {index_type}")
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> List[int]:
        """
        Add vectors to FAISS index
        
        Args:
            vectors: Numpy array of shape (N, embedding_dim)
            metadata: List of metadata dicts
        
        Returns:
            List of vector IDs
        """
        if vectors.shape[1] != self.embedding_dim:
            raise ValueError(f"Vector dimension {vectors.shape[1]} != {self.embedding_dim}")
        
        # Ensure vectors are float32 for FAISS
        vectors = vectors.astype(np.float32)
        
        ids = list(range(self.id_counter, self.id_counter + len(vectors)))
        
        # Add to index
        self.index.add(vectors)
        
        # Store metadata
        for idx, meta in zip(ids, metadata):
            self.metadata_store[idx] = meta
        
        self.id_counter += len(vectors)
        logger.info(f"Added {len(vectors)} vectors to store")
        
        return ids
    
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[int, float, Dict]]:
        """
        Search for similar vectors
        
        Args:
            query_vector: Query vector (1, embedding_dim)
            top_k: Number of results to return
        
        Returns:
            List of (id, score, metadata) tuples
        """
        query_vector = query_vector.reshape(1, -1).astype(np.float32)
        
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx >= 0:  # Valid result
                metadata = self.metadata_store.get(int(idx), {})
                # Convert L2 distance to similarity score
                similarity = 1.0 / (1.0 + distance)
                results.append((int(idx), float(similarity), metadata))
        
        return results
    
    def get_vector(self, idx: int) -> Optional[np.ndarray]:
        """Get vector by ID"""
        if idx < 0 or idx >= self.index.ntotal:
            return None
        return self.index.reconstruct(idx)
    
    def save(self, path: str) -> None:
        """Save index and metadata to disk"""
        import faiss
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(Path(path) / "faiss_index.bin"))
        
        # Save metadata
        with open(Path(path) / "metadata.json", 'w') as f:
            # Convert numpy types to Python types
            meta_copy = {}
            for k, v in self.metadata_store.items():
                meta_copy[str(k)] = v
            json.dump(meta_copy, f, indent=2)
        
        logger.info(f"Saved vector store to {path}")
    
    def load(self, path: str) -> None:
        """Load index and metadata from disk"""
        import faiss
        
        path = Path(path)
        
        # Load FAISS index
        self.index = faiss.read_index(str(path / "faiss_index.bin"))
        
        # Load metadata
        with open(path / "metadata.json", 'r') as f:
            meta_dict = json.load(f)
            self.metadata_store = {int(k): v for k, v in meta_dict.items()}
        
        logger.info(f"Loaded vector store from {path}")


class VectorDatabase:
    """High-level interface to vector database"""
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2", 
                 device: str = "cpu",
                 index_type: str = "flat",
                 store_path: Optional[str] = None):
        """
        Initialize vector database
        
        Args:
            embedding_model_name: Name of embedding model
            device: Computation device
            index_type: Type of index
            store_path: Path to persist store
        """
        self.embedding_model = EmbeddingModel(embedding_model_name, device)
        self.store = FAISSVectorStore(
            self.embedding_model.embedding_dim,
            index_type
        )
        self.store_path = store_path
        
        # Try to load existing store
        if store_path and Path(store_path).exists():
            self.store.load(store_path)
            logger.info(f"Loaded existing vector store from {store_path}")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """
        Add documents to vector database
        
        Args:
            documents: List of dicts with 'content' and optional metadata fields
        
        Returns:
            List of document IDs
        """
        texts = [doc.get('content', '') for doc in documents]
        
        # Generate embeddings
        embeddings = self.embedding_model.embed_texts(texts)
        
        # Prepare metadata
        metadata = []
        for i, doc in enumerate(documents):
            meta = doc.copy()
            meta['embedding_id'] = i
            metadata.append(meta)
        
        # Store in vector database
        ids = self.store.add_vectors(embeddings, metadata)
        
        # Persist if path specified
        if self.store_path:
            self.store.save(self.store_path)
        
        return ids
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query: Query string
            top_k: Number of results
        
        Returns:
            List of result dicts with content, metadata, and score
        """
        # Generate query embedding
        query_embedding = self.embedding_model.embed_text(query)
        
        # Search vector store
        results = self.store.search(query_embedding, top_k)
        
        # Format results
        formatted_results = []
        for idx, similarity, metadata in results:
            formatted_results.append({
                'id': idx,
                'similarity': similarity,
                'content': metadata.get('content', ''),
                'metadata': metadata,
                'source': metadata.get('source', 'unknown'),
                'chunk_id': metadata.get('chunk_id', -1),
            })
        
        return formatted_results
    
    def save(self) -> None:
        """Save database to disk"""
        if self.store_path:
            self.store.save(self.store_path)
            logger.info(f"Saved vector database")
    
    def get_size(self) -> int:
        """Get number of vectors in store"""
        return self.store.index.ntotal
