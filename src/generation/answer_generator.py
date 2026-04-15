"""
Answer generation module
Generates answers using LLMs with proper citations
"""

from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
from loguru import logger
from .citations import CitationEnforcer, create_citation_context


class LLMProvider(ABC):
    """Abstract base class for LLM providers"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text"""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT models"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4-turbo-preview"):
        """
        Initialize OpenAI provider
        
        Args:
            api_key: OpenAI API key
            model: Model name (gpt-4, gpt-4-turbo-preview, gpt-3.5-turbo)
        """
        import os
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError("OpenAI API key not provided")
        
        try:
            import openai
            openai.api_key = self.api_key
            self.client = openai
        except ImportError:
            raise ImportError("openai package not installed")
        
        logger.info(f"Initialized OpenAI provider with model: {model}")
    
    def generate(self, prompt: str, 
                temperature: float = 0.7, 
                max_tokens: int = 1024,
                **kwargs) -> str:
        """Generate text using OpenAI API"""
        try:
            import openai
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            logger.error(f"Error generating text with OpenAI: {e}")
            raise


class CohereProvider(LLMProvider):
    """Cohere models"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "command-light"):
        """
        Initialize Cohere provider
        
        Args:
            api_key: Cohere API key
            model: Model name
        """
        import os
        
        self.api_key = api_key or os.getenv("COHERE_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError("Cohere API key not provided")
        
        try:
            import cohere
            self.client = cohere.Client(api_key=self.api_key)
        except ImportError:
            raise ImportError("cohere package not installed")
        
        logger.info(f"Initialized Cohere provider with model: {model}")
    
    def generate(self, prompt: str,
                temperature: float = 0.7,
                max_tokens: int = 1024,
                **kwargs) -> str:
        """Generate text using Cohere API"""
        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            return response.generations[0].text.strip()
        
        except Exception as e:
            logger.error(f"Error generating text with Cohere: {e}")
            raise


class HuggingFaceProvider(LLMProvider):
    """Hugging Face models (local inference)"""
    
    def __init__(self, model: str = "gpt2", device: str = "cpu"):
        """
        Initialize Hugging Face provider
        
        Args:
            model: Model name from Hugging Face Hub
            device: Computation device (cpu, cuda, mps)
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            self.torch = torch
            self.pipeline_fn = pipeline
            self.AutoModelForCausalLM = AutoModelForCausalLM
            self.AutoTokenizer = AutoTokenizer
        except ImportError:
            raise ImportError("transformers or torch package not installed")
        
        logger.info(f"Loading Hugging Face model: {model} on {device}")
        
        # Check GPU availability
        if device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA not available, falling back to CPU")
                device = "cpu"
            else:
                logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
                logger.info(f"GPU VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")
        
        self.model_name = model
        self.device = device
        
        # Load tokenizer
        self.tokenizer = self.AutoTokenizer.from_pretrained(model)
        
        # Load model with optimization for low VRAM
        if device == "cuda":
            try:
                # Try 8-bit quantization for memory efficiency on small GPUs
                self.model = self.AutoModelForCausalLM.from_pretrained(
                    model,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    load_in_8bit=True  # 8-bit quantization
                )
                logger.info("Loaded model with 8-bit quantization")
            except Exception as e:
                logger.warning(f"8-bit quantization failed: {e}, trying standard load...")
                self.model = self.AutoModelForCausalLM.from_pretrained(
                    model,
                    device_map="auto",
                    torch_dtype=torch.float16
                )
        else:
            self.model = self.AutoModelForCausalLM.from_pretrained(model)
            self.model = self.model.to(device)
        
        # Create pipeline
        self.pipe = self.pipeline_fn(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if device == "cuda" else -1
        )
        
        logger.info(f"Hugging Face model loaded successfully on {device}")
    
    def generate(self, prompt: str,
                temperature: float = 0.7,
                max_tokens: int = 256,
                **kwargs) -> str:
        """Generate text using Hugging Face model"""
        try:
            outputs = self.pipe(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                **kwargs
            )
            
            generated_text = outputs[0]["generated_text"]
            # Remove the prompt from output
            answer = generated_text[len(prompt):].strip()
            return answer if answer else "Unable to generate response."
        
        except Exception as e:
            logger.error(f"Error generating text with Hugging Face: {e}")
            raise


class MockProvider(LLMProvider):
    """Mock provider for testing"""
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Return mock response"""
        return "Mock response: This is a test answer based on the provided context."


class ProviderFactory:
    """Factory for creating LLM providers"""
    
    @staticmethod
    def create_provider(provider_type: str = "openai", **kwargs) -> LLMProvider:
        """
        Create LLM provider
        
        Args:
            provider_type: Type of provider (openai, cohere, huggingface, mock)
            **kwargs: Additional arguments
        
        Returns:
            LLMProvider instance
        """
        if provider_type.lower() == "openai":
            return OpenAIProvider(**kwargs)
        elif provider_type.lower() == "cohere":
            return CohereProvider(**kwargs)
        elif provider_type.lower() == "huggingface":
            return HuggingFaceProvider(**kwargs)
        elif provider_type.lower() == "mock":
            return MockProvider()
        else:
            raise ValueError(f"Unknown provider type: {provider_type}")


class AnswerGenerator:
    """Generates answers with citations"""
    
    def __init__(self, 
                 llm_provider: Optional[LLMProvider] = None,
                 system_prompt: Optional[str] = None,
                 enforce_citations: bool = True):
        """
        Initialize answer generator
        
        Args:
            llm_provider: LLM provider instance
            system_prompt: Custom system prompt
            enforce_citations: Whether to enforce citations
        """
        self.llm_provider = llm_provider or ProviderFactory.create_provider("mock")
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant specialized in answering questions "
            "based on provided documents. Always cite your sources."
        )
        self.citation_enforcer = CitationEnforcer(enforce=enforce_citations)
    
    def generate_answer(self, query: str, 
                       context_chunks: List[Dict[str, Any]],
                       generation_prompt_template: Optional[str] = None,
                       **kwargs) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Generate answer with citations
        
        Args:
            query: User query
            context_chunks: Retrieved context chunks
            generation_prompt_template: Custom prompt template
            **kwargs: Additional arguments for LLM
        
        Returns:
            Tuple of (answer_text, citations)
        """
        # Build context section
        context_text = "\n---\n".join([
            f"**Source: {chunk.get('source', 'Unknown')} (Chunk {chunk.get('chunk_id', -1)})**\n"
            f"{chunk.get('content', '')}"
            for chunk in context_chunks
        ])
        
        # Build generation prompt
        if generation_prompt_template:
            prompt = generation_prompt_template.format(
                context=context_text,
                question=query
            )
        else:
            prompt = f"""Based on the following context from documents, answer the user's question.
You MUST cite your sources by including [Source: <document_name>, Chunk: <chunk_id>] after each fact.

Context:
{context_text}

Question: {query}

Answer:"""
        
        # Generate answer
        logger.info(f"Generating answer for query: {query}")
        
        try:
            answer = self.llm_provider.generate(prompt, **kwargs)
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            answer = "I was unable to generate an answer due to an error."
        
        # Extract and track citations
        citations = []
        for chunk in context_chunks:
            citations.append({
                'source': chunk.get('source', 'Unknown'),
                'source_type': chunk.get('source_type', 'unknown'),
                'chunk_id': chunk.get('chunk_id', -1),
                'page_number': chunk.get('page_number', None),
                'url': chunk.get('url', None),
            })
        
        # Add formatted citations to answer
        answer_with_citations = self._add_citations_to_answer(answer, citations)
        
        return answer_with_citations, citations
    
    def _add_citations_to_answer(self, answer: str, citations: List[Dict[str, Any]]) -> str:
        """Add citation section to answer"""
        citation_section = "\n\n" + "="*60 + "\n"
        citation_section += "📚 **Sources:**\n"
        
        for i, citation in enumerate(citations, 1):
            source = citation.get('source', 'Unknown')
            chunk_id = citation.get('chunk_id', -1)
            url = citation.get('url', None)
            
            if url:
                citation_section += f"{i}. [{source}]({url}) - Chunk {chunk_id}\n"
            else:
                citation_section += f"{i}. {source} - Chunk {chunk_id}\n"
        
        return answer + citation_section
    
    def generate_with_retrieval(self, query: str,
                               retriever: Any,  # HybridRetriever
                               top_k: int = 3,
                               **kwargs) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Generate answer using retriever
        
        Args:
            query: User query
            retriever: Hybrid retriever instance
            top_k: Number of chunks to retrieve
            **kwargs: Additional arguments
        
        Returns:
            Tuple of (answer, context_chunks)
        """
        # Retrieve context
        context_chunks = retriever.search(query, top_k=top_k)
        
        logger.info(f"Retrieved {len(context_chunks)} chunks for query")
        
        # Generate answer
        answer, citations = self.generate_answer(query, context_chunks, **kwargs)
        
        return answer, context_chunks
