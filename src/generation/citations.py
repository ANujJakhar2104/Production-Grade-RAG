"""
Citation tracking and enforcement module
Ensures answers are properly cited with source information
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
import re
import json


@dataclass
class Citation:
    """Represents a single citation"""
    
    source: str
    source_type: str
    chunk_id: int
    page_number: Optional[int] = None
    url: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'source': self.source,
            'source_type': self.source_type,
            'chunk_id': self.chunk_id,
            'page_number': self.page_number,
            'url': self.url,
        }
    
    def to_string(self, format: str = "inline") -> str:
        """
        Convert to string representation
        
        Args:
            format: Citation format (inline, footnote, bibtex)
        
        Returns:
            Formatted citation string
        """
        if format == "inline":
            if self.page_number:
                return f"[{self.source}, p.{self.page_number}]"
            else:
                return f"[{self.source}, chunk {self.chunk_id}]"
        elif format == "footnote":
            if self.url:
                return f"^1 {self.source}: {self.url}"
            else:
                return f"^1 {self.source} (chunk {self.chunk_id})"
        else:
            return f"[{self.source}]"


class CitationTracker:
    """Tracks citations for generated answers"""
    
    def __init__(self):
        self.citations: List[Citation] = []
        self.citation_map: Dict[str, Citation] = {}
    
    def add_citation(self, source: str, source_type: str, chunk_id: int,
                    page_number: Optional[int] = None,
                    url: Optional[str] = None) -> Citation:
        """Add a citation"""
        citation = Citation(source, source_type, chunk_id, page_number, url)
        self.citations.append(citation)
        
        key = f"{source}_{chunk_id}"
        self.citation_map[key] = citation
        
        return citation
    
    def get_citations(self) -> List[Citation]:
        """Get all tracked citations"""
        return self.citations
    
    def get_citations_dict(self) -> List[Dict[str, Any]]:
        """Get citations as list of dicts"""
        return [c.to_dict() for c in self.citations]
    
    def format_citations(self, format: str = "inline") -> str:
        """Format all citations"""
        formatted = []
        for citation in self.citations:
            formatted.append(citation.to_string(format))
        return " ".join(formatted)
    
    def has_citations(self) -> bool:
        """Check if any citations are tracked"""
        return len(self.citations) > 0


class CitationEnforcer:
    """Enforces citation requirements in generated text"""
    
    def __init__(self, enforce: bool = True, min_citations: int = 1):
        """
        Initialize citation enforcer
        
        Args:
            enforce: Whether to enforce citations
            min_citations: Minimum number of citations required
        """
        self.enforce = enforce
        self.min_citations = min_citations
    
    def extract_citations_from_context(self, 
                                      context_chunks: List[Dict[str, Any]]) -> List[Citation]:
        """Extract citation information from context chunks"""
        citations = []
        
        for chunk in context_chunks:
            citation = Citation(
                source=chunk.get('source', 'unknown'),
                source_type=chunk.get('source_type', 'unknown'),
                chunk_id=chunk.get('chunk_id', -1),
                page_number=chunk.get('page_number', None),
                url=chunk.get('url', None),
            )
            citations.append(citation)
        
        return citations
    
    def validate_answer_has_citations(self, answer: str, 
                                     available_citations: List[Citation]) -> Tuple[bool, List[str]]:
        """
        Validate that answer has proper citations
        
        Args:
            answer: Generated answer text
            available_citations: List of available citations
        
        Returns:
            Tuple of (is_valid, list_of_validation_messages)
        """
        messages = []
        
        if not self.enforce:
            messages.append("Citation enforcement disabled")
            return True, messages
        
        # Find citation patterns in text
        citation_pattern = r'\[.*?\]'
        found_citations = re.findall(citation_pattern, answer)
        
        if len(found_citations) < self.min_citations:
            messages.append(
                f"Found {len(found_citations)} citations, "
                f"but minimum {self.min_citations} required"
            )
            return False, messages
        
        messages.append(f"Found {len(found_citations)} valid citations")
        return True, messages
    
    def add_citations_to_answer(self, answer: str, 
                               citations: List[Citation],
                               format: str = "inline") -> str:
        """
        Add citations to answer text
        
        Args:
            answer: Original answer text
            citations: Citations to add
            format: Citation format
        
        Returns:
            Answer with citations added
        """
        if not citations:
            return answer
        
        # Create citation string
        citation_str = "\n\n" + "="*50 + "\n"
        citation_str += "Sources:\n"
        
        for i, citation in enumerate(citations, 1):
            citation_str += f"{i}. {citation.to_string(format)}\n"
        
        return answer + citation_str
    
    def enforce_citations(self, answer: str, 
                         context_chunks: List[Dict[str, Any]]) -> Tuple[str, bool]:
        """
        Enforce citations in answer
        
        Args:
            answer: Generated answer
            context_chunks: Context chunks used for generation
        
        Returns:
            Tuple of (modified_answer_or_error, success_flag)
        """
        # Extract citations from context
        citations = self.extract_citations_from_context(context_chunks)
        
        # Validate
        is_valid, messages = self.validate_answer_has_citations(answer, citations)
        
        if is_valid:
            logger.info(f"Citation validation passed: {messages}")
            # Add formatted citations to answer
            return self.add_citations_to_answer(answer, citations), True
        elif self.enforce:
            error_msg = f"Citation enforcement failed: {'; '.join(messages)}"
            logger.error(error_msg)
            return error_msg, False
        else:
            # Add citations anyway
            return self.add_citations_to_answer(answer, citations), True


class CitationFormatter:
    """Formats citations in various styles"""
    
    @staticmethod
    def format_inline(source: str, chunk_id: int, page: Optional[int] = None) -> str:
        """Format as inline citation [Source, page X]"""
        if page:
            return f"[{source}, p.{page}]"
        return f"[{source}, chunk {chunk_id}]"
    
    @staticmethod
    def format_footnote(source: str, chunk_id: int, page: Optional[int] = None) -> str:
        """Format as footnote^1"""
        return f"^[{source}, chunk {chunk_id}]"
    
    @staticmethod
    def format_mla(source: str, url: Optional[str] = None, access_date: Optional[str] = None) -> str:
        """Format as MLA citation"""
        if url:
            return f"{source}. Web. Accessed {access_date or 'N/A'}."
        return source
    
    @staticmethod
    def format_chicago(source: str, url: Optional[str] = None) -> str:
        """Format as Chicago citation"""
        if url:
            return f"{source}. Accessed from: {url}"
        return source
    
    @staticmethod
    def format_apa(source: str, url: Optional[str] = None) -> str:
        """Format as APA citation"""
        if url:
            return f"{source}. Retrieved from {url}"
        return source


def create_citation_context(chunks: List[Dict[str, Any]]) -> str:
    """Create a context section showing all citations"""
    citation_context = "Sources:\n"
    
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get('source', 'Unknown')
        chunk_id = chunk.get('chunk_id', -1)
        page = chunk.get('page_number', None)
        
        if page:
            citation_context += f"{i}. {source} (Page {page})\n"
        else:
            citation_context += f"{i}. {source} (Chunk {chunk_id})\n"
    
    return citation_context
