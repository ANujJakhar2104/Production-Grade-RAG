"""
Document ingestion module
Handles extraction from PDF, DOCX, TXT, and web pages
"""

import io
from pathlib import Path
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from loguru import logger
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from docx import Document


class DocumentMetadata:
    """Metadata for ingested documents"""
    
    def __init__(self, source: str, source_type: str, 
                 title: Optional[str] = None, url: Optional[str] = None):
        self.source = source
        self.source_type = source_type  # pdf, docx, web, txt
        self.title = title or source
        self.url = url
        self.processing_timestamp = None
        self.num_pages = None
        self.num_words = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage"""
        return {
            'source': self.source,
            'source_type': self.source_type,
            'title': self.title,
            'url': self.url,
            'processing_timestamp': self.processing_timestamp,
            'num_pages': self.num_pages,
            'num_words': self.num_words,
        }


class DocumentIngestor(ABC):
    """Base class for document ingestion"""
    
    @abstractmethod
    def ingest(self, source: Any) -> tuple[List[str], DocumentMetadata]:
        """
        Ingest document and return list of text chunks and metadata
        
        Returns:
            Tuple of (text_chunks, metadata)
        """
        pass


class PDFIngestor(DocumentIngestor):
    """PDF document ingestion"""
    
    def ingest(self, source: str) -> tuple[List[str], DocumentMetadata]:
        """Extract text from PDF file"""
        logger.info(f"Ingesting PDF: {source}")
        
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {source}")
        
        try:
            with open(file_path, 'rb') as f:
                reader = PdfReader(f)
                num_pages = len(reader.pages)
                text_chunks = []
                
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text:
                        # Add page metadata to text
                        text_with_metadata = f"[Page {page_num + 1}]\n{text}"
                        text_chunks.append(text_with_metadata)
                
                metadata = DocumentMetadata(
                    source=str(file_path),
                    source_type='pdf',
                    title=file_path.stem,
                )
                metadata.num_pages = num_pages
                metadata.num_words = sum(len(chunk.split()) for chunk in text_chunks)
                
                logger.info(f"Extracted {num_pages} pages from {source}")
                return text_chunks, metadata
        
        except Exception as e:
            logger.error(f"Error ingesting PDF {source}: {e}")
            raise


class DOCXIngestor(DocumentIngestor):
    """DOCX document ingestion"""
    
    def ingest(self, source: str) -> tuple[List[str], DocumentMetadata]:
        """Extract text from DOCX file"""
        logger.info(f"Ingesting DOCX: {source}")
        
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {source}")
        
        try:
            doc = Document(file_path)
            text_chunks = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    text_chunks.append(para.text)
            
            # Process tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = ' | '.join(cell.text for cell in row.cells)
                    if row_text.strip():
                        text_chunks.append(row_text)
            
            metadata = DocumentMetadata(
                source=str(file_path),
                source_type='docx',
                title=file_path.stem,
            )
            metadata.num_pages = len(doc.paragraphs)
            metadata.num_words = sum(len(chunk.split()) for chunk in text_chunks)
            
            logger.info(f"Extracted {len(text_chunks)} paragraphs from {source}")
            return text_chunks, metadata
        
        except Exception as e:
            logger.error(f"Error ingesting DOCX {source}: {e}")
            raise


class TXTIngestor(DocumentIngestor):
    """Plain text file ingestion"""
    
    def ingest(self, source: str) -> tuple[List[str], DocumentMetadata]:
        """Extract text from TXT file"""
        logger.info(f"Ingesting TXT: {source}")
        
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"TXT file not found: {source}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split by paragraphs or double newlines
            chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]
            
            metadata = DocumentMetadata(
                source=str(file_path),
                source_type='txt',
                title=file_path.stem,
            )
            metadata.num_words = len(content.split())
            
            logger.info(f"Extracted {len(chunks)} sections from {source}")
            return chunks, metadata
        
        except Exception as e:
            logger.error(f"Error ingesting TXT {source}: {e}")
            raise


class WebIngestor(DocumentIngestor):
    """Web page ingestion"""
    
    def __init__(self, user_agent: str = None):
        self.user_agent = user_agent or (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        )
    
    def ingest(self, source: str) -> tuple[List[str], DocumentMetadata]:
        """Extract text from web page"""
        logger.info(f"Ingesting web page: {source}")
        
        if not source.startswith(('http://', 'https://')):
            source = f"https://{source}"
        
        try:
            headers = {'User-Agent': self.user_agent}
            response = requests.get(source, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(['script', 'style']):
                script.decompose()
            
            # Extract text
            text = soup.get_text(separator='\n', strip=True)
            chunks = [chunk.strip() for chunk in text.split('\n') if chunk.strip()]
            
            # Get title
            title = soup.title.string if soup.title else source
            
            metadata = DocumentMetadata(
                source=source,
                source_type='web',
                title=title,
                url=source,
            )
            metadata.num_words = len(text.split())
            
            logger.info(f"Extracted {len(chunks)} sections from {source}")
            return chunks, metadata
        
        except Exception as e:
            logger.error(f"Error ingesting web page {source}: {e}")
            raise


class IngestorFactory:
    """Factory for creating appropriate ingestors"""
    
    _ingestors = {
        'pdf': PDFIngestor,
        'docx': DOCXIngestor,
        'txt': TXTIngestor,
        'web': WebIngestor,
    }
    
    @classmethod
    def get_ingestor(cls, source_type: str) -> DocumentIngestor:
        """Get ingestor for source type"""
        ingestor_class = cls._ingestors.get(source_type.lower())
        if not ingestor_class:
            raise ValueError(f"Unsupported source type: {source_type}")
        return ingestor_class()
    
    @classmethod
    def ingest_from_file(cls, file_path: str) -> tuple[List[str], DocumentMetadata]:
        """Auto-detect file type and ingest"""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower().lstrip('.')
        
        # Map common extensions
        extension_map = {
            'pdf': 'pdf',
            'docx': 'docx',
            'doc': 'docx',
            'txt': 'txt',
            'html': 'web',
        }
        
        source_type = extension_map.get(suffix)
        if not source_type:
            raise ValueError(f"Unsupported file type: {suffix}")
        
        ingestor = cls.get_ingestor(source_type)
        return ingestor.ingest(str(file_path))
    
    @classmethod
    def ingest_from_url(cls, url: str) -> tuple[List[str], DocumentMetadata]:
        """Ingest from web URL"""
        ingestor = cls.get_ingestor('web')
        return ingestor.ingest(url)


# Convenience functions
def ingest_document(source: str) -> tuple[List[str], DocumentMetadata]:
    """
    Ingest document from file or URL
    
    Args:
        source: File path or URL
    
    Returns:
        Tuple of (text_chunks, metadata)
    """
    if source.startswith(('http://', 'https://')):
        return IngestorFactory.ingest_from_url(source)
    else:
        return IngestorFactory.ingest_from_file(source)
