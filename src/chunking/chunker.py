"""
Document chunking module
Splits documents into overlapping chunks based on token count
"""

from typing import List, Tuple, Optional
from loguru import logger
import tiktoken
from dataclasses import dataclass
import re


@dataclass
class Chunk:
    """Represents a document chunk"""

    content: str
    chunk_id: int
    source: str
    token_count: int
    metadata: dict = None

    def to_dict(self) -> dict:
        """Convert chunk to dictionary"""
        return {
            'content': self.content,
            'chunk_id': self.chunk_id,
            'source': self.source,
            'token_count': self.token_count,
            'metadata': self.metadata or {},
        }


class TokenCounter:
    """Token counting utility"""

    def __init__(self, encoding_name: str = "cl100k_base"):
        """
        Initialize token counter

        Args:
            encoding_name: Encoding model (cl100k_base for GPT-4, p50k_base for GPT-3)
        """
        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            # Fallback to simple word-based approximation
            logger.warning(f"Could not load {encoding_name}, using word-based approximation")
            self.encoding = None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        if self.encoding:
            try:
                return len(self.encoding.encode(text))
            except Exception as e:
                logger.warning(f"Error counting tokens: {e}, using word approximation")

        # Simple approximation: ~1 token per 1.3 words
        return max(1, int(len(text.split()) / 1.3))

    def count_tokens_batch(self, texts: List[str]) -> List[int]:
        """Count tokens for multiple texts"""
        return [self.count_tokens(text) for text in texts]


class DocumentChunker:
    """Chunks documents into overlapping segments"""

    def __init__(self,
                 min_chunk_size: int = 500,
                 max_chunk_size: int = 800,
                 chunk_overlap: int = 100,
                 encoding_name: str = "cl100k_base"):
        """
        Initialize chunker

        Args:
            min_chunk_size: Minimum chunk size in tokens
            max_chunk_size: Maximum chunk size in tokens
            chunk_overlap: Overlap size in tokens
            encoding_name: Tokenizer encoding model

        Raises:
            ValueError: If chunk size/overlap parameters are inconsistent
        """
        # FIX 5: Validate overlap vs chunk sizes to prevent infinite cycling
        if chunk_overlap >= min_chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"min_chunk_size ({min_chunk_size}), otherwise chunks will cycle infinitely."
            )
        if min_chunk_size > max_chunk_size:
            raise ValueError(
                f"min_chunk_size ({min_chunk_size}) must be <= max_chunk_size ({max_chunk_size})."
            )

        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.token_counter = TokenCounter(encoding_name)

        logger.info(f"Initialized DocumentChunker: "
                    f"min={min_chunk_size}, max={max_chunk_size}, overlap={chunk_overlap}")

    def chunk_text(self, text: str, source: str = "unknown") -> List[Chunk]:
        """
        Chunk a single text document

        Args:
            text: Document text to chunk
            source: Source identifier for tracking

        Returns:
            List of Chunk objects
        """
        if not text or len(text.strip()) == 0:
            logger.warning(f"Empty text for source {source}")
            return []

        # Split into sentences first for better semantic boundaries
        sentences = self._split_into_sentences(text)

        chunks = []
        current_chunk_text = ""
        current_token_count = 0
        chunk_id = 0

        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            sentence_tokens = self.token_counter.count_tokens(sentence)

            if current_token_count + sentence_tokens <= self.max_chunk_size:
                # Sentence fits: add it and advance
                current_chunk_text += sentence + " "
                current_token_count += sentence_tokens
                i += 1
            else:
                if current_token_count < self.min_chunk_size:
                    # Haven't reached minimum yet — force-add sentence and advance,
                    # even if it means slightly exceeding max_chunk_size.
                    # This also handles the case where a single sentence is larger
                    # than max_chunk_size (prevents infinite loop).
                    current_chunk_text += sentence + " "
                    current_token_count += sentence_tokens
                    i += 1  # FIX 1: Always advance i here to prevent infinite loop
                else:
                    # Current chunk is ready — save it
                    if current_chunk_text.strip():
                        chunk = Chunk(
                            content=current_chunk_text.strip(),
                            chunk_id=chunk_id,
                            source=source,
                            token_count=current_token_count,
                            metadata={'source': source}
                        )
                        chunks.append(chunk)
                        chunk_id += 1

                        # Reset for next chunk with overlap; do NOT advance i —
                        # the current sentence will be reconsidered in the next iteration
                        current_chunk_text = self._get_overlap_text(
                            current_chunk_text,
                            self.chunk_overlap
                        )
                        current_token_count = self.token_counter.count_tokens(current_chunk_text)
                    else:
                        # Safety: if current_chunk_text is somehow empty here,
                        # advance anyway to avoid stalling
                        i += 1

        # Add final chunk
        if current_chunk_text.strip():
            chunk = Chunk(
                content=current_chunk_text.strip(),
                chunk_id=chunk_id,
                source=source,
                token_count=current_token_count,
                metadata={'source': source}
            )
            chunks.append(chunk)

        logger.info(f"Created {len(chunks)} chunks from {source}")
        return chunks

    def chunk_documents(self, documents: List[Tuple[str, str]]) -> List[Chunk]:
        """
        Chunk multiple documents

        Args:
            documents: List of (text, source_name) tuples

        Returns:
            List of all chunks from all documents
        """
        all_chunks = []

        for text, source in documents:
            chunks = self.chunk_text(text, source)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} total chunks from {len(documents)} documents")
        return all_chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences, preserving paragraph boundaries as separate entries.

        FIX 3: Rewritten to correctly handle paragraph markers without losing them
        during sentence splitting.
        """
        # Normalise line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Split on blank lines into paragraphs first, then sentence-split each paragraph.
        # This avoids the original bug where [PARA] markers got stranded inside sentence
        # fragments after regex splitting.
        paragraphs = re.split(r'\n{2,}', text)

        result = []
        for para in paragraphs:
            para = para.replace('\n', ' ').strip()
            if not para:
                continue
            # Split paragraph into sentences on .  !  ? followed by whitespace
            sentences = re.split(r'(?<=[.!?])\s+', para)
            result.extend(s.strip() for s in sentences if s.strip())

        return result

    def _get_overlap_text(self, chunk_text: str, overlap_tokens: int) -> str:
        """
        Extract the last N tokens from chunk for overlap.

        FIX 2: Iterate forwards from the computed start index so we include
        exactly the words from start_idx onwards, rather than stopping as soon
        as the backwards-accumulated count first crosses the budget (which can
        overshoot by up to one word).
        """
        if overlap_tokens <= 0:
            return ""

        words = chunk_text.split()
        if not words:
            return ""

        # Walk backwards to find the start index for the overlap window
        token_count = 0
        start_idx = len(words)  # default: empty overlap

        for i in range(len(words) - 1, -1, -1):
            token_count += self.token_counter.count_tokens(words[i])
            if token_count >= overlap_tokens:
                start_idx = i
                break

        return ' '.join(words[start_idx:])

    def estimate_chunks(self, text: str) -> int:
        """Estimate number of chunks for text"""
        total_tokens = self.token_counter.count_tokens(text)
        effective_chunk_size = self.max_chunk_size - self.chunk_overlap
        return max(1, int(total_tokens / effective_chunk_size))


class SmartChunker(DocumentChunker):
    """Enhanced chunker with semantic awareness"""

    def chunk_text(self, text: str, source: str = "unknown") -> List[Chunk]:
        """
        Chunk text with semantic awareness (keeps related content together)

        Args:
            text: Document text
            source: Source identifier

        Returns:
            List of semantic-aware chunks
        """
        # First pass: respect section breaks
        sections = self._split_by_sections(text)

        chunks = []
        chunk_id = 0

        for section in sections:
            section_chunks = super().chunk_text(section, source)

            # Adjust chunk IDs to be globally unique across sections
            for chunk in section_chunks:
                chunk.chunk_id = chunk_id
                chunk_id += 1

            chunks.extend(section_chunks)

        return chunks

    def _split_by_sections(self, text: str) -> List[str]:
        """
        Split by markdown headers, keeping the header text with its section body.

        FIX 4a: Use a capturing group so the header itself is retained in the output.
        FIX 4b: Removed the over-broad "CapitalisedWord:" pattern that was splitting
                normal prose sentences (e.g. "Note: ...", "Name: ...").
        """
        # Use a capturing group so the delimiter (header line) is kept in the split result
        pattern = r'(^#{1,6}\s+.+)$'
        parts = re.split(pattern, text, flags=re.MULTILINE)

        # re.split with a capturing group returns:
        #   [before_first_header, header1, body1, header2, body2, ...]
        # Recombine each header with its following body.
        sections = []

        # If there's content before the first header, treat it as a section
        if parts[0].strip():
            sections.append(parts[0].strip())

        # Walk the rest in (header, body) pairs
        it = iter(parts[1:])
        for header in it:
            body = next(it, "")
            combined = (header.strip() + "\n" + body).strip()
            if combined:
                sections.append(combined)

        # Fallback: if no headers were found, treat the whole text as one section
        return sections if sections else [text]