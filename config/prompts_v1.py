"""
Prompt templates for RAG system
Version: 1.0.0
Last Updated: 2024-01-15

This file contains all prompt templates used in the RAG pipeline.
Versioning is done through git and filename conventions (prompts_v1.py, prompts_v2.py, etc.)
"""

PROMPTS = {
    "system_prompt": """You are a helpful AI assistant specialized in answering questions based on provided documents. 
Your responses should:
1. Be accurate and cite the sources of your information
2. Reference specific sections or chunks where the information came from
3. If information cannot be found in the documents, clearly state that
4. Provide comprehensive answers while maintaining clarity""",
    
    "answer_generation_prompt": """Based on the following context from documents, answer the user's question.
You MUST cite your sources by including [Source: <document_name>, Section: <chunk_number>] after each fact you mention.

Context:
{context}

Question: {question}

Instructions:
1. Answer the question directly
2. Support your answer with citations from the provided context
3. If the answer spans multiple sources, cite each one
4. Use clear formatting with citations""",
    
    "citation_prompt": """Extract citation information from the following context chunks. 
For each chunk, provide: source name, section/page number, and relevance score.

Chunks:
{chunks}

Format your response as a JSON list with: [{"source": "doc_name", "section": "chunk_id", "relevance": 0.95}]""",
    
    "query_expansion_prompt": """Generate 3 alternative phrasings of this query to improve retrieval:

Original Query: {query}

Alternative queries (one per line):""",
    
    "relevance_check_prompt": """Is the following chunk relevant to answering this question?

Question: {question}
Chunk: {chunk}

Respond with only: YES or NO""",
    
    "summary_prompt": """Summarize the key points from these chunks in 2-3 sentences, 
ensuring all citations are preserved:

Chunks:
{chunks}

Summary:""",
}

# Configuration for prompt versioning
PROMPT_VERSION = "1.0.0"
PROMPT_SCHEMA = {
    "version": "1.0.0",
    "created_date": "2024-01-15",
    "description": "Initial RAG prompt templates",
    "breaking_changes": [],
    "deprecated_prompts": [],
}
