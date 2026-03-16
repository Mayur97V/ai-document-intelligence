"""
LLM Extractor: Uses GPT-4 with prompt-engineered few-shot examples
to extract structured data fields from unstructured document text.
"""

import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Add parent directory to path for prompts import
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts.extraction_prompts import build_extraction_prompt


class LLMExtractor:
    """Extract structured fields from document text using GPT-4."""
    
    def __init__(self, model: str = "gpt-4", temperature: float = 0.0):
        """
        Initialize the extractor.
        
        Args:
            model: OpenAI model to use (gpt-4, gpt-4-turbo, gpt-3.5-turbo)
            temperature: LLM temperature (0.0 for deterministic extraction)
        """
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
    
    def extract_fields(self, document_text: str, 
                       document_type: str = "clinical") -> dict:
        """
        Extract structured fields from document text using LLM.
        
        Args:
            document_text: Raw text content from document
            document_type: Type of document ("clinical" or "business")
            
        Returns:
            Dictionary of extracted fields with confidence metadata
        """
        # Build prompt with few-shot examples
        messages = build_extraction_prompt(
            document_text=document_text,
            document_type=document_type
        )
        
        # Call GPT-4
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=1500,
            response_format={"type": "json_object"}
        )
        
        raw_output = response.choices[0].message.content
        
        # Parse JSON response
        try:
            extracted = json.loads(raw_output)
        except json.JSONDecodeError:
            # Attempt to clean and re-parse
            cleaned = raw_output.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            extracted = json.loads(cleaned.strip())
        
        # Add extraction metadata
        result = {
            "extracted_fields": extracted,
            "metadata": {
                "model": self.model,
                "temperature": self.temperature,
                "tokens_used": response.usage.total_tokens,
                "document_type": document_type,
                "raw_response_length": len(raw_output)
            }
        }
        
        return result
    
    def extract_batch(self, documents: list, 
                      document_type: str = "clinical") -> list:
        """
        Process multiple documents in batch.
        
        Args:
            documents: List of (doc_id, text) tuples
            document_type: Type of documents
            
        Returns:
            List of extraction results with doc_ids
        """
        results = []
        for doc_id, text in documents:
            try:
                result = self.extract_fields(text, document_type)
                result["doc_id"] = doc_id
                result["status"] = "success"
            except Exception as e:
                result = {
                    "doc_id": doc_id,
                    "status": "error",
                    "error": str(e),
                    "extracted_fields": {}
                }
            results.append(result)
        
        return results
