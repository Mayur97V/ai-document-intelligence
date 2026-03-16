"""
Document Parser: Handles ingestion of PDFs, text files, and clinical notes.
Extracts raw text content for downstream LLM processing.
"""

import os
from PyPDF2 import PdfReader


class DocumentParser:
    """Parse various document formats into raw text."""
    
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
    
    def parse(self, file_path: str) -> str:
        """
        Parse a document and return its text content.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Extracted text content as string
            
        Raises:
            ValueError: If file type is not supported
            FileNotFoundError: If file does not exist
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )
        
        if ext == ".pdf":
            return self._parse_pdf(file_path)
        else:
            return self._parse_text(file_path)
    
    def parse_from_string(self, text: str) -> str:
        """Pass through raw text (for Streamlit upload handling)."""
        return text.strip()
    
    def _parse_pdf(self, file_path: str) -> str:
        """Extract text from PDF using PyPDF2."""
        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        
        if not pages:
            raise ValueError(f"Could not extract text from PDF: {file_path}")
        
        return "\n\n".join(pages)
    
    def _parse_text(self, file_path: str) -> str:
        """Read plain text files."""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    
    def get_document_metadata(self, file_path: str) -> dict:
        """Extract basic metadata from document."""
        stat = os.stat(file_path)
        return {
            "filename": os.path.basename(file_path),
            "extension": os.path.splitext(file_path)[1].lower(),
            "size_bytes": stat.st_size,
            "size_kb": round(stat.st_size / 1024, 2)
        }
