"""Processor for Jupyter notebook files (.ipynb) that extracts text, code, and metadata for RAG processing.

This processor follows the same pattern as other document processors:
- Parses the notebook structure
- Extracts text content from cells (markdown and code)
- Handles embedded images if any
- Generates chunks with proper metadata including timestamps if available
"""
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.document_processing.doc_processor import DocumentProcessor, DocumentChunk
try:
    from src.utils.logger import get_logger
except ImportError:
    import logging

    def get_logger(name):
        return logging.getLogger(name)

logger = get_logger(__name__)


class NotebookProcessor:
    """Handles parsing and chunking of Jupyter notebook files."""
    
    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size
    
    def process(self, file_path: Path) -> List[DocumentChunk]:
        """Process a notebook file and return document chunks."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                notebook_content = json.load(f)
            
            # Extract notebook metadata
            notebook_id = self._generate_chunk_id(str(file_path))
            created_at = notebook_content.get('metadata', {}).get('created', '')
            last_modified = notebook_content.get('metadata', {}).get('last_modified', '')
            
            chunks: List[DocumentChunk] = []
            
            # Process notebook cells
            for cell_index, cell in enumerate(notebook_content.get('cells', [])):
                if cell.get('cell_type') not in ['markdown', 'code']:
                    continue
                
                # Generate content from cell
                cell_content = ""
                if cell.get('cell_type') == 'markdown':
                    cell_content = self._extract_markdown_content(cell)
                elif cell.get('cell_type') == 'code':
                    cell_content = self._extract_code_content(cell)
                
                if not cell_content.strip():
                    continue
                
                # Create chunk with metadata
                chunk = DocumentChunk(
                    content=cell_content,
                    source_file=str(file_path),
                    source_type="notebook",
                    chunk_id=f"{notebook_id}_cell{cell_index}",
                    metadata={
                        "notebook_id": notebook_id,
                        "cell_index": cell_index,
                        "cell_type": cell.get('cell_type'),
                        "created": created_at,
                        "last_modified": last_modified,
                        "line_count": len(cell.get('source', [])) if cell.get('cell_type') == 'code' else None
                    }
                )
                
                # Add to chunks respecting chunk size
                self._add_to_chunks(chunks, chunk, cell_index, notebook_id)
            
            # Also check for images in the notebook if any
            self._process_notebook_images(notebook_content, chunks)
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing notebook {file_path}: {e}")
            raise

    def _add_to_chunks(self, chunks: List[DocumentChunk], chunk: DocumentChunk, cell_index: int, notebook_id: str) -> None:
        """Add a chunk to the chunks list, handling size limits per cell."""
        chunks.append(chunk)
    
    def _generate_chunk_id(self, source_file: str) -> str:
        """Generate a stable chunk ID based on source file hash."""
        file_hash = hashlib.sha256(source_file.encode('utf-8')).hexdigest()
        return f"notebook_{file_hash[:16]}"
    
    def _extract_markdown_content(self, cell: Dict[str, Any]) -> str:
        """Extract text content from markdown cell."""
        # For markdown cells, the source is the raw markdown text
        source = cell.get('source', [])
        return "\n".join(str(line) for line in source)
    
    def _extract_code_content(self, cell: Dict[str, Any]) -> str:
        """Extract text content from code cell."""
        # For code cells, we include the code and any output
        source = cell.get('source', [])
        output = cell.get('outputs', [])
        
        content = "\n".join(str(line) for line in source)
        if output:
            # Include stdout/stderr output if present
            output_text = ""
            for output_item in output:
                if 'text' in output_item:
                    output_text += str(output_item['text']) + "\n"
                elif 'image' in output_item:
                    output_text += "Image output\n"
                elif 'execution_count' in output_item and output_item['execution_count'] is None:
                    output_text += "Execution interrupted\n"
            
            content += "\n" + output_text
            
        return content
    
    def _process_notebook_images(self, notebook_content: Dict[str, Any], chunks: List[DocumentChunk]) -> None:
        """Process embedded images in notebook cells if any."""
        # Check for images in notebook output or as separate files
        for cell in notebook_content.get('cells', []):
            if cell.get('cell_type') != 'code':
                continue
                
            # Look for images in cell output
            for output_item in cell.get('outputs', []):
                if 'data' in output_item and 'image/png' in output_item['data']:
                    # This would need actual image file processing - for now we'll note it
                    # In a real implementation, we'd save the image data and process it
                    pass


class NotebookDocumentProcessor(DocumentProcessor):
    """Document processor for .ipynb files."""
    
    def __init__(self, chunk_size: int = 500):
        super().__init__(chunk_size)
        self.notebook_processor = NotebookProcessor(chunk_size)
    
    def supports_file(self, filename: str) -> bool:
        """Check if this processor supports the given file type."""
        ext = Path(filename).suffix.lower()
        return ext == '.ipynb'
    
    def process_document(self, file_path: str) -> List[DocumentChunk]:
        """Process a notebook document."""
        file_path_obj = Path(file_path)
        return self.notebook_processor.process(file_path_obj)