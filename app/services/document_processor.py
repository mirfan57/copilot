"""
Document processor service - handles document ingestion and processing logic
"""

import os
import shutil
import tempfile
import subprocess
import json
import time
import re
import asyncio
import contextlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import pymupdf as fitz  # PyMuPDF, aliased as fitz for compatibility
import pandas as pd
from docx import Document
from tqdm import tqdm
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, retry_if_exception_type, RetryError
from fastapi import UploadFile
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from openai import AsyncOpenAI
import uuid

from app.utils.logging_config import get_logger
from app.core.config import get_settings
from app.core.constants import DocumentProcessing, Chunking
from app.core.dependencies import get_vector_service
from app.utils.exceptions import (
    DocumentProcessingError, ErrorCode, handle_error,
    create_success_result, Result
)
from app.services.prompts import get_table_summarization_prompt
from app.services.enhanced_table_processor import EnhancedTableProcessor
from app.services.table_matcher import TableMatcher, TableMatch
from app.services.table_metadata_extractor import TableMetadataExtractor, TableMetadata
from app.services.collection_stats_service import CollectionStatsService
from app.services.token_tracker import TokenTracker
from app.services.llm_request_metrics import (
    record_outgoing_chat_completion,
    log_rate_limit_context,
    is_likely_rate_limit_error,
)

logger = get_logger(__name__)
settings = get_settings()

# NLTK data is downloaded at app startup (main lifespan); no download at import for fast imports.

stats_service = CollectionStatsService()

class DocumentProcessor:
    """
    Advanced document processor with memory-efficient operations and robust resource management
    """
    
    def __init__(self):
        self.base_dir = Path(settings.processed_docs_dir)
        self.base_dir.mkdir(exist_ok=True)
        logger.info(f"DocumentProcessor initialized with base directory: {self.base_dir}")
        self._temp_files_to_cleanup = []  # Track temporary files for cleanup
        self._temp_dirs_to_cleanup = []   # Track temporary directories for cleanup
    
    @contextlib.contextmanager
    def _cleanup_context(self):
        """
        Context manager for robust cleanup of temporary files and directories
        """
        try:
            yield
        finally:
            self._perform_cleanup()
    
    def _perform_cleanup(self):
        """
        Perform comprehensive cleanup of temporary files and directories
        """
        cleanup_errors = []
        
        # Clean up temporary files
        for temp_file in self._temp_files_to_cleanup:
            try:
                if temp_file.exists():
                    temp_file.unlink()
                    logger.debug(f"Cleaned up temporary file: {temp_file}")
            except Exception as e:
                cleanup_errors.append(f"Failed to cleanup file {temp_file}: {str(e)}")
        
        # Clean up temporary directories
        for temp_dir in self._temp_dirs_to_cleanup:
            try:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
                    logger.debug(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                cleanup_errors.append(f"Failed to cleanup directory {temp_dir}: {str(e)}")
        
        # Clear tracking lists
        self._temp_files_to_cleanup.clear()
        self._temp_dirs_to_cleanup.clear()
        
        if cleanup_errors:
            logger.warning(f"Cleanup completed with {len(cleanup_errors)} errors: {'; '.join(cleanup_errors)}")
        else:
            logger.debug("All temporary files and directories cleaned up successfully")
    
    def _track_temp_file(self, file_path: Path) -> None:
        """Track a temporary file for cleanup"""
        self._temp_files_to_cleanup.append(file_path)
    
    def _track_temp_dir(self, dir_path: Path) -> None:
        """Track a temporary directory for cleanup"""
        self._temp_dirs_to_cleanup.append(dir_path)

    def _debug_storage_enabled(self) -> bool:
        """
        Check if debug-level storage of processing artifacts is enabled.
        """
        return logger.isEnabledFor(logging.DEBUG)

    def _clear_directory(self, directory: Path) -> None:
        """
        Remove all files and subdirectories in a directory, preserving the directory itself.
        """
        if not directory.exists():
            return
        for item in directory.iterdir():
            try:
                if item.is_file() or item.is_symlink():
                    item.unlink()
                else:
                    shutil.rmtree(item)
            except Exception as e:
                logger.warning("Failed to remove %s: %s", item, e)

    def _prune_non_debug_artifacts(self, doc_dir: Path, keep_images: bool) -> None:
        """
        Remove non-runtime artifacts when debug storage is disabled.
        """
        if self._debug_storage_enabled():
            return

        original_dir = doc_dir / "original"
        if original_dir.exists():
            for item in original_dir.iterdir():
                if item.name == "toc.json":
                    continue
                try:
                    if item.is_file() or item.is_symlink():
                        item.unlink()
                    else:
                        shutil.rmtree(item)
                except Exception as e:
                    logger.warning("Failed to remove %s: %s", item, e)

        self._clear_directory(doc_dir / "contents")
        self._clear_directory(doc_dir / "chunks")
        self._clear_directory(doc_dir / "tables")
        self._clear_directory(doc_dir / "metadata")

        if not keep_images:
            self._clear_directory(doc_dir / "images")

        ignored_pages_file = doc_dir / "ignored_pages.json"
        if ignored_pages_file.exists():
            try:
                ignored_pages_file.unlink()
            except Exception as e:
                logger.warning("Failed to remove %s: %s", ignored_pages_file, e)
    
    def _create_directory_structure(self, document_id: str) -> Dict[str, Path]:
        """
        Create the required directory structure for a document
        
        Args:
            document_id: Unique identifier for the document
            
        Returns:
            Dict containing paths to created directories
            
        Raises:
            DocumentProcessingError: If directory creation fails due to permissions
        """
        doc_dir = self.base_dir / document_id
        original_dir = doc_dir / "original"
        contents_dir = doc_dir / "contents"
        images_dir = doc_dir / "images"
        tables_dir = doc_dir / "tables"
        chunks_dir = doc_dir / "chunks"
        temp_dir = doc_dir / "temp"
        metadata_dir = doc_dir / "metadata"

        # Create directories with proper error handling
        directories = [doc_dir, original_dir, contents_dir, images_dir, tables_dir, chunks_dir, temp_dir, metadata_dir]
        for directory in directories:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                logger.debug(f"Created directory: {directory}")
                
                # Test write permissions by creating a temporary file
                test_file = directory / ".write_test"
                try:
                    test_file.touch()
                    test_file.unlink()  # Clean up test file
                except (PermissionError, OSError) as e:
                    raise DocumentProcessingError(
                        f"No write permission for directory: {directory}. "
                        f"Please check Docker volume permissions or run container with proper user permissions.",
                        ErrorCode.FILE_SYSTEM_ERROR,
                        {
                            "directory": str(directory),
                            "error": str(e),
                            "suggestion": "Try running: docker-compose down && docker-compose up --build"
                        }
                    )
                    
            except (PermissionError, OSError) as e:
                raise DocumentProcessingError(
                    f"Failed to create directory: {directory}. Permission denied: {str(e)}",
                    ErrorCode.FILE_SYSTEM_ERROR,
                    {
                        "directory": str(directory),
                        "error": str(e),
                        "document_id": document_id,
                        "base_dir": str(self.base_dir),
                        "suggestion": "Check Docker volume permissions and restart containers"
                    }
                )
        
        return {
            "base_dir": doc_dir,
            "doc_dir": doc_dir,
            "original_dir": original_dir,
            "contents_dir": contents_dir,
            "images_dir": images_dir,
            "tables_dir": tables_dir,
            "chunks_dir": chunks_dir,
            "temp_dir": temp_dir,
            "metadata_dir": metadata_dir
        }

    async def _ensure_document_metadata(
        self, doc_dir: Path, user_id: Optional[str], filename: Optional[str] = None
    ) -> int:
        """
        Ensure metadata.json exists for the document and return the version to use.
        When filename and user_id are provided, computes version from Qdrant (max version
        for same document_title in user collections + 1); otherwise reads from metadata or defaults to 1.
        """
        metadata_path = doc_dir / "metadata.json"
        version = 1
        if filename and user_id:
            document_title = filename.replace(".docx", "").replace(".pdf", "").replace("_", " ").strip()
            if document_title:
                try:
                    vector_service = get_vector_service()
                    max_ver = await vector_service.get_max_version_for_document_title(
                        document_title, user_id
                    )
                    version = max_ver + 1 if max_ver > 0 else 1
                    logger.info(
                        "Version for document_title=%s (user_id=%s): max_ver=%s -> version=%s",
                        document_title, user_id, max_ver, version
                    )
                except Exception as e:
                    logger.warning("Could not get max version from Qdrant for versioning: %s", e)
        if metadata_path.exists() and not (filename and user_id):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return int(data.get("version", 1))
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning("Could not read metadata.json: %s, using version %s", e, version)
        if user_id:
            try:
                data = {"user_id": user_id, "version": version}
                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                logger.debug("Wrote metadata.json for %s with user_id=%s version=%s", doc_dir.name, user_id, version)
            except OSError as e:
                logger.warning("Could not write metadata.json: %s", e)
        return version

    def _check_libreoffice_available(self) -> bool:
        """
        Check if LibreOffice is available for conversion
        
        Returns:
            bool: True if LibreOffice is available
        """
        # Try different LibreOffice command paths
        commands_to_try = [
            "libreoffice",  # Linux/standard installation
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",  # macOS
            "soffice",  # Alternative command name
        ]
        
        for cmd in commands_to_try:
            try:
                result = subprocess.run(
                    [cmd, "--version"], 
                    capture_output=True, 
                    text=True, 
                    timeout=DocumentProcessing.SUBPROCESS_TIMEOUT_SECONDS
                )
                if result.returncode == 0:
                    logger.info(f"LibreOffice available at: {cmd}")
                    logger.info(f"Version: {result.stdout.strip()}")
                    # Store the working command for later use
                    self._libreoffice_cmd = cmd
                    return True
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                continue
        
        logger.warning("LibreOffice not found in any standard location")
        return False
    
    async def _convert_docx_to_pdf_libreoffice(self, docx_path: Path, output_dir: Path) -> Path:
        """
        Convert DOCX to PDF using LibreOffice asynchronously to preserve original formatting
        
        Args:
            docx_path: Path to the DOCX file
            output_dir: Directory where the PDF will be saved
            
        Returns:
            Path to the converted PDF file
        """
        logger.info(f"Converting DOCX to PDF using LibreOffice (async): {docx_path.name} (timeout: {settings.libreoffice_timeout}s)")
        
        try:
            # Use the LibreOffice command we found earlier
            if not hasattr(self, '_libreoffice_cmd'):
                raise DocumentProcessingError(
                    "LibreOffice command not available",
                    ErrorCode.DOCUMENT_CONVERSION_FAILED,
                    {"available_commands": ["libreoffice", "soffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"]}
                )
            
            # Use LibreOffice to convert DOCX to PDF (preserves formatting)
            # Optimized for large files with increased memory and performance settings
            cmd = [
                self._libreoffice_cmd,
                "--headless",
                "--norestore",  # Don't restore previous session
                "--nologo",     # Skip logo
                "--nolockcheck", # Skip lock file checks
                "--invisible",  # Run completely invisible
                "--convert-to", "pdf",
                "--outdir", str(output_dir),
                str(docx_path)
            ]
            
            logger.debug(f"Running async command: {' '.join(cmd)}")
            
            # Set environment variables for LibreOffice memory optimization
            env = os.environ.copy()
            env.update({
                'SAL_DISABLE_OPENCL': '1',  # Disable OpenCL for stability
                'SAL_FORCEDPI': '96',       # Force DPI to reduce memory usage
                'OOO_DISABLE_RECOVERY': '1', # Disable crash recovery
                'TMPDIR': str(output_dir),   # Use output dir for temp files
            })
            
            # Use asyncio.create_subprocess_exec for non-blocking execution
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env
            )
            
            try:
                # Wait for process completion with timeout
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(), 
                    timeout=settings.libreoffice_timeout
                )
                
                if process.returncode != 0:
                    error_msg = stderr.decode('utf-8') if stderr else "Unknown error"
                    raise DocumentProcessingError(
                    f"LibreOffice conversion failed: {error_msg}",
                    ErrorCode.DOCUMENT_CONVERSION_FAILED,
                    {"command": cmd, "return_code": process.returncode}
                )
                
            except asyncio.TimeoutError:
                # Kill the process if it times out
                try:
                    process.kill()
                    await process.wait()
                except:
                    pass
                raise DocumentProcessingError(
                    "LibreOffice conversion timed out",
                    ErrorCode.SYSTEM_TIMEOUT,
                    {"timeout_seconds": settings.libreoffice_timeout, "command": cmd}
                )
            
            # Find the generated PDF file
            pdf_name = docx_path.stem + ".pdf"
            pdf_path = output_dir / pdf_name
            
            if not pdf_path.exists():
                raise DocumentProcessingError(
                f"PDF file not created: {pdf_path}",
                ErrorCode.DOCUMENT_CONVERSION_FAILED,
                {"expected_path": str(pdf_path), "output_dir": str(output_dir)}
            )
            
            logger.info(f"Successfully converted DOCX to PDF (async): {pdf_path}")
            return pdf_path
            
        except Exception as e:
            logger.error(f"Error converting DOCX to PDF with LibreOffice (async): {str(e)}")
            raise
    
    def _convert_docx_to_pdf_fallback(self, docx_path: Path, output_pdf_path: Path) -> None:
        """
        Fallback conversion method using python-docx + PyMuPDF (basic text extraction)
        
        Args:
            docx_path: Path to the DOCX file
            output_pdf_path: Path where the converted PDF will be saved
        """
        logger.warning("Using fallback conversion method (text-only, no formatting preservation)")
        
        try:
            # Extract text content from DOCX
            doc = Document(docx_path)
            
            # Create a new PDF document with PyMuPDF
            pdf_doc = fitz.open()  # Create new empty PDF
            
            # Extract all text
            all_text = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    all_text.append(paragraph.text.strip())
            
            # Split text into pages (approximate)
            text_content = "\n\n".join(all_text)
            
            # Create pages with text content
            words = text_content.split()
            
            for i in range(0, len(words), DocumentProcessing.WORDS_PER_PAGE_ESTIMATE):
                page_words = words[i:i + DocumentProcessing.WORDS_PER_PAGE_ESTIMATE]
                page_text = " ".join(page_words)
                
                # Create a new page
                page = pdf_doc.new_page(
                    width=DocumentProcessing.PDF_A4_WIDTH, 
                    height=DocumentProcessing.PDF_A4_HEIGHT
                )
                
                # Insert text
                text_rect = fitz.Rect(50, 50, 545, 792)
                page.insert_text(text_rect.tl, page_text, fontsize=11, fontname="helv")
            
            # Save the PDF
            pdf_doc.save(str(output_pdf_path))
            pdf_doc.close()
            
            logger.info(f"Fallback PDF created: {output_pdf_path}")
            
        except Exception as e:
            logger.error(f"Error in fallback conversion: {str(e)}")
            raise
    
    def _extract_tables_to_csv(self, docx_path: Path, tables_dir: Path) -> Dict[str, int]:
        """
        Extract all tables from DOCX file and save them as CSV files using enhanced table processor
        
        Args:
            docx_path: Path to the original DOCX file
            tables_dir: Directory where CSV files will be saved
            
        Returns:
            Dict containing extraction statistics
        """
        logger.info(f"Enhanced table extraction from DOCX to CSV: {docx_path.name}")
        
        try:
            # Initialize the enhanced table processor
            enhanced_processor = EnhancedTableProcessor()
            
            # Use the enhanced extraction method
            result = enhanced_processor.extract_tables_to_csv(docx_path, tables_dir)
            
            # Log enhanced statistics
            if "enhancement_stats" in result:
                stats = result["enhancement_stats"]
                logger.info(f"Enhanced extraction stats: {stats['tables_processed']} tables, "
                           f"{stats['cells_processed']} cells, "
                           f"{stats['data_quality_improved']} tables improved, "
                           f"{stats['formulas_found']} formulas found")
            
            # Log quality summary
            if "quality_summary" in result:
                quality = result["quality_summary"]
                logger.info(f"Quality metrics: avg score {quality.get('average_quality_score', 0):.1f}, "
                           f"transformations applied: {quality.get('common_transformations', [])}")
            
            # Return in the expected format for backward compatibility
            return {
                "tables_extracted": result.get("tables_extracted", 0),
                "total_cells": result.get("total_cells", 0)
            }
            
        except Exception as e:
            logger.error(f"Error during enhanced table extraction: {str(e)}")
            # Return empty result on error for backward compatibility
            return {
                "tables_extracted": 0,
                "total_cells": 0
            }
    
    def _validate_pdf_document(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Validate and get information about the PDF document
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dict with PDF validation information
        """
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)
            file_size = pdf_path.stat().st_size
            
            # Get metadata
            metadata = doc.metadata
            
            doc.close()
            
            validation_info = {
                "is_valid": True,
                "page_count": page_count,
                "file_size_bytes": file_size,
                "metadata": metadata
            }
            
            logger.info(f"PDF validation successful: {page_count} pages, {file_size} bytes")
            return validation_info
            
        except Exception as e:
            logger.error(f"PDF validation failed: {str(e)}")
            return {
                "is_valid": False,
                "error": str(e)
            }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type((fitz.FileDataError, OSError))
    )
    def _extract_text_and_images_from_pdf(
        self, 
        pdf_path: Path, 
        contents_dir: Path, 
        images_dir: Path,
        store_images: bool = False,
        store_text: bool = True
    ) -> Dict[str, int]:
        """
        Extract text and high-fidelity images from PDF using PyMuPDF
        
        Args:
            pdf_path: Path to the PDF file
            contents_dir: Directory to save text files
            images_dir: Directory to save image files
            store_images: Whether to process and store images (default: False)
            store_text: Whether to store individual page text files (default: True)
            
        Returns:
            Dict with extraction statistics
        """
        logger.info(f"Extracting text and high-fidelity images from PDF: {pdf_path.name}")
        
        try:
            # Open PDF document with PyMuPDF
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            
            logger.info(f"Processing {total_pages} actual pages from PDF")
            
            extracted_pages = 0
            extracted_images = 0
            page_contents = {}  # Store page content in memory for chunking
            
            # Process each page with progress bar
            with tqdm(total=total_pages, desc="Extracting real PDF pages", unit="page") as pbar:
                for page_num in range(total_pages):
                    try:
                        page = doc.load_page(page_num)
                        
                        # Extract text content with multiple methods
                        text_content = page.get_text("text")  # Plain text
                        
                        # Try block-based extraction for better formatting
                        if not text_content.strip():
                            blocks = page.get_text("blocks")
                            text_parts = []
                            for block in blocks:
                                if len(block) >= 5:  # Valid block
                                    text_parts.append(block[4])  # Text content
                            text_content = "\n".join(text_parts)
                        
                        # Always store page content in memory for chunking
                        page_contents[page_num + 1] = text_content.strip() if text_content.strip() else ""
                        
                        # Save text content (only if store_text is True)
                        if store_text:
                            text_file = contents_dir / f"page_{page_num + 1}.txt"
                            with open(text_file, 'w', encoding='utf-8') as f:
                                f.write(text_content.strip() if text_content.strip() else "")
                            
                            if text_content.strip():
                                logger.debug(f"Saved text for page {page_num + 1} ({len(text_content)} chars)")
                            else:
                                logger.debug(f"Page {page_num + 1} has no text content")
                        else:
                            logger.debug(f"Skipping text file for page {page_num + 1} (store_text=False)")
                        
                        extracted_pages += 1
                        
                        # Extract high-resolution page image (REAL PDF page image) only if store_images is True
                        if store_images:
                            # Use very high DPI for crisp, detailed images
                            zoom = 300 / 72  # 300 DPI for high quality
                            mat = fitz.Matrix(zoom, zoom)
                            
                            # Get pixmap (actual page rendering)
                            pix = page.get_pixmap(
                                matrix=mat, 
                                alpha=False,  # No alpha channel for smaller files
                                annots=True,  # Include annotations
                                clip=None     # Full page
                            )
                            
                            # Save as high-quality PNG
                            image_file = images_dir / f"page_{page_num + 1}.png"
                            pix.save(str(image_file))
                            
                            # Free memory
                            pix = None
                            
                            extracted_images += 1
                            logger.debug(f"Extracted real page image {page_num + 1}/{total_pages}")
                        else:
                            logger.debug(f"Skipping image extraction for page {page_num + 1} (store_images=False)")
                        pbar.update(1)
                        
                    except Exception as e:
                        logger.warning(f"Error processing page {page_num + 1}: {str(e)}")
                        # Create empty files to maintain page numbering consistency (only if storing text)
                        if store_text:
                            try:
                                text_file = contents_dir / f"page_{page_num + 1}.txt"
                                text_file.write_text("", encoding='utf-8')
                                logger.warning(f"Created empty text file for page {page_num + 1}")
                            except:
                                pass
                        pbar.update(1)
                        continue
            
            doc.close()
            
            logger.info(f"PDF extraction completed: {extracted_pages} pages processed, {extracted_images} real page images saved")
            
            # Store page_contents as instance variable for chunking (don't return in API)
            self._temp_page_contents = page_contents
            
            return {
                "total_pages": total_pages,
                "extracted_pages": extracted_pages,
                "extracted_images": extracted_images,
                "source_format": "pdf_high_fidelity"
            }
            
        except Exception as e:
            logger.error(f"Error during PDF text/image extraction: {str(e)}")
            raise
    
    def _chunk_document_content(self, contents_dir: Path, chunks_dir: Path, page_contents: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
        """
        Implement intelligent document chunking with section-aware text splitting
        
        Args:
            contents_dir: Directory containing page text files (may be empty if store_text_contents=False)
            chunks_dir: Directory to save chunk files
            page_contents: Optional dict of page_number -> text_content (used when text files not stored)
            
        Returns:
            Dictionary with chunking statistics
        """
        logger.info("Starting intelligent section-aware document chunking")
        
        try:
            all_chunks = []
            total_words = 0
            chunks_created = 0
            chunk_type_stats = {
                "semantic_chunk": 0,
                "table_chunk": 0,
                "list_chunk": 0,
                "single_chunk": 0,
                "word_split_chunk": 0
            }
            
            # Load TOC data for section-aware chunking
            toc_data = self._load_toc_data(chunks_dir.parent)
            page_to_section_map = self._create_page_to_section_mapping(toc_data)
            
            logger.info(f"Loaded TOC with {len(toc_data)} sections for section-aware chunking")
            
            # Use page_contents if provided, otherwise read from text files
            if page_contents:
                logger.info(f"Using in-memory page contents for chunking ({len(page_contents)} pages)")
                pages_to_process = [(page_num, content) for page_num, content in sorted(page_contents.items())]
            else:
                # Get all page text files
                page_files = sorted(contents_dir.glob("page_*.txt"), key=lambda x: int(x.stem.split('_')[1]))
                
                if not page_files:
                    logger.warning("No page text files found for chunking and no page_contents provided")
                    return {"chunks_created": 0, "pages_processed": 0, "total_words": 0}
                
                logger.info(f"Reading page contents from text files for chunking ({len(page_files)} files)")
                pages_to_process = []
                for page_file in page_files:
                    page_number = int(page_file.stem.split('_')[1])
                    try:
                        with open(page_file, 'r', encoding='utf-8') as f:
                            page_content = f.read().strip()
                        pages_to_process.append((page_number, page_content))
                    except Exception as e:
                        logger.warning(f"Error reading page file {page_file}: {str(e)}")
                        continue
            
            ignored_pages = []
            for page_number, page_content in tqdm(pages_to_process, desc="Chunking pages with section awareness"):
                try:
                    # Check if page should be ignored due to poor quality
                    ignore_info = self._should_ignore_page(page_content, page_number)
                    
                    if ignore_info["should_ignore"]:
                        ignored_pages.append({
                            "page_number": page_number,
                            "reason": ignore_info["reason"],
                            "details": ignore_info["details"]
                        })
                        logger.debug(f"⏭️ Ignoring page {page_number}: {ignore_info['reason']} - {ignore_info['details']}")
                        continue
                    
                    # Get section information for this page
                    section_titles = page_to_section_map.get(page_number, [])
                    
                    # Create section-aware chunks per page
                    page_chunks = self._create_section_aware_chunks(page_content, page_number, section_titles, toc_data)
                    
                    # Save individual chunk files and collect metadata
                    for chunk_index, chunk_data in enumerate(page_chunks):
                        chunk_filename = f"page_{page_number}_chunk_{chunk_index + 1}.json"
                        chunk_file_path = chunks_dir / chunk_filename
                        
                        # Add metadata with section information
                        chunk_metadata = {
                            "document_page": page_number,
                            "chunk_index": chunk_index + 1,
                            "chunk_total": len(page_chunks),
                            "content": chunk_data["content"],
                            "word_count": chunk_data["word_count"],
                            "chunk_type": chunk_data["chunk_type"],
                            "has_overlap": chunk_data.get("has_overlap", False),
                            "section_title": chunk_data.get("section_title", None),  # New section metadata
                            "section_type": chunk_data.get("section_type", "unknown"),
                            "section_level": chunk_data.get("section_level", 0),
                            "section_hierarchy": chunk_data.get("section_hierarchy", []),
                            "parent_sections": chunk_data.get("parent_sections", [])
                        }
                        
                        # Save chunk as JSON
                        with open(chunk_file_path, 'w', encoding='utf-8') as f:
                            json.dump(chunk_metadata, f, indent=2, ensure_ascii=False)
                        
                        all_chunks.append(chunk_metadata)
                        total_words += chunk_data["word_count"]
                        chunks_created += 1
                        
                        # Update chunk type statistics
                        chunk_type = chunk_data["chunk_type"]
                        if chunk_type in chunk_type_stats:
                            chunk_type_stats[chunk_type] += 1
                    
                except Exception as e:
                    logger.error(f"Error processing page {page_number}: {str(e)}")
                    continue
            
            # Save master chunks index
            chunks_index = {
                "total_chunks": chunks_created,
                "pages_processed": len(pages_to_process),
                "total_words": total_words,
                "average_chunk_size": total_words // chunks_created if chunks_created > 0 else 0,
                "chunk_type_stats": chunk_type_stats,
                "section_aware_chunking": True,  # New metadata indicating section-aware processing
                "toc_sections_used": len(toc_data),  # New metadata
                "chunking_config": {
                    "target_chunk_size": settings.chunk_size,
                    "chunk_overlap": settings.chunk_overlap,
                    "min_chunk_size": settings.min_chunk_size,
                    "max_chunk_size": settings.max_chunk_size
                },
                "chunks": all_chunks
            }
            
            chunks_index_file = chunks_dir / "chunks_index.json"
            with open(chunks_index_file, 'w', encoding='utf-8') as f:
                json.dump(chunks_index, f, indent=2, ensure_ascii=False)
            
            # Save ignored pages log
            if ignored_pages:
                self._save_ignored_pages_log(chunks_dir.parent.name, ignored_pages)
            
            processed_pages = len(pages_to_process) - len(ignored_pages)
            logger.info(f"Section-aware chunking completed: {chunks_created} chunks from {processed_pages} pages - "
                      f"Table: {chunk_type_stats['table_chunk']}, "
                      f"Semantic: {chunk_type_stats['semantic_chunk']}, "
                      f"List: {chunk_type_stats['list_chunk']}, "
                      f"Single: {chunk_type_stats['single_chunk']}, "
                      f"Sections: {len(toc_data)}")
            if ignored_pages:
                logger.info(f"📋 Ignored {len(ignored_pages)} pages due to quality issues")
            
            return {
                "chunks_created": chunks_created,
                "pages_processed": len(pages_to_process),
                "total_words": total_words,
                "average_chunk_size": chunks_index["average_chunk_size"],
                "chunk_type_stats": chunk_type_stats,
                "section_aware": True,
                "toc_sections_used": len(toc_data)
            }
            
        except Exception as e:
            logger.error(f"Error in section-aware document chunking: {str(e)}")
            raise
    

    def _load_toc_data(self, doc_dir: Path) -> Dict[str, Tuple[int, int]]:
        """
        Load TOC data from toc.json file
        
        Args:
            doc_dir: Document directory containing toc.json
            
        Returns:
            Dictionary mapping section titles to (start_page, end_page) tuples
        """
        try:
            toc_file = doc_dir / "original" / "toc.json"
            if not toc_file.exists():
                logger.info("No TOC file found, proceeding without section awareness")
                return {}
            
            with open(toc_file, 'r', encoding='utf-8') as f:
                toc_data = json.load(f)
            
            if not toc_data:
                logger.info("Empty TOC file, proceeding without section awareness")
                return {}
            
            logger.debug(f"Loaded TOC with {len(toc_data)} sections")
            return toc_data
            
        except Exception as e:
            logger.warning(f"Error loading TOC data: {str(e)}, proceeding without section awareness")
            return {}
    
    def _create_page_to_section_mapping(self, toc_data: Dict[str, Tuple[int, int]]) -> Dict[int, List[str]]:
        """
        Create a mapping from page numbers to section titles
        
        Args:
            toc_data: Dictionary mapping section titles to (start_page, end_page) tuples
            
        Returns:
            Dictionary mapping page numbers to list of section titles
        """
        page_to_section_map = {}
        
        for section_title, (start_page, end_page) in toc_data.items():
            for page_num in range(start_page, end_page + 1):
                if page_num not in page_to_section_map:
                    page_to_section_map[page_num] = []
                page_to_section_map[page_num].append(section_title)
        
        logger.debug(f"Created page-to-section mapping for {len(page_to_section_map)} pages")
        return page_to_section_map
    
    def _create_section_aware_chunks(self, page_content: str, page_number: int, section_titles: List[str], toc_data: Dict[str, Tuple[int, int]]) -> List[Dict[str, Any]]:
        """
        Create section-aware chunks that respect section boundaries while preserving existing table detection
        
        Args:
            page_content: Text content of the page
            page_number: Page number
            section_titles: List of section titles for this page
            toc_data: Full TOC data for section hierarchy
            
        Returns:
            List of chunk dictionaries with section metadata
        """
        # SIMPLIFIED APPROACH: Use original chunking logic but add section metadata
        # Don't try to detect section transitions within pages - too error-prone
        
        chunks = self._create_smart_chunks(page_content, page_number)
        
        # Add section metadata to all chunks
        # Use intelligent section selection with hierarchy information
        section_info = self._get_intelligent_section_info(section_titles, toc_data)
        
        for chunk in chunks:
            chunk["section_title"] = section_info["primary_section"]
            chunk["section_type"] = section_info["section_type"]  # 'section', 'subsection', 'subsubsection'
            chunk["section_level"] = section_info["section_level"]  # 1, 2, 3, etc.
            chunk["section_hierarchy"] = section_info["hierarchy_path"]  # Full path from root
            chunk["parent_sections"] = section_info["parent_sections"]  # For fallback retrieval
            
            # DO NOT modify the content - keep it as-is
            # The original content should remain untouched for proper retrieval
        
        return chunks

    def _get_intelligent_section_info(self, section_titles: List[str], toc_data: Dict[str, Tuple[int, int]]) -> Dict[str, Any]:
        """
        Intelligently determine section information with hierarchy and fallback support
        
        Args:
            section_titles: List of section titles for this page
            toc_data: Full TOC data for hierarchy analysis
            
        Returns:
            Dictionary with comprehensive section information
        """
        if not section_titles:
            return {
                "primary_section": None,
                "section_type": "unknown",
                "section_level": 0,
                "hierarchy_path": [],
                "parent_sections": []
            }
        
        if len(section_titles) == 1:
            section = section_titles[0]
            return {
                "primary_section": section,
                "section_type": self._determine_section_type(section),
                "section_level": self._determine_section_level(section),
                "hierarchy_path": [section],
                "parent_sections": self._find_parent_sections(section, toc_data)
            }
        
        # Multiple sections - choose the most specific one
        analyzed_sections = []
        for section in section_titles:
            analysis = {
                "title": section,
                "type": self._determine_section_type(section),
                "level": self._determine_section_level(section),
                "specificity_score": self._calculate_section_specificity(section),
                "parent_sections": self._find_parent_sections(section, toc_data)
            }
            analyzed_sections.append(analysis)
        
        # Sort by specificity (higher level = more specific)
        most_specific = max(analyzed_sections, key=lambda x: (x["level"], x["specificity_score"]))
        
        return {
            "primary_section": most_specific["title"],
            "section_type": most_specific["type"],
            "section_level": most_specific["level"],
            "hierarchy_path": self._build_hierarchy_path(most_specific["title"], toc_data),
            "parent_sections": most_specific["parent_sections"]
        }

    def _determine_section_type(self, section_title: str) -> str:
        """
        Determine the type of section based on its structure
        
        Args:
            section_title: The section title to analyze
            
        Returns:
            Section type: 'section', 'subsection', 'subsubsection', 'appendix', 'chapter', etc.
        """
        if not section_title:
            return "unknown"
        
        title_lower = section_title.lower().strip()
        
        # Check for specific keywords
        if any(keyword in title_lower for keyword in ['appendix', 'annex', 'attachment']):
            return "appendix"
        
        if any(keyword in title_lower for keyword in ['chapter', 'part']):
            return "chapter"
        
        if title_lower.startswith('table') or title_lower.startswith('figure'):
            return "reference"
        
        # Analyze numbering pattern
        level = self._determine_section_level(section_title)
        
        if level == 1:
            return "section"
        elif level == 2:
            return "subsection"
        elif level == 3:
            return "subsubsection"
        elif level >= 4:
            return "deep_subsection"
        else:
            return "section"  # Default for unnumbered sections

    def _determine_section_level(self, section_title: str) -> int:
        """
        Determine the hierarchical level of a section
        
        Args:
            section_title: The section title to analyze
            
        Returns:
            Section level (1 = top level, 2 = subsection, etc.)
        """
        if not section_title:
            return 0
        
        # Extract potential numbering from the beginning
        
        # Pattern 1: Decimal numbering (1.2.3, 9.1, etc.)
        decimal_match = re.match(r'^(\d+(?:\.\d+)*)', section_title.strip())
        if decimal_match:
            numbering = decimal_match.group(1)
            return len(numbering.split('.'))
        
        # Pattern 2: Roman numerals (I, II, III, IV, V)
        roman_match = re.match(r'^([IVXLCDM]+)', section_title.strip().upper())
        if roman_match:
            return 1  # Roman numerals typically indicate top-level sections
        
        # Pattern 3: Letter numbering (A, B, C or a, b, c)
        letter_match = re.match(r'^([A-Za-z])', section_title.strip())
        if letter_match:
            return 2  # Letters typically indicate subsections
        
        # Pattern 4: Word-based numbering (First, Second, etc.)
        word_numbers = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth']
        first_word = section_title.strip().split()[0].lower()
        if first_word in word_numbers:
            return 1
        
        # Pattern 5: Special prefixes
        if any(section_title.lower().startswith(prefix) for prefix in ['chapter', 'part', 'section']):
            return 1
        
        # Pattern 6: Indentation-based (count leading spaces/tabs)
        leading_spaces = len(section_title) - len(section_title.lstrip())
        if leading_spaces > 0:
            return (leading_spaces // 4) + 1  # Assume 4 spaces per level
        
        # Default: assume top-level section
        return 1

    def _calculate_section_specificity(self, section_title: str) -> float:
        """
        Calculate a specificity score for section selection
        
        Args:
            section_title: The section title to score
            
        Returns:
            Specificity score (higher = more specific)
        """
        if not section_title:
            return 0.0
        
        score = 0.0
        
        # Length bonus (longer titles often more specific)
        score += len(section_title) * 0.01
        
        # Numbering specificity
        level = self._determine_section_level(section_title)
        score += level * 10  # Higher level = more specific
        
        # Keyword specificity
        specific_keywords = [
            'financial statements', 'consolidated', 'separate', 'notes',
            'balance sheet', 'income statement', 'cash flow', 'equity',
            'detailed', 'breakdown', 'analysis', 'summary'
        ]
        
        title_lower = section_title.lower()
        for keyword in specific_keywords:
            if keyword in title_lower:
                score += 5
        
        # Penalize very generic terms
        generic_terms = ['report', 'overview', 'introduction', 'general', 'main']
        for term in generic_terms:
            if term in title_lower:
                score -= 2
        
        return score

    def _find_parent_sections(self, section_title: str, toc_data: Dict[str, Tuple[int, int]]) -> List[str]:
        """
        Find parent sections for fallback retrieval
        
        Args:
            section_title: The section to find parents for
            toc_data: Full TOC data
            
        Returns:
            List of parent section titles (most specific to least specific)
        """
        if not section_title or not toc_data:
            return []
        
        parents = []
        current_level = self._determine_section_level(section_title)
        
        # Extract base numbering pattern
        decimal_match = re.match(r'^(\d+(?:\.\d+)*)', section_title.strip())
        
        if decimal_match and current_level > 1:
            numbering = decimal_match.group(1)
            parts = numbering.split('.')
            
            # Build parent hierarchy (9.1.2 -> 9.1 -> 9)
            for i in range(len(parts) - 1, 0, -1):
                parent_numbering = '.'.join(parts[:i])
                
                # Find matching section in TOC
                for toc_section in toc_data.keys():
                    if toc_section.strip().startswith(parent_numbering + '.') or toc_section.strip().startswith(parent_numbering + ' '):
                        if toc_section not in parents and toc_section != section_title:
                            parents.append(toc_section)
                            break
        
        # Also look for sections that contain this section's page range
        if section_title in toc_data:
            section_start, section_end = toc_data[section_title]
            
            for other_section, (other_start, other_end) in toc_data.items():
                if (other_section != section_title and 
                    other_start <= section_start and 
                    other_end >= section_end and
                    self._determine_section_level(other_section) < current_level):
                    if other_section not in parents:
                        parents.append(other_section)
        
        return parents

    def _build_hierarchy_path(self, section_title: str, toc_data: Dict[str, Tuple[int, int]]) -> List[str]:
        """
        Build the full hierarchical path for a section
        
        Args:
            section_title: The section to build path for
            toc_data: Full TOC data
            
        Returns:
            List representing full hierarchy path
        """
        if not section_title:
            return []
        
        path = []
        parents = self._find_parent_sections(section_title, toc_data)
        
        # Add parents in order (root to leaf)
        path.extend(reversed(parents))
        path.append(section_title)
        
        return path

    def _create_smart_chunks(self, page_content: str, page_number: int) -> List[Dict[str, Any]]:
        """
        Create 2-3 semantic chunks per page with smart splitting
        
        Args:
            page_content: Text content of the page
            page_number: Page number
            
        Returns:
            List of chunk dictionaries
        """
        words = word_tokenize(page_content)
        word_count = len(words)
        
        # If page is very short, create single chunk
        if word_count <= settings.min_chunk_size:
            return [{
                "content": page_content,
                "word_count": word_count,
                "chunk_type": "single_chunk"
            }]
        
        # Determine optimal number of chunks (2-3 per page)
        if word_count <= settings.chunk_size:
            target_chunks = 2
        elif word_count <= settings.chunk_size * 2:
            target_chunks = 2
        else:
            target_chunks = 3
        
        # Calculate chunk size with overlap
        base_chunk_size = word_count // target_chunks
        overlap_words = min(settings.chunk_overlap, base_chunk_size // 4)
        
        chunks = []
        sentences = sent_tokenize(page_content)
        
        if len(sentences) < target_chunks:
            # If too few sentences, split by word count
            return self._split_by_word_count(page_content, target_chunks, overlap_words)
        
        # Smart sentence-based chunking
        sentences_per_chunk = len(sentences) // target_chunks
        
        for i in range(target_chunks):
            start_sentence = i * sentences_per_chunk
            
            if i == target_chunks - 1:  # Last chunk gets remaining sentences
                end_sentence = len(sentences)
            else:
                end_sentence = (i + 1) * sentences_per_chunk
                
                # Add overlap sentences to non-last chunks
                if i < target_chunks - 1 and end_sentence + 2 < len(sentences):
                    end_sentence += min(2, len(sentences) - end_sentence)
            
            chunk_sentences = sentences[start_sentence:end_sentence]
            chunk_content = ' '.join(chunk_sentences)
            chunk_words = word_tokenize(chunk_content)
            
            # Ensure minimum chunk size
            if len(chunk_words) < settings.min_chunk_size and i > 0:
                # Merge with previous chunk if too small
                chunks[-1]["content"] += " " + chunk_content
                chunks[-1]["word_count"] += len(chunk_words)
                continue
            
            chunk_type = "semantic_chunk"
            if self._contains_table_indicators(chunk_content):
                chunk_type = "table_chunk"
            elif self._contains_list_indicators(chunk_content):
                chunk_type = "list_chunk"
            
            chunks.append({
                "content": chunk_content,
                "word_count": len(chunk_words),
                "chunk_type": chunk_type,
                "has_overlap": i < target_chunks - 1 and overlap_words > 0
            })
        
        return chunks
    
    def _split_by_word_count(self, content: str, target_chunks: int, overlap_words: int) -> List[Dict[str, Any]]:
        """
        Split content by word count when sentence-based splitting isn't suitable
        """
        words = word_tokenize(content)
        total_words = len(words)
        chunk_size = total_words // target_chunks
        
        chunks = []
        for i in range(target_chunks):
            start_idx = i * chunk_size
            
            if i == target_chunks - 1:  # Last chunk gets remaining words
                end_idx = total_words
            else:
                end_idx = (i + 1) * chunk_size + overlap_words
                end_idx = min(end_idx, total_words)
            
            chunk_words = words[start_idx:end_idx]
            chunk_content = ' '.join(chunk_words)
            
            chunks.append({
                "content": chunk_content,
                "word_count": len(chunk_words),
                "chunk_type": "word_split_chunk",
                "has_overlap": i < target_chunks - 1 and overlap_words > 0
            })
        
        return chunks
    
    def _contains_table_indicators(self, content: str) -> bool:
        """Check if content contains table indicators - Balanced detection for financial documents"""
        if not content or len(content.strip()) < 30:
            return False
        
        # Calculate numeric density first
        numeric_chars = len(re.findall(r'\d', content))
        total_chars = len(content)
        numeric_ratio = numeric_chars / total_chars if total_chars > 0 else 0
        
        # STRONG table indicators (immediate classification)
        strong_table_patterns = [
            r'\|\s*[^|]+\s*\|\s*[^|]+\s*\|',  # Multiple pipe separators
            r'\+-+\+',  # ASCII table borders
            r'={3,}',   # Table separator lines
            r'^\s*\|[^|]*\|[^|]*\|',  # Line starting with pipes
        ]
        
        for pattern in strong_table_patterns:
            if re.search(pattern, content, re.MULTILINE):
                return True
        
        # NUMERIC CONTENT with financial indicators
        financial_patterns = [
            r'\b[\$€£¥]\s*[\d,]+(?:\.\d+)?\b',  # Currency amounts
            r'\bEUR\s+[\d,]+\b',  # EUR amounts
            r'\b\d+\.\d+\s*%\b',  # Percentages with decimals
            r'\b\d+\s*%\b',  # Simple percentages
            r'\b\d{1,3}(?:,\d{3})+\b',  # Large formatted numbers
            r'\b\d+\s*(?:million|billion|thousand|k|m|bn)\b',  # Number abbreviations
            r'\b(?:total|sum|average|subtotal)\s*:?\s*[\d,]+\b',  # Totals/sums
            r'\b(?:assets|liabilities|equity|revenue|profit|loss|expenses|costs|budget|forecast)\s*:?\s*[\d,]+\b',  # Financial terms with numbers
            r'\b(?:revenue|profit|margin)\s+\w*\s*(?:to|increased|decreased|improved|from)\s+[\d,]+\b',  # Financial comparisons
            r'\b\d+(?:\.\d+)?\s*(?:million|billion|thousand)\s+EUR\b',  # Specific EUR amounts
        ]
        
        financial_matches = 0
        for pattern in financial_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                financial_matches += 1
        
        # DECISION LOGIC - More balanced
        
        # High numeric density (>18%) + any financial indicators = table
        if numeric_ratio > 0.18 and financial_matches >= 1:
            return True
        
        # Medium numeric density (>12%) + multiple financial indicators = table  
        if numeric_ratio > 0.12 and financial_matches >= 2:
            return True
        
        # Lower numeric density but many financial indicators = table
        if numeric_ratio > 0.08 and financial_matches >= 3:
            return True
        
        # Financial content with some numeric density = table (catch financial narratives)
        if numeric_ratio > 0.05 and financial_matches >= 2:
            return True
        
        # Check for structured label:value patterns
        lines = content.split('\n')
        label_value_lines = 0
        for line in lines:
            # Look for patterns like "Revenue: 1,234" or "Assets 5,000 EUR"
            if re.search(r'\w+\s*:?\s*[\d,]+(?:\.\d+)?\s*(?:EUR|USD|GBP|%)?', line.strip()):
                label_value_lines += 1
        
        # If many lines have label:value structure = table
        if len(lines) >= 3 and label_value_lines >= len(lines) * 0.4:
            return True
        
        # Check for quarter/period data
        period_patterns = [
            r'\b(?:Q[1-4]|H[1-2])\s+\d{4}\b',  # Q1 2023, H1 2023
            r'\b\d{4}\s*[-–]\s*\d{4}\b',  # 2022-2023
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b',  # Month Year
        ]
        
        period_matches = 0
        for pattern in period_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                period_matches += 1
        
        # Periodic data with numbers = likely table
        if period_matches >= 1 and numeric_ratio > 0.12:
            return True
        
        return False
    
    def _contains_list_indicators(self, content: str) -> bool:
        """Check if content contains list indicators"""
        list_patterns = [
            r'^[\s]*[-•*]\s+',     # Bullet points
            r'^[\s]*\d+\.\s+',     # Numbered lists
            r'^[\s]*[a-zA-Z]\.\s+', # Lettered lists
        ]
        
        lines = content.split('\n')
        list_line_count = 0
        
        for line in lines:
            for pattern in list_patterns:
                if re.match(pattern, line):
                    list_line_count += 1
                    break
        
        # If more than 30% of lines are list items
        return list_line_count > len(lines) * 0.3

    def _should_ignore_page(self, page_content: str, page_number: int) -> Dict[str, Any]:
        """
        Determine if a page should be ignored due to poor content quality
        
        Args:
            page_content: Text content of the page
            page_number: Page number
            
        Returns:
            Dictionary with ignore decision and reason
        """
        if not page_content or not page_content.strip():
            return {
                "should_ignore": True,
                "reason": "empty_page",
                "details": "Page contains no text content"
            }
        
        content = page_content.strip()
        word_count = len(content.split())
        line_count = len([line for line in content.split('\n') if line.strip()])
        
        # Check for pages with very little content (likely headers/footers only)
        if word_count < 10:
            return {
                "should_ignore": True,
                "reason": "insufficient_content",
                "details": f"Page has only {word_count} words"
            }
        
        # Check for pages that are mostly numbers (likely page numbers or formatting artifacts)
        words = content.split()
        number_words = sum(1 for word in words if word.replace('.', '').replace(',', '').isdigit())
        if number_words / len(words) > 0.8:
            return {
                "should_ignore": True,
                "reason": "mostly_numbers",
                "details": f"Page is {(number_words/len(words)*100):.1f}% numbers"
            }
        
        # Check for pages with only headers/footers (common patterns)
        header_footer_patterns = [
            r'^\d+\s*$',  # Just page numbers
            r'^page\s+\d+\s*$',  # "Page X"
            r'^annual\s+report.*\d{4}\s*$',  # "Annual Report 2023"
            r'^.*\s+\d{4}\s*$',  # "Company Name 2023"
            r'^\w+\s+\w+\s*$',  # Just two words (likely header)
        ]
        
        content_lower = content.lower()
        for pattern in header_footer_patterns:
            if re.match(pattern, content_lower):
                return {
                    "should_ignore": True,
                    "reason": "header_footer_only",
                    "details": f"Page matches header/footer pattern: {pattern}"
                }
        
        # Check for pages with extremely repetitive content (OCR errors)
        unique_words = set(words)
        if len(unique_words) < len(words) * 0.3 and word_count > 20:
            return {
                "should_ignore": True,
                "reason": "repetitive_content",
                "details": f"Page has {len(unique_words)} unique words out of {len(words)} total"
            }
        
        # Check for pages with too many special characters (OCR errors)
        special_char_count = sum(1 for char in content if not char.isalnum() and char not in ' \n\t.,;:!?-()[]{}')
        if special_char_count / len(content) > 0.3:
            return {
                "should_ignore": True,
                "reason": "ocr_errors",
                "details": f"Page has {(special_char_count/len(content)*100):.1f}% special characters"
            }
        
        # Page seems good
        return {
            "should_ignore": False,
            "reason": "good_quality",
            "details": f"Page has {word_count} words, {line_count} lines"
        }

    def _save_ignored_pages_log(self, document_id: str, ignored_pages: List[Dict[str, Any]]):
        """
        Save a log of ignored pages to a file in the document folder
        
        Args:
            document_id: Document identifier
            ignored_pages: List of ignored page information
        """
        if not ignored_pages or not self._debug_storage_enabled():
            return
        
        
        doc_path = Path("processed_docs") / document_id
        log_file = doc_path / "ignored_pages.json"
        
        log_data = {
            "document_id": document_id,
            "total_ignored": len(ignored_pages),
            "ignored_pages": ignored_pages,
            "summary": {
                "reasons": {},
                "page_numbers": [page["page_number"] for page in ignored_pages]
            }
        }
        
        # Count reasons
        for page in ignored_pages:
            reason = page["reason"]
            log_data["summary"]["reasons"][reason] = log_data["summary"]["reasons"].get(reason, 0) + 1
        
        try:
            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"📋 Saved ignored pages log: {len(ignored_pages)} pages ignored")
            logger.info(f"   Reasons: {dict(log_data['summary']['reasons'])}")
            
        except Exception as e:
            logger.error(f"❌ Failed to save ignored pages log: {e}")

    async def process_document(
        self, 
        document_id: str, 
        docx_content: Optional[bytes] = None,
        pdf_content: Optional[bytes] = None,
        docx_filename: Optional[str] = None,
        pdf_filename: Optional[str] = None,
        filename: str = None,  # For backward compatibility
        file_content: Optional[bytes] = None,  # For backward compatibility
        store_images: bool = False,
        session_id: Optional[str] = None,
        azure_credentials: Optional[dict] = None,
        user_id: Optional[str] = None
    ) -> Dict:
        """
        Process a document through the complete pipeline with robust resource management
        
        Args:
            document_id: Unique identifier for the document
            docx_content: Raw DOCX file content bytes (optional)
            pdf_content: Raw PDF file content bytes (optional)
            docx_filename: Original DOCX filename (optional)
            pdf_filename: Original PDF filename (optional)
            filename: Original filename (for backward compatibility)
            file_content: Raw file content bytes (for backward compatibility)
            store_images: Whether to process and store images (default: False)
            session_id: Optional session identifier for tracking
        
        Returns:
            dict: Processing results and metadata
        """
        logger.info(f"Starting document processing pipeline for {document_id}")
        start_time = time.time()
        
        # Initialize token tracker for this document
        token_tracker = TokenTracker()
        token_tracker.initialize_tracking(document_id)
        
        # Handle backward compatibility and determine processing mode
        if docx_content is not None or pdf_content is not None:
            # New API: separate DOCX and PDF content
            has_docx = docx_content is not None
            has_pdf = pdf_content is not None
            processing_mode = "dual_input" if (has_docx and has_pdf) else ("pdf_only" if has_pdf else "docx_only")
            logger.info(f"Processing mode: {processing_mode} (DOCX: {docx_filename}, PDF: {pdf_filename})")
        else:
            # Backward compatibility: single file input
            if file_content is None or filename is None:
                raise ValueError("Either (docx_content/pdf_content) or (file_content and filename) must be provided")
            
            # Determine file type from filename
            if filename.lower().endswith('.pdf'):
                pdf_content = file_content
                pdf_filename = filename
                has_docx = False
                has_pdf = True
                processing_mode = "pdf_only"
            else:
                docx_content = file_content
                docx_filename = filename
                has_docx = True
                has_pdf = False
                processing_mode = "docx_only"
            
            logger.info(f"Backward compatibility mode: {processing_mode} ({filename})")
        
        # Use cleanup context manager for robust resource management
        with self._cleanup_context():
            try:
                # Create directory structure
                dirs = self._create_directory_structure(document_id)
                logger.info(f"Created directory structure for {document_id}")

                filename_for_metadata = docx_filename or pdf_filename
                version = await self._ensure_document_metadata(
                    dirs["doc_dir"], user_id, filename=filename_for_metadata
                )
                document_title = (
                    (filename_for_metadata or filename or "").replace(".docx", "").replace(".pdf", "").replace("_", " ").strip()
                )
                debug_storage_enabled = self._debug_storage_enabled()
                store_text_contents = settings.store_text_contents and debug_storage_enabled
                persist_csv_tables = settings.store_csv_tables and has_docx and debug_storage_enabled

                # Use temp for processing only; do not persist PDF/Docx in processed_docs
                docx_file_path = None
                pdf_file_path = None
                # Files are processed from temp and not persisted by design.
                # Keep these placeholders explicit for response metadata.
                persisted_docx_path = None
                persisted_pdf_path = None
                if has_docx:
                    docx_file_path = dirs["temp_dir"] / docx_filename
                    with open(docx_file_path, 'wb') as f:
                        f.write(docx_content)
                    logger.info(f"Wrote DOCX to temp for processing: {docx_file_path}")
                if has_pdf:
                    pdf_file_path = dirs["temp_dir"] / pdf_filename
                    with open(pdf_file_path, 'wb') as f:
                        f.write(pdf_content)
                    logger.info(f"Wrote PDF to temp for processing: {pdf_file_path}")
                
                # Determine processing approach
                is_pdf_input = processing_mode in ["pdf_only", "dual_input"]
                
                if is_pdf_input:
                    # Skip conversion - use provided PDF
                    conversion_method = "direct_pdf_upload" if processing_mode == "pdf_only" else "pdf_provided_skip_conversion"
                    pdf_path = pdf_file_path
                    logger.info(f"PDF detected, skipping conversion: {pdf_filename}")
                else:
                    # Convert DOCX to PDF preserving original formatting
                    conversion_method = "unknown"
                    pdf_path = None
                
                # Track temp directory for cleanup
                self._track_temp_dir(dirs["temp_dir"])
                
                if not is_pdf_input:
                    # Only perform conversion for DOCX files
                    # Try LibreOffice first (best quality, preserves formatting)
                    if self._check_libreoffice_available():
                        try:
                            pdf_path = await self._convert_docx_to_pdf_libreoffice(docx_file_path, dirs["temp_dir"])
                            conversion_method = "libreoffice_high_fidelity"
                            logger.info("Used LibreOffice for high-fidelity conversion")
                            
                            # Track PDF for cleanup if it's temporary
                            if pdf_path.parent == dirs["temp_dir"]:
                                self._track_temp_file(pdf_path)
                                
                        except Exception as e:
                            logger.warning(f"LibreOffice conversion failed: {str(e)}")
                            pdf_path = None
                    
                    # Fallback to basic conversion if LibreOffice failed
                    if pdf_path is None:
                        if settings.allow_fallback_conversion:
                            converted_pdf_filename = docx_filename.replace('.docx', '.pdf')
                            pdf_path = dirs["temp_dir"] / converted_pdf_filename
                            self._convert_docx_to_pdf_fallback(docx_file_path, pdf_path)
                            conversion_method = "fallback_basic_text"
                            logger.info("Used fallback conversion method")
                            
                            # Track fallback PDF for cleanup
                            self._track_temp_file(pdf_path)
                        else:
                            logger.error("LibreOffice conversion failed and fallback conversion is disabled. Set ALLOW_FALLBACK_CONVERSION=true to enable fallback.")
                            raise DocumentProcessingError(
                                "Document conversion failed. LibreOffice conversion timed out and fallback conversion is disabled. "
                                "Please try again with a smaller file or enable fallback conversion.",
                                ErrorCode.DOCUMENT_CONVERSION_FAILED,
                                details={"reason": "fallback_disabled", "timeout_seconds": settings.libreoffice_timeout}
                            )
                    
                    # Do not persist converted PDF; keep only for processing
                    persisted_pdf_path = None
                else:
                    # For PDF uploads, use the provided PDF for processing
                    persisted_pdf_path = None
                    logger.info(f"Using provided PDF for processing: {pdf_path}")
                
                # Validate the converted PDF
                pdf_validation = self._validate_pdf_document(pdf_path)
                if not pdf_validation["is_valid"]:
                    raise DocumentProcessingError(
                f"PDF validation failed: {pdf_validation.get('error', 'Unknown error')}",
                ErrorCode.DOCUMENT_VALIDATION_FAILED,
                {"validation_result": pdf_validation}
            )
                
                # Extract tables to CSV files (only if enabled and DOCX is available)
                table_extraction_stats = {"tables_extracted": 0, "total_cells": 0}
                if settings.store_csv_tables and has_docx:
                    table_extraction_stats = self._extract_tables_to_csv(docx_file_path, dirs["tables_dir"])
                    logger.info("Table extraction completed")
                elif not has_docx:
                    logger.info("CSV table extraction skipped - no DOCX file available (table extraction requires DOCX)")
                else:
                    logger.info("CSV table extraction skipped (store_csv_tables=False)")
                
                # Extract text and REAL page images from the PDF (text extraction controlled by flag)
                extraction_stats = self._extract_text_and_images_from_pdf(
                    pdf_path, dirs["contents_dir"], dirs["images_dir"], store_images, store_text=store_text_contents
                )
                logger.info(f"Text/image extraction completed with stats: {extraction_stats}")
                
                # Extract TOC from PDF (fallback to DOCX headings if PDF has no outline)
                self._extract_toc_to_json(
                    pdf_path, dirs["original_dir"],
                    docx_path=docx_file_path if has_docx else None
                )
                
                # Perform intelligent chunking using section awareness
                page_contents = getattr(self, '_temp_page_contents', None)
                chunking_stats = self._chunk_document_content(dirs["contents_dir"], dirs["chunks_dir"], page_contents)
                logger.info(f"Chunking completed with stats: {chunking_stats}")
                
                # Clean up temporary page contents from memory
                if hasattr(self, '_temp_page_contents'):
                    delattr(self, '_temp_page_contents')
                
                # Process vector embeddings and store in Qdrant (with retry)
                filename_for_embeddings = filename or filename_for_metadata
                vector_stats = await self._process_vector_embeddings(
                    document_id=document_id,
                    chunks_dir=dirs["chunks_dir"],
                    filename=filename_for_embeddings,
                    session_id=session_id,
                    user_id=user_id,
                    version=version,
                )
                logger.info(f"Vector embedding processing completed with stats: {vector_stats}")

                # Extract table metadata (Phase 5: page numbers and context) if DOCX and PDF are available
                # PDF can be either uploaded or generated from DOCX conversion
                metadata_stats = {"metadata_extracted": 0, "tables_matched": 0}
                if has_docx and pdf_path and pdf_path.exists():
                    metadata_stats = self._extract_table_metadata(
                        document_id, docx_file_path, pdf_path, dirs["tables_dir"], dirs["metadata_dir"], session_id
                    )
                    logger.info(f"Table metadata extraction completed with stats: {metadata_stats}")
                else:
                    logger.info("DOCX and PDF required for metadata extraction - skipping")

                # Process table summaries using LLM (enhanced with metadata in Phase 6)
                table_stats = await self._process_table_summaries(
                    document_id, dirs["tables_dir"], session_id, azure_credentials, token_tracker,
                    user_id=user_id, version=version, document_title=document_title or None
                )
                logger.info(f"Table summarization completed with stats: {table_stats}")

                # Document is now ready for semantic search using Qdrant vector database
                logger.info("Document processing completed - ready for semantic search queries")
                
                # Get token usage summary
                token_summary = token_tracker.get_session_summary()
                
                # Save token usage to file
                token_tracker.save_usage(document_id)
                
                # Prepare result metadata
                result = {
                    "document_id": document_id,
                    "processing_mode": processing_mode,
                    "processing_status": "completed",
                    "conversion_method": conversion_method,
                    "conversion_skipped": is_pdf_input,
                    "store_images_enabled": store_images,
                    "store_csv_tables_enabled": persist_csv_tables,
                    "store_text_contents_enabled": store_text_contents,
                    "directories": {
                        "original": str(dirs["original_dir"]),
                        "contents": str(dirs["contents_dir"]),
                        "images": str(dirs["images_dir"]),
                        "tables": str(dirs["tables_dir"]),
                        "chunks": str(dirs["chunks_dir"])
                    },
                    "pdf_validation": pdf_validation,
                    "extraction_stats": extraction_stats,
                    "table_extraction_stats": table_extraction_stats,
                    "chunking_stats": chunking_stats,
                    "vector_stats": vector_stats,
                    "table_summary_stats": table_stats,
                    "token_usage": {
                        "input_tokens": token_summary.get("input_tokens", 0),
                        "output_tokens": token_summary.get("output_tokens", 0),
                        "total_cost": round(token_summary.get("cost", 0.0), 6)
                    },
                    "files_created": {
                        "docx_file": str(persisted_docx_path) if persisted_docx_path else None,
                        "pdf_file": str(persisted_pdf_path) if persisted_pdf_path else None,
                        "processed_pdf": str(persisted_pdf_path) if persisted_pdf_path else None,
                        "text_files": extraction_stats["extracted_pages"] if store_text_contents else 0,
                        "image_files": extraction_stats["extracted_images"] if store_images else 0,
                        "csv_files": table_extraction_stats["tables_extracted"] if persist_csv_tables else 0,
                        "chunk_files": chunking_stats["chunks_created"] if debug_storage_enabled else 0
                    },
                    "input_files": {
                        "docx_filename": docx_filename,
                        "pdf_filename": pdf_filename,
                        "docx_size_bytes": len(docx_content) if docx_content else None,
                        "pdf_size_bytes": len(pdf_content) if pdf_content else None
                    },
                    "image_quality": "high_fidelity_300dpi" if ((conversion_method in ["libreoffice_high_fidelity", "direct_pdf_upload", "pdf_provided_skip_conversion"]) and store_images) else ("basic_text_only" if store_images else "no_images_stored"),
                    "collection_stats": stats_service.generate_collection_stats(dirs["base_dir"])
                }
                
                logger.info(f"Document processing completed successfully for {document_id}")
                
                # Save metadata JSON to file for later retrieval
                try:
                    metadata_file = dirs["base_dir"] / "metadata.json"
                    with open(metadata_file, 'w', encoding='utf-8') as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)
                    logger.info(f"Document metadata saved to {metadata_file}")
                except Exception as e:
                    logger.warning(f"Failed to save metadata JSON: {str(e)}")

                self._prune_non_debug_artifacts(dirs["base_dir"], keep_images=store_images)
                
                processing_time = time.time() - start_time

                # Add processing time to result
                result["processing_time"] = round(processing_time, 2)

                # Remove csv_files_created from API response as requested
                if "csv_files_created" in result:
                    del result["csv_files_created"]

                return result
                
            except Exception as e:
                logger.error(f"Document processing failed for {document_id}: {str(e)}", exc_info=True)
                
                # Clean up on failure - the context manager will handle temp files
                try:
                    doc_dir = self.base_dir / document_id
                    if doc_dir.exists():
                        shutil.rmtree(doc_dir)
                        logger.info(f"Cleaned up failed processing directory: {doc_dir}")
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up directory: {cleanup_error}")
                
                raise DocumentProcessingError(
                f"Document processing failed: {str(e)}",
                ErrorCode.DOCUMENT_PROCESSING_FAILED,
                {"document_id": document_id, "filename": filename, "original_error": str(e)}
            )
            # Cleanup context manager ensures temp files are cleaned up even if exceptions occur

    def _validate_vector_upload_stats(
        self, document_id: str, vector_stats: Dict[str, Any]
    ) -> None:
        """
        Validate that vector upload produced usable results. Raises DocumentProcessingError
        if stats indicate incomplete or failed upload (so tenacity can retry).
        """
        embeddings_created = vector_stats.get("embeddings_created", 0)
        chunks_processed = vector_stats.get("chunks_processed", 0)
        vector_error = vector_stats.get("error")
        collection_stats = vector_stats.get("collection_stats") or {}
        points_count = (
            collection_stats.get("points_count")
            or collection_stats.get("vectors_count")
            or 0
        )
        if vector_error or embeddings_created <= 0 or chunks_processed <= 0 or points_count <= 0:
            raise DocumentProcessingError(
                "Vector upload incomplete or failed. Document is not searchable.",
                ErrorCode.VECTOR_STORE_ERROR,
                {
                    "document_id": document_id,
                    "embeddings_created": embeddings_created,
                    "chunks_processed": chunks_processed,
                    "points_count": points_count,
                    "vector_error": vector_error,
                },
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception(
            lambda e: (
                not isinstance(e, DocumentProcessingError)
                or e.error_code
                not in (ErrorCode.MISSING_REQUIRED_FIELD, ErrorCode.FILE_NOT_FOUND)
            )
        ),
        reraise=True,
    )
    async def _process_vector_embeddings(
        self,
        document_id: str,
        chunks_dir: Path,
        filename: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        version: int = 1
    ) -> Dict[str, Any]:
        """
        Process vector embeddings for document chunks and store in Qdrant

        Args:
            document_id: Unique document identifier
            chunks_dir: Directory containing chunk files
            filename: Original filename for context
            session_id: Optional session identifier for tracking
            user_id: Optional user ID for multi-tenant collection naming
            version: Document version for payload and point IDs

        Returns:
            Dictionary with vector processing statistics
        """
        logger.info(f"Starting vector embedding processing for document {document_id}")

        try:
            # Initialize vector service using singleton pattern
            vector_service = get_vector_service()
            # Use multi-tenant collection per user when user_id is available,
            # otherwise fall back to a document-scoped collection so that the
            # name is deterministic from the document_id alone.
            document_collection_name = (
                f"iris_doc_{user_id}" if user_id else f"iris_doc_{document_id}"
            )
            vector_service.create_collection(collection_name=document_collection_name, optimize_for_search=True)

            try:
                vector_service.delete_document_points(document_id, collection_name=document_collection_name)
                logger.info(f"Cleaned up existing vectors for document {document_id}")
            except Exception as cleanup_error:
                logger.warning(f"Failed to cleanup existing vectors (might not exist): {str(cleanup_error)}")

            # Load chunk index
            chunks_index_file = chunks_dir / "chunks_index.json"
            if not chunks_index_file.exists():
                raise DocumentProcessingError(
                f"Chunks index file not found: {chunks_index_file}",
                ErrorCode.FILE_NOT_FOUND,
                {"expected_file": str(chunks_index_file), "chunks_dir": str(chunks_dir)}
            )

            with open(chunks_index_file, 'r', encoding='utf-8') as f:
                chunks_index = json.load(f)

            chunks_data = chunks_index.get('chunks', [])
            if not chunks_data:
                raise DocumentProcessingError(
                    "No chunks found in index",
                    ErrorCode.VECTOR_STORE_ERROR,
                    {"document_id": document_id, "chunks_dir": str(chunks_dir)},
                )

            logger.info(f"Found {len(chunks_data)} chunks to process")

            # Extract document title from filename for context
            document_title = filename.replace('.docx', '').replace('_', ' ').strip()

            # Process embeddings and store in Qdrant (using document-specific collection)
            success = await vector_service.upsert_points(
                document_id=document_id,
                chunks=chunks_data,
                collection_name=document_collection_name,
                document_title=document_title,
                version=version
            )

            if success:
                # Get collection stats for verification
                collection_stats = vector_service.get_collection_stats(collection_name=document_collection_name)

                stats = {
                    "embeddings_created": len(chunks_data),
                    "chunks_processed": len(chunks_data),
                    "document_title": document_title,
                    "collection_name": document_collection_name,
                    "collection_stats": collection_stats,
                    "embedding_model": settings.embedding_model_name,
                    "embedding_dimension": settings.embedding_dimension
                }
                self._validate_vector_upload_stats(document_id, stats)
                logger.info(f"Successfully created {len(chunks_data)} embeddings for document {document_id} in collection {document_collection_name}")
                return stats
            else:
                raise DocumentProcessingError(
                    "Failed to upsert embeddings to Qdrant",
                    ErrorCode.VECTOR_STORE_ERROR,
                    {"document_id": document_id, "chunks_count": len(chunks_data)}
                )

        except DocumentProcessingError:
            raise
        except Exception as e:
            logger.error(f"Error in vector embedding processing: {str(e)}", exc_info=True)
            try:
                vs = get_vector_service()
                doc_coll = f"iris_doc_{user_id}" if user_id else f"iris_doc_{document_id}"
                collection_stats = vs.get_collection_stats(collection_name=doc_coll)
                if collection_stats.get("vectors_count", 0) == 0 and collection_stats.get("error") is None:
                    vs.delete_collection(doc_coll)
            except Exception as cleanup_err:
                logger.warning(f"Could not cleanup empty doc collection: {cleanup_err}")
            raise DocumentProcessingError(
                "Vector upload failed. Will retry.",
                ErrorCode.VECTOR_STORE_ERROR,
                {"document_id": document_id, "original_error": str(e)},
            )

    def _calculate_dynamic_batch_size(self, tables_data: List[Dict[str, Any]]) -> int:
        """
        Calculate dynamic batch size based on table content size to optimize token usage.
        
        Args:
            tables_data: List of table data dictionaries
            
        Returns:
            Optimal batch size for processing
        """
        if not tables_data:
            return settings.table_batch_size_default
        
        # Calculate average content size across all tables
        total_chars = sum(len(table['content']) for table in tables_data)
        avg_chars_per_table = total_chars / len(tables_data)
        
        # Estimate tokens per table (1 token ≈ 4 chars)
        avg_tokens_per_table = avg_chars_per_table / settings.table_batch_chars_per_token
        
        # Calculate how many tables can fit within token limit
        if avg_tokens_per_table > 0:
            optimal_batch_size = int(settings.table_batch_max_tokens / avg_tokens_per_table)
        else:
            optimal_batch_size = settings.table_batch_size_max
        
        # Clamp between reasonable bounds
        batch_size = max(1, min(optimal_batch_size, settings.table_batch_size_max))
        
        # Ensure minimum batch size for small tables
        if batch_size < settings.table_batch_size_default and avg_tokens_per_table < 100:
            batch_size = min(settings.table_batch_size_max, settings.table_batch_size_default * 2)
        
        logger.info(f"Dynamic batch sizing: avg_chars_per_table={avg_chars_per_table:.0f}, "
                   f"avg_tokens_per_table={avg_tokens_per_table:.0f}, batch_size={batch_size}")
        
        return batch_size

    async def _process_table_summaries(
        self,
        document_id: str,
        tables_dir: Path,
        session_id: Optional[str] = None,
        azure_credentials: Optional[dict] = None,
        token_tracker: Optional[TokenTracker] = None,
        user_id: Optional[str] = None,
        version: int = 1,
        document_title: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process table summaries using LLM and store in Qdrant

        Args:
            document_id: Unique document identifier
            tables_dir: Directory containing table CSV files
            session_id: Optional session identifier for tracking
            user_id: Optional user ID for multi-tenant collection naming
            version: Document version for payload and point IDs
            document_title: Document title (from filename) for iris_tables payload

        Returns:
            Dictionary with table processing statistics
        """
        logger.info(f"Starting table summarization processing for document {document_id}")

        try:
            # Initialize AsyncOpenAI client based on LLM provider
            if settings.llm_provider == "azure":
                # Azure OpenAI client - use provided credentials or fall back to env
                if azure_credentials and azure_credentials.get("api_key") and azure_credentials.get("endpoint"):
                    api_key = azure_credentials["api_key"]
                    base_url = azure_credentials["endpoint"]
                else:
                    api_key = settings.azure_openai_api_key
                    base_url = settings.azure_openai_base_url
                
                openai_client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=f"{base_url}/openai/v1/"
                )
                # Use deployment name as model for Azure
                model_name = settings.azure_openai_deployment or settings.table_processing_model
            else:
                # OpenRouter client (fallback)
                openai_client = AsyncOpenAI(
                    api_key=settings.openrouter_api_key,
                    base_url=settings.openrouter_base_url
                )
                model_name = settings.table_processing_model

            # Initialize vector service using singleton pattern
            vector_service = get_vector_service()
            # Use multi-tenant collection per user when user_id is available,
            # otherwise fall back to a document-scoped collection so that the
            # name is deterministic from the document_id alone.
            table_collection_name = (
                f"iris_tables_{user_id}" if user_id else f"iris_tables_{document_id}"
            )

            vector_service.create_collection(collection_name=table_collection_name, optimize_for_search=True)

            # Collect all table CSV files
            table_files = sorted(tables_dir.glob("table_*.csv"))
            if not table_files:
                logger.info("No table CSV files found - skipping table summarization")
                return {"tables_processed": 0, "summaries_created": 0, "batches_processed": 0, "tables_skipped": 0}

            logger.info(f"Found {len(table_files)} table CSV files to process")

            # Create skipped tables folder
            skipped_tables_dir = tables_dir / "skipped"
            skipped_tables_dir.mkdir(exist_ok=True)
            
            # Collect table data and filter out tables with only 1 row or 1 column
            tables_data = []
            skipped_tables = []
            
            for table_file in table_files:
                try:
                    # Extract table number from filename (e.g., "table_1.csv" -> "T1")
                    table_match = re.search(r'table_(\d+)\.csv', table_file.name)
                    if not table_match:
                        continue

                    table_num = table_match.group(1)
                    table_id = f"T{table_num}"

                    # Read CSV content
                    df = pd.read_csv(table_file, encoding='utf-8')
                    row_count = len(df)
                    col_count = len(df.columns)
                    
                    # Skip tables with only 1 row or 1 column (likely headers or empty tables)
                    if row_count <= 1 or col_count <= 1:
                        logger.debug(f"⏭️  Skipping table {table_id} - insufficient data (rows: {row_count}, cols: {col_count})")
                        
                        # Move table to skipped folder
                        skipped_file_path = skipped_tables_dir / table_file.name
                        try:
                            shutil.move(str(table_file), str(skipped_file_path))
                            skipped_tables.append({
                                "table_id": table_id,
                                "reason": f"Insufficient data: {row_count} rows, {col_count} columns",
                                "original_path": str(table_file),
                                "skipped_path": str(skipped_file_path)
                            })
                            logger.debug(f"Moved {table_file.name} to skipped folder")
                        except Exception as move_error:
                            logger.warning(f"Failed to move {table_file.name} to skipped folder: {move_error}")
                        
                        continue  # Skip this table from processing
                    
                    # Extract enhanced header information using the enhanced table processor
                    enhanced_processor = EnhancedTableProcessor()
                    header_info = enhanced_processor._extract_header_information(df, {})
                    
                    # Format table content with headers for Qdrant storage
                    table_content = enhanced_processor.format_table_content(df, include_headers=True)

                    tables_data.append({
                        "table_id": table_id,
                        "file_path": table_file,
                        "content": table_content,
                        "row_count": row_count,
                        "col_count": col_count,
                        "Index_col": header_info['header_col'],  # Add column headers
                        "Index_row": header_info['header_row']   # Add row headers
                    })

                except Exception as e:
                    logger.warning(f"Error reading table file {table_file}: {str(e)}")
                    continue

            # Log filtering results
            if skipped_tables:
                logger.info(f"📋 Skipped {len(skipped_tables)} tables with insufficient data (1 row or 1 column)")
                for skipped in skipped_tables:
                    logger.debug(f"  - {skipped['table_id']}: {skipped['reason']}")
            
            if not tables_data:
                logger.error(f"❌ No valid table data found despite having {len(table_files)} table files ({len(skipped_tables)} skipped)")
                return {"tables_processed": 0, "summaries_created": 0, "batches_processed": 0, "tables_skipped": len(skipped_tables)}

            # Calculate dynamic batch size based on content size
            batch_size = self._calculate_dynamic_batch_size(tables_data)
            table_batches = [tables_data[i:i + batch_size] for i in range(0, len(tables_data), batch_size)]

            logger.info(f"Processing {len(table_batches)} batches of tables (batch_size={batch_size}, model={settings.table_processing_model})")

            summaries_created = 0
            batches_processed = 0
            all_table_metadata = {}  # Collect all table metadata for JSON saving

            # Initialize shared variables for parallel processing
            metadata_extractor = TableMetadataExtractor()
            doc_dir = Path("processed_docs") / document_id
            metadata_dir = doc_dir / "metadata"

            # Async helper function to process a single batch
            async def _process_table_batch(
                batch_idx: int,
                batch: List[Dict[str, Any]],
                openai_client,
                model_name: str,
                document_id: str,
                table_collection_name: str,
                vector_service
            ) -> Tuple[int, Dict[str, Any], int, Dict[str, Any]]:
                """
                Process a single batch of tables asynchronously.

                Returns:
                    Tuple of (summaries_created, batch_metadata, error_count, llm_json_response)
                """
                summaries_created = 0
                batch_metadata = {}
                error_count = 0
                llm_json_response = {}

                try:
                    logger.info(f"Processing batch {batch_idx + 1}/{len(table_batches)} with {len(batch)} tables")

                    # Prepare batch content for LLM with full page data (Phase 7)
                    batch_content = ""

                    for table in batch:
                        table_id = table['table_id']
                        batch_content += f"\n\n--- {table_id} ---\n"
                        batch_content += f"Rows: {table['row_count']}, Columns: {table['col_count']}\n"

                        # Load metadata and use full page content (Phase 7 enhancement)
                        try:
                            metadata = metadata_extractor.load_table_metadata(table_id, metadata_dir)
                            if metadata and metadata.page_number is not None:
                                batch_content += f"Page: {metadata.page_number}\n"
                                if metadata.cannot_identify:
                                    batch_content += "Note: Page identification uncertain - data_category may be 'cannot_identify'\n"
                                if metadata.page_content:
                                    # Truncate page content to reasonable length for LLM
                                    page_content = metadata.page_content[:2000] + "..." if len(metadata.page_content) > 2000 else metadata.page_content
                                    batch_content += f"Full Page Content:\n{page_content}\n"
                                else:
                                    # Fallback to individual table content if page content not available
                                    batch_content += f"Content:\n{table['content']}\n"
                            else:
                                # No metadata available - use individual table content
                                batch_content += f"Content:\n{table['content']}\n"
                        except Exception as e:
                            # Metadata not available or error loading - use individual table content
                            logger.debug(f"No metadata available for table {table_id}: {e}")
                            batch_content += f"Content:\n{table['content']}\n"

                    # Get table summarization prompt from prompts.py
                    prompt = get_table_summarization_prompt().format(batch_content=batch_content)

                    # Make async LLM call
                    logger.debug(f"Making async LLM call with model: {model_name}")
                    record_outgoing_chat_completion("document_processor:table_summarization_batch")
                    response = await openai_client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": "You are a helpful assistant that analyzes tables and provides concise summaries. Always return valid JSON."
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.2,
                        response_format={"type": "json_object"}
                    )
                    logger.debug(f"LLM response received for batch {batch_idx + 1}")
                    
                    # Track token usage
                    if token_tracker and hasattr(response, 'usage') and response.usage:
                        usage_data = {
                            "prompt_tokens": response.usage.prompt_tokens or 0,
                            "completion_tokens": response.usage.completion_tokens or 0,
                            "total_tokens": response.usage.total_tokens or 0
                        }
                        token_tracker.track_usage(model_name, usage_data, "table_summarization")

                    # Extract JSON response
                    raw_llm_response = response.choices[0].message.content.strip()
                    llm_response = raw_llm_response

                    # Parse JSON response
                    try:
                        # Clean up response if it has markdown formatting
                        if llm_response.startswith("```json"):
                            llm_response = llm_response.replace("```json", "").replace("```", "").strip()
                        elif llm_response.startswith("```"):
                            llm_response = llm_response.replace("```", "").strip()

                        summaries = json.loads(llm_response)
                        llm_json_response = summaries  # Store parsed JSON response for return
                        logger.debug(f"Successfully parsed JSON response with {len(summaries)} table summaries")

                        # Process tables concurrently within this batch for optimal performance
                        async def _process_single_table(table: Dict[str, Any]) -> Tuple[str, Dict[str, Any], bool, int]:
                            """
                            Process a single table asynchronously.

                            Returns:
                                Tuple of (table_id, metadata_entry, success, error_count_increment)
                            """
                            table_id = table['table_id']
                            logger.debug(f"Processing table {table_id} from batch {batch_idx + 1}")

                            if table_id not in summaries:
                                logger.warning(f"❌ Table {table_id} not found in LLM response summaries")
                                return table_id, {}, False, 1

                            table_metadata = summaries[table_id]

                            # Process structured metadata (dict format only)
                            if not isinstance(table_metadata, dict):
                                # Unexpected format - log error and skip
                                logger.error(f"Unexpected table metadata format for table {table_id}: {type(table_metadata)}. Expected dict, got {table_metadata}")
                                return table_id, {}, False, 1

                            # Structured metadata format
                            description = table_metadata.get("description", "Table data")
                            table_type = table_metadata.get("type", "Other")
                            should_store = True  # Always store all tables
                            data_category = table_metadata.get("data_category", None)  # standalone/consolidated/not_applicable
                            units = table_metadata.get("units", "not_specified")  # units field from LLM

                            # Apply dimension-based filtering for small tables
                            table_cells = table['row_count'] * table['col_count']

                            # Check if table is priority before discarding small tables
                            is_priority_table = table_type.lower() in ["p&l", "balance sheet", "profit & loss", "profit and loss", "cash flow", "financial statement"]

                            if table_cells < settings.min_table_cells_threshold:
                                if is_priority_table:
                                    # Keep priority tables even if small - ensure they are stored
                                    logger.info(f"💰 Keeping priority table {table_id} ({table_cells} cells) of type '{table_type}' - will store in Qdrant")
                                    should_store = True  # Force store for priority tables
                                else:
                                    # Non-priority small tables become Misc
                                    logger.debug(f"📏 Table {table_id} has only {table_cells} cells (< 25 threshold), forcing classification to 'Misc' (was '{table_type}')")
                                    table_type = "Misc"

                            # Check if page identification failed and override data_category
                            try:
                                metadata_obj = metadata_extractor.load_table_metadata(table_id, metadata_dir)
                                if metadata_obj and metadata_obj.cannot_identify:
                                    data_category = "cannot_identify"
                                    logger.info(f"Setting data_category to 'cannot_identify' for table {table_id} due to uncertain page identification")
                            except Exception as e:
                                logger.debug(f"Could not check cannot_identify flag for table {table_id}: {e}")

                            # Load full metadata from metadata extractor (Phase 6)
                            page_number = None
                            full_metadata = None
                            try:
                                metadata_obj = metadata_extractor.load_table_metadata(table_id, metadata_dir)
                                if metadata_obj:
                                    page_number = metadata_obj.page_number
                                    # Convert to dict to get all real metadata fields
                                    full_metadata = metadata_obj.to_dict()
                            except Exception as e:
                                logger.debug(f"Could not load metadata for table {table_id}: {e}")

                            # Prepare data for Qdrant storage with enhanced metadata (Phase 6)
                            table_point = {
                                "table_id": table_id,
                                "content": table['content'],
                                "about": description,
                                "table_type": table_type,
                                "document_id": document_id,
                                "row_count": table['row_count'],
                                "col_count": table['col_count'],
                                "Index_col": table.get('Index_col', []),  # Add column headers
                                "Index_row": table.get('Index_row', []),  # Add row headers
                                "is_priority": table_type.lower() in ["p&l", "balance sheet", "profit & loss", "profit and loss"],
                                "page_number": page_number,  # Phase 6: Add page number
                                "data_category": data_category,  # Phase 6: Add data category classification
                                "units": units  # Add units field
                            }
                            if document_title is not None:
                                table_point["document_title"] = document_title

                            # Store table metadata for quick access (include real metadata fields)
                            table_metadata_entry = {
                                "table_id": table_id,
                                "about": description,
                                "table_type": table_type,
                                "row_count": table['row_count'],
                                "col_count": table['col_count'],
                                "Index_col": table.get('Index_col', []),  # Add column headers to metadata
                                "Index_row": table.get('Index_row', []),  # Add row headers to metadata
                                "is_priority": table_type.lower() in ["p&l", "balance sheet", "profit & loss", "profit and loss"],
                                "page_number": page_number,  # Phase 6: Add page number
                                "data_category": data_category,  # Phase 6: Add data category classification
                                "units": units  # Add units field
                            }

                            # Add real metadata fields if available (page_content, context_above, context_below, bbox, etc.)
                            if full_metadata:
                                # Add all real metadata fields
                                for key, value in full_metadata.items():
                                    if key not in table_metadata_entry:  # Don't overwrite existing fields
                                        table_metadata_entry[key] = value

                            # Store in Qdrant (using async upsert method for concurrent processing)
                            success = await vector_service.upsert_table_point(
                                document_id=document_id,
                                table_data=table_point,
                                collection_name=table_collection_name,
                                version=version
                            )

                            if success:
                                logger.debug(f"✅ Stored summary for table {table_id}: {description[:50]}...")
                                return table_id, table_metadata_entry, True, 0
                            else:
                                logger.warning(f"❌ Failed to store summary for table {table_id}")
                                return table_id, {}, False, 1

                        # Process all tables in this batch concurrently
                        table_tasks = [_process_single_table(table) for table in batch]
                        table_results = await asyncio.gather(*table_tasks, return_exceptions=True)

                        # Process results and update counters
                        batch_summaries_created = 0
                        batch_error_count = 0

                        for result in table_results:
                            if isinstance(result, Exception):
                                logger.error(f"❌ Exception processing table in batch {batch_idx + 1}: {result}")
                                batch_error_count += 1
                                continue

                            table_id, metadata_entry, success, error_increment = result
                            batch_error_count += error_increment

                            if success and metadata_entry:
                                batch_metadata[table_id] = metadata_entry
                                batch_summaries_created += 1  # Always count as created since we store everything

                        summaries_created = batch_summaries_created
                        error_count = batch_error_count

                        logger.debug(f"Successfully processed batch {batch_idx + 1}/{len(table_batches)}")

                    except json.JSONDecodeError as e:
                        logger.error(f"❌ JSON parsing error in table summary processing: {str(e)}")
                        logger.error(f"Raw LLM response: {llm_response}")
                        logger.warning(f"Skipping batch {batch_idx + 1} of {len(batch)} tables due to JSON parsing error")
                        error_count += len(batch)
                    except Exception as e:
                        logger.error(f"❌ Error processing batch {batch_idx + 1}: {str(e)}")
                        error_count += len(batch)

                except Exception as e:
                    if is_likely_rate_limit_error(e):
                        log_rate_limit_context(
                            f"document_processor:table_batch_{batch_idx + 1}", e
                        )
                    logger.error(f"❌ Critical error processing batch {batch_idx + 1}: {str(e)}")
                    error_count += len(batch)

                return summaries_created, batch_metadata, error_count, llm_json_response

            # Process batches in parallel with concurrency control
            # Limit concurrent requests to avoid overwhelming the API (default: 5 concurrent requests)
            max_concurrent_batches = getattr(settings, 'max_concurrent_table_batches', 50)
            logger.info(f"Processing {len(table_batches)} batches with max {max_concurrent_batches} concurrent requests")

            # Create semaphore for concurrency control
            semaphore = asyncio.Semaphore(max_concurrent_batches)

            async def _process_batch_with_semaphore(batch_idx: int, batch: List[Dict[str, Any]]) -> Tuple[int, Dict[str, Any], int, Dict[str, Any]]:
                async with semaphore:
                    return await _process_table_batch(
                        batch_idx, batch, openai_client, model_name, document_id,
                        table_collection_name, vector_service
                    )

            # Process all batches in parallel
            batch_tasks = [
                _process_batch_with_semaphore(batch_idx, batch)
                for batch_idx, batch in enumerate(table_batches)
            ]

            # Wait for all batches to complete
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)

            # Process results and aggregate statistics
            summaries_created = 0
            batches_processed = 0
            total_errors = 0
            llm_responses = []

            for batch_idx, result in enumerate(batch_results):
                if isinstance(result, Exception):
                    logger.error(f"❌ Batch {batch_idx + 1} failed with exception: {str(result)}")
                    total_errors += len(table_batches[batch_idx])
                    continue

                batch_summaries, batch_metadata, batch_errors, batch_llm_json_response = result
                summaries_created += batch_summaries
                all_table_metadata.update(batch_metadata)
                total_errors += batch_errors
                batches_processed += 1

                # Store LLM JSON response for reference
                if batch_llm_json_response:
                    llm_responses.append({
                        "batch_idx": batch_idx,
                        "response": batch_llm_json_response,
                        "tables_count": len(table_batches[batch_idx]),
                        "timestamp": datetime.now().isoformat()
                    })

            logger.info(f"Parallel processing completed: {batches_processed}/{len(table_batches)} batches processed, "
                       f"{summaries_created} summaries created, {total_errors} errors")

            # Get final collection stats
            collection_stats = vector_service.get_collection_stats(collection_name=table_collection_name)

            # Save table metadata to JSON file for quick access
            try:
                doc_dir = Path("processed_docs") / document_id
                table_metadata_file = doc_dir / "table_metadata.json"
                with open(table_metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(all_table_metadata, f, indent=2, ensure_ascii=False)
                logger.info(f"Table metadata saved to {table_metadata_file} ({len(all_table_metadata)} tables)")
            except Exception as e:
                logger.warning(f"Failed to save table metadata JSON: {str(e)}")

            # Save LLM batch responses for reference
            try:
                llm_responses_file = doc_dir / "llm_batch_responses.json"
                with open(llm_responses_file, 'w', encoding='utf-8') as f:
                    json.dump(llm_responses, f, indent=2, ensure_ascii=False)
                logger.info(f"LLM batch responses saved to {llm_responses_file} ({len(llm_responses)} responses)")
            except Exception as e:
                logger.warning(f"Failed to save LLM batch responses JSON: {str(e)}")

            stats = {
                "tables_processed": len(tables_data),
                "summaries_created": summaries_created,
                "batches_processed": batches_processed,
                "tables_skipped": len(skipped_tables),
                "table_collection_name": table_collection_name,
                "collection_stats": collection_stats,
                "llm_model": settings.table_processing_model,
                "batch_size_used": batch_size
            }

            if summaries_created == 0:
                logger.error(f"❌ Table summarization FAILED: {summaries_created}/{len(tables_data)} summaries created")
            else:
                logger.info(f"✅ Table summarization completed: {summaries_created}/{len(tables_data)} summaries created")
            return stats

        except Exception as e:
            logger.error(f"Error in table summarization processing: {str(e)}", exc_info=True)
            try:
                vs = get_vector_service()
                table_coll = f"iris_tables_{user_id}" if user_id else f"iris_tables_{document_id}"
                collection_stats = vs.get_collection_stats(collection_name=table_coll)
                if collection_stats.get("vectors_count", 0) == 0 and collection_stats.get("error") is None:
                    vs.delete_collection(table_coll)
            except Exception as cleanup_err:
                logger.warning(f"Could not cleanup empty table collection: {cleanup_err}")
            return {
                "tables_processed": 0,
                "summaries_created": 0,
                "batches_processed": 0,
                "error": str(e)
            }

    def _extract_toc_from_pdf_text(
        self, pdf_path: Path
    ) -> Dict[str, Tuple[int, int]]:
        """
        Build TOC by parsing the TABLE OF CONTENTS page directly from PDF text.
        This is tailored for filings where the TOC shows titles and page numbers
        as separate lines aligned in a table.
        """
        toc_entries: List[Tuple[str, int]] = []
        try:
            doc = fitz.open(pdf_path)
            last_page = len(doc)

            toc_page_idx = None
            max_scan_pages = min(10, last_page)
            for page_idx in range(max_scan_pages):
                page = doc[page_idx]
                text = page.get_text("text")
                if "TABLE OF CONTENTS" in text.upper():
                    toc_page_idx = page_idx
                    logger.info(f"Detected TABLE OF CONTENTS on PDF page {page_idx + 1}")
                    break

            if toc_page_idx is None:
                doc.close()
                return {}

            started = False
            pending_title: Optional[str] = None
            lines = doc[toc_page_idx].get_text("text").splitlines()

            for line in lines:
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                if "TABLE OF CONTENTS" in line_stripped.upper():
                    started = True
                    pending_title = None
                    continue
                if not started:
                    continue
                if re.fullmatch(r"\d+", line_stripped):
                    if pending_title:
                        page_no = int(line_stripped)
                        toc_entries.append((pending_title, page_no))
                        pending_title = None
                    continue
                pending_title = line_stripped

            doc.close()

            if not toc_entries:
                return {}

            toc_dict: Dict[str, Tuple[int, int]] = {}
            for i, (title, page_start) in enumerate(toc_entries):
                if i + 1 < len(toc_entries):
                    next_page_start = toc_entries[i + 1][1]
                    page_end = max(page_start, next_page_start - 1)
                else:
                    page_end = max(page_start, last_page)
                toc_dict[title] = (page_start, page_end)

            logger.info(f"TOC built from PDF text: {len(toc_dict)} sections")
            return toc_dict

        except Exception as e:
            logger.warning(f"Failed to extract TOC from PDF text: {e}")
            return {}

    def _extract_toc_from_docx_toc(
        self, docx_path: Path
    ) -> Dict[str, Tuple[int, int]]:
        """
        Build TOC from the explicit Table of Contents in the DOCX (TOC styles).
        This uses the page numbers printed in the TOC itself (e.g. 'Item 1 ... 34').
        """
        entries: List[Tuple[str, int]] = []
        try:
            doc_docx = Document(docx_path)
            for para in doc_docx.paragraphs:
                style_name = (para.style.name or "").strip().lower()
                if not style_name.startswith("toc"):
                    continue
                text = para.text.strip()
                if not text:
                    continue
                # Expect pattern: "<title> ... <page_number>"
                match = re.match(r"(.+?)\s+(\d+)$", text)
                if not match:
                    continue
                title = match.group(1).strip()
                try:
                    page_start = int(match.group(2))
                except ValueError:
                    continue
                if title:
                    entries.append((title, page_start))
            if not entries:
                return {}
        except Exception as e:
            logger.warning(f"Could not extract TOC entries from DOCX TOC styles: {e}")
            return {}

        # Build ranges using consecutive page numbers
        toc_dict: Dict[str, Tuple[int, int]] = {}
        # Preserve document order
        for i, (title, page_start) in enumerate(entries):
            if i + 1 < len(entries):
                next_page_start = entries[i + 1][1]
                page_end = max(page_start, next_page_start - 1)
            else:
                # Last section: end at its own page or the max page number seen
                last_page = max(p for _, p in entries)
                page_end = max(page_start, last_page)
            toc_dict[title] = (page_start, page_end)

        logger.info(f"TOC built from DOCX TOC styles: {len(toc_dict)} sections")
        return toc_dict

    def _extract_toc_from_docx_and_pdf(
        self, docx_path: Path, pdf_path: Path
    ) -> Dict[str, Tuple[int, int]]:
        """
        Build TOC from DOCX heading styles and resolve page numbers by searching PDF text.
        Used when the PDF has no embedded outline (e.g. converted from DOCX without outline).
        """
        toc_entries: List[Tuple[str, int]] = []
        try:
            doc_docx = Document(docx_path)
            for para in doc_docx.paragraphs:
                style_name = (para.style.name or "").strip()
                if not style_name.lower().startswith("heading"):
                    continue
                title = para.text.strip()
                if not title:
                    continue
                toc_entries.append((title, 1))
            if not toc_entries:
                return {}
        except Exception as e:
            logger.warning(f"Could not extract headings from DOCX for TOC fallback: {e}")
            return {}

        def normalize_for_search(s: str, max_len: int = 60) -> str:
            s = re.sub(r"\s+", " ", s).strip()
            return s[:max_len] if len(s) > max_len else s

        toc_dict: Dict[str, Tuple[int, int]] = {}
        try:
            doc = fitz.open(pdf_path)
            last_page = len(doc)
            logger.info(
                "TOC fallback: scanning PDF for %d DOCX headings across %d pages "
                "(no PDF outline / text TOC; this can take several minutes on large reports)",
                len(toc_entries),
                last_page,
            )
            seen_titles = set()
            for title, _ in toc_entries:
                if title in seen_titles:
                    continue
                search_text = normalize_for_search(title)
                if not search_text:
                    continue
                page_start = None
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    hits = page.search_for(search_text, quads=False)
                    if hits:
                        page_start = page_idx + 1
                        break
                if page_start is None and len(search_text) > 20:
                    search_text = normalize_for_search(title, max_len=30)
                    for page_idx in range(len(doc)):
                        page = doc[page_idx]
                        hits = page.search_for(search_text, quads=False)
                        if hits:
                            page_start = page_idx + 1
                            break
                if page_start is not None:
                    seen_titles.add(title)
                    toc_dict[title] = (page_start, last_page)
            doc.close()

            if toc_dict:
                titles_ordered = [t for t, _ in toc_entries if t in toc_dict]
                for i, title in enumerate(titles_ordered):
                    start, _ = toc_dict[title]
                    end = last_page
                    if i + 1 < len(titles_ordered):
                        next_start = toc_dict[titles_ordered[i + 1]][0]
                        end = min(end, next_start - 1)
                    if end < start:
                        end = start
                    toc_dict[title] = (start, end)
                logger.info(f"TOC fallback from DOCX: {len(toc_dict)} sections")
        except Exception as e:
            logger.warning(f"TOC fallback (PDF search) failed: {e}")
            toc_dict = {}
        return toc_dict

    def _extract_toc_to_json(
        self, pdf_path: Path, doc_dir: Path, docx_path: Optional[Path] = None
    ) -> None:
        """
        Extract table of contents from PDF and save as simple JSON dict.
        If PDF has no embedded outline, tries to build TOC from DOCX headings (when docx_path provided).
        """
        logger.info(f"Extracting TOC from PDF: {pdf_path.name}")
        toc_dict: Dict[str, Tuple[int, int]] = {}

        try:
            doc = fitz.open(pdf_path)
            toc_raw = doc.get_toc()
            last_page = len(doc)
            doc.close()

            if toc_raw:
                logger.info(f"Raw TOC data (first 5): {toc_raw[:5]}")
                logger.info(f"Total pages in document: {last_page}")
                for i, (level, title, page_start) in enumerate(toc_raw):
                    page_end = last_page
                    for j in range(i + 1, len(toc_raw)):
                        next_level, next_title, next_page = toc_raw[j]
                        if next_level <= level:
                            page_end = next_page - 1
                            break
                    if page_end < page_start:
                        page_end = page_start
                    toc_dict[title.strip()] = (page_start, page_end)
                    logger.debug(f"Section: '{title.strip()}' (level {level}) -> pages {page_start}-{page_end}")
                logger.info(f"Extracted {len(toc_dict)} sections")
            else:
                logger.info("No TOC found in PDF outline")
                # First try to infer TOC from the PDF text itself
                toc_dict = self._extract_toc_from_pdf_text(pdf_path)
                if not toc_dict and docx_path and docx_path.exists():
                    # Try explicit DOCX TOC styles (TOC 1, TOC 2, ...)
                    toc_dict = self._extract_toc_from_docx_toc(docx_path)
                    if toc_dict:
                        logger.info(f"Using TOC built from DOCX TOC styles: {len(toc_dict)} sections")
                    else:
                        # Fallback: use DOCX headings + PDF text search
                        toc_dict = self._extract_toc_from_docx_and_pdf(docx_path, pdf_path)
                        if toc_dict:
                            logger.info(f"Using TOC built from DOCX headings: {len(toc_dict)} sections")

            toc_file = doc_dir / "toc.json"
            with open(toc_file, 'w', encoding='utf-8') as f:
                json.dump(toc_dict, f, indent=2, ensure_ascii=False)
            logger.info(f"TOC saved to {toc_file}")

        except Exception as e:
            logger.error(f"Error extracting TOC: {str(e)}")
            toc_file = doc_dir / "toc.json"
            with open(toc_file, 'w', encoding='utf-8') as f:
                json.dump({}, f)

    def _extract_table_metadata(
        self,
        document_id: str,
        docx_path: Path,
        pdf_path: Path,
        tables_dir: Path,
        metadata_dir: Path,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract table metadata including page numbers and context text (Phase 5)

        Args:
            document_id: Unique document identifier
            docx_path: Path to the DOCX file
            pdf_path: Path to the PDF file
            tables_dir: Directory containing table CSV files
            metadata_dir: Directory to store metadata files
            session_id: Optional session ID for callbacks

        Returns:
            Dictionary with metadata extraction statistics
        """
        logger.info(f"Starting table metadata extraction for document {document_id}")
        logger.info(f"DOCX: {docx_path}, PDF: {pdf_path}")

        try:
            # Initialize services
            table_matcher = TableMatcher()
            metadata_extractor = TableMetadataExtractor()

            # Step 1: Extract DOCX table information
            docx_tables = self._extract_docx_table_info(docx_path, tables_dir)

            if not docx_tables:
                logger.debug("No tables extracted from DOCX - skipping metadata extraction")
                return {"metadata_extracted": 0, "tables_matched": 0, "pdf_tables_detected": 0}


            logger.info(f"Extracted {len(docx_tables)} tables from DOCX")

            # Step 2: Extract PDF page content for matching (always run this now)
            logger.info("Step 2: Extracting PDF page content...")
            pdf_pages_content = self._extract_pdf_page_content(pdf_path)

            # Step 3: Match DOCX tables to PDF pages (always attempt this)
            logger.info("Step 3: Matching DOCX tables to PDF pages...")
            table_matches = table_matcher.match_tables_to_pages(docx_tables, pdf_pages_content)

            logger.info(f"Successfully matched {len(table_matches)}/{len(docx_tables)} DOCX tables to pages")

            # Step 4: Extract and store metadata for all tables (matched or not)
            logger.info("Step 4: Extracting and storing metadata...")
            metadata_extracted = 0

            # If no matches found, create cannot_identify entries for all tables
            if not table_matches:
                logger.debug("No confident matches found - creating cannot_identify entries for all tables")
                for docx_table in docx_tables:
                    table_id = docx_table.table_id
                    match = TableMatch(
                        docx_table_id=table_id,
                        page_number=0,  # Default page
                        confidence=0.0,
                        match_reasons=["No matching page found"],
                        page_content="",  # No page content available
                        cannot_identify=True
                    )
                    table_matches.append(match)

            for match in table_matches:
                try:
                    table_id = match.docx_table_id

                    # Debug logging for metadata creation
                    logger.debug(f"Creating metadata for table {table_id}:")
                    logger.debug(f"  - match.page_number: {match.page_number}")
                    logger.debug(f"  - match.cannot_identify: {match.cannot_identify}")
                    logger.debug(f"  - match.confidence: {match.confidence}")

                    # Create metadata object with new structure
                    metadata = TableMetadata(
                        table_id=table_id,
                        page_number=match.page_number,
                        page_content=match.page_content,
                        confidence_score=match.confidence,
                        matching_reasons=match.match_reasons,
                        cannot_identify=match.cannot_identify
                    )

                    logger.debug(f"Created metadata with page_number: {metadata.page_number}")
                    logger.debug(f"Full metadata dict: {metadata.to_dict()}")

                    # Store metadata
                    metadata_path = metadata_extractor.store_table_metadata(
                        table_id, metadata_dir, metadata
                    )

                    logger.debug(f"Stored metadata for table {table_id}: page {match.page_number}")
                    metadata_extracted += 1

                except Exception as e:
                    logger.debug(f"Failed to extract metadata for table {match.docx_table_id}: {e}")
                    continue

            logger.info(f"Successfully extracted metadata for {metadata_extracted}/{len(table_matches)} matched tables")

            return {
                "metadata_extracted": metadata_extracted,
                "tables_matched": len(table_matches),
                "docx_tables_extracted": len(docx_tables)
            }

        except Exception as e:
            logger.error(f"Critical error during table metadata extraction: {e}")
            return {"metadata_extracted": 0, "tables_matched": 0, "error": str(e)}

    def _extract_pdf_page_content(self, pdf_path: Path) -> List[str]:
        """
        Extract text content from all pages of a PDF file

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of page content strings
        """
        page_contents = []

        try:
            with fitz.open(pdf_path) as doc:
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    text = page.get_text()
                    page_contents.append(text)

            logger.info(f"Extracted content from {len(page_contents)} PDF pages")
            return page_contents

        except Exception as e:
            logger.error(f"Error extracting PDF page content: {e}")
            return []

    def _extract_docx_table_info(self, docx_path: Path, tables_dir: Path) -> List[Dict[str, Any]]:
        """
        Extract table information from DOCX file for matching purposes

        Args:
            docx_path: Path to the DOCX file
            tables_dir: Directory containing extracted table CSV files

        Returns:
            List of DocxTableInfo objects
        """
        from app.services.table_matcher import DocxTableInfo

        docx_tables = []

        try:
            # Read existing CSV files to get table information
            table_files = sorted(tables_dir.glob("table_*.csv"))

            for table_file in table_files:
                try:
                    # Extract table number from filename (e.g., "table_1.csv" -> "T1")
                    table_match = re.search(r'table_(\d+)\.csv', table_file.name)
                    if not table_match:
                        continue

                    table_num = table_match.group(1)
                    table_id = f"T{table_num}"

                    # Read CSV to get table content for matching
                    df = pd.read_csv(table_file, encoding='utf-8')
                    row_count = len(df)
                    col_count = len(df.columns)

                    # Skip very small tables
                    if row_count <= 1 or col_count <= 1:
                        continue

                    # Get sample content for matching (first few rows)
                    sample_content = df.head(min(5, len(df))).to_string(index=False)

                    # Extract meaningful headers (skip first row if it's just indices)
                    headers = []
                    if row_count > 1:
                        # Get headers from the second row (skip the index row)
                        second_row = df.iloc[1].fillna('').astype(str).tolist()
                        headers = [h.strip() for h in second_row if h.strip() and len(h.strip()) > 1][:10]  # Limit to 10 headers

                    # If no good headers found, use column names but clean them up
                    if not headers:
                        headers = [str(col).strip() for col in df.columns if str(col).strip()][:10]

                    # Create table info
                    table_info = DocxTableInfo(
                        table_id=table_id,
                        csv_path=table_file,
                        rows=row_count,
                        cols=col_count,
                        headers=headers,
                        sample_content=[sample_content],
                        content_hash=str(hash(sample_content))
                    )

                    docx_tables.append(table_info)

                except Exception as e:
                    logger.warning(f"Error reading table file {table_file}: {e}")
                    continue

        except Exception as e:
            logger.error(f"Error extracting DOCX table info: {e}")

        return docx_tables