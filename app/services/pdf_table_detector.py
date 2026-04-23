#!/usr/bin/env python3
"""
PDF Table Detector Service

This service detects tables in PDF documents and extracts their positions and metadata.
Uses PyMuPDF (fitz) for highest accuracy in table detection.

Key Features:
- Detect table bounding boxes and positions
- Extract table dimensions (rows, columns)
- Handle multi-page documents
- Return structured table metadata for matching

Author: Table Metadata Extraction System (Phase 2)
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import fitz  # PyMuPDF
from coloredlogs import install as colored_install

# Configure logging
logger = logging.getLogger(__name__)
colored_install(level='INFO', fmt='%(asctime)s - %(levelname)s - %(message)s')


@dataclass
class TablePosition:
    """Represents a detected table position in a PDF"""
    page_number: int
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    rows: int
    cols: int
    table_data: List[List[Any]]  # Preview of table content
    confidence: float = 1.0  # Confidence score (0.0 to 1.0)


class PDFTableDetector:
    """
    PDF Table Detection Service using PyMuPDF

    This service provides comprehensive table detection capabilities for PDF documents,
    optimized for financial reports and complex document layouts.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the PDF table detector

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.min_table_rows = self.config.get('min_table_rows', 2)  # Minimum rows to consider as table
        self.min_table_cols = self.config.get('min_table_cols', 2)  # Minimum columns to consider as table
        self.max_preview_rows = self.config.get('max_preview_rows', 3)  # Max rows in data preview

        logger.info("PDF Table Detector initialized with PyMuPDF")

    def detect_tables(self, pdf_path: str) -> List[TablePosition]:
        """
        Detect all tables in a PDF document

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of TablePosition objects with detected table information

        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: For PDF processing errors
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Detecting tables in: {pdf_path}")

        tables = []
        doc = None

        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)

            logger.info(f"Processing {total_pages} pages for table detection")

            for page_num in range(total_pages):
                page_tables = self._detect_tables_on_page(doc, page_num + 1)  # 1-indexed
                tables.extend(page_tables)

                logger.warning(f"Page {page_num + 1}: Found {len(page_tables)} tables")
                if page_tables:
                    for i, table in enumerate(page_tables):
                        logger.warning(f"  Table {i}: page {table.page_number}, rows={table.rows}, cols={table.cols}, bbox={table.bbox}")

            logger.info(f"Total tables detected: {len(tables)}")

        except Exception as e:
            logger.error(f"Error detecting tables in {pdf_path}: {e}")
            raise
        finally:
            if doc:
                doc.close()

        return tables

    def _detect_tables_on_page(self, doc: fitz.Document, page_number: int) -> List[TablePosition]:
        """
        Detect tables on a specific page

        Args:
            doc: Opened PyMuPDF document
            page_number: Page number (1-indexed)

        Returns:
            List of TablePosition objects for the page
        """
        page = doc[page_number - 1]  # 0-indexed in PyMuPDF
        tables = []

        try:
            # Find tables using PyMuPDF's table detection
            tabs = page.find_tables()

            for tab in tabs:
                # Extract table data
                table_data = tab.extract()

                # Validate table meets minimum criteria
                if not self._is_valid_table(table_data):
                    continue

                # Get table dimensions
                rows = len(table_data)
                cols = max(len(row) for row in table_data) if table_data else 0

                # Create data preview (first few rows)
                data_preview = self._create_data_preview(table_data)

                # Create TablePosition object
                table_position = TablePosition(
                    page_number=page_number,
                    bbox=tab.bbox,
                    rows=rows,
                    cols=cols,
                    table_data=data_preview,
                    confidence=1.0  # PyMuPDF tables are generally reliable
                )

                tables.append(table_position)

        except Exception as e:
            logger.warning(f"Error processing page {page_number}: {e}")

        return tables

    def _is_valid_table(self, table_data: List[List[Any]]) -> bool:
        """
        Validate if extracted data represents a valid table

        Args:
            table_data: Extracted table data

        Returns:
            True if table meets validation criteria
        """
        if not table_data or len(table_data) < self.min_table_rows:
            return False

        # Check if any row has minimum columns
        valid_rows = 0
        for row in table_data:
            if row and len(row) >= self.min_table_cols:
                # Check if row has at least some non-empty cells
                non_empty_cells = sum(1 for cell in row if cell is not None and str(cell).strip())
                if non_empty_cells >= self.min_table_cols:
                    valid_rows += 1

        return valid_rows >= self.min_table_rows

    def _create_data_preview(self, table_data: List[List[Any]]) -> List[List[Any]]:
        """
        Create a preview of table data (first few rows)

        Args:
            table_data: Full table data

        Returns:
            Preview data (limited rows)
        """
        if not table_data:
            return []

        # Take first max_preview_rows, but ensure we get at least headers
        preview_rows = min(self.max_preview_rows, len(table_data))
        return table_data[:preview_rows]

    def get_document_info(self, pdf_path: str) -> Dict[str, Any]:
        """
        Get basic information about the PDF document

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with document information
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        doc = None
        try:
            doc = fitz.open(pdf_path)
            info = {
                'page_count': len(doc),
                'file_size': os.path.getsize(pdf_path),
                'filename': os.path.basename(pdf_path)
            }

            # Try to get metadata if available
            try:
                metadata = doc.metadata
                if metadata:
                    info['title'] = metadata.get('title', '')
                    info['author'] = metadata.get('author', '')
                    info['subject'] = metadata.get('subject', '')
            except:
                pass  # Metadata extraction is optional

            return info

        except Exception as e:
            logger.error(f"Error getting document info for {pdf_path}: {e}")
            raise
        finally:
            if doc:
                doc.close()

    def detect_tables_with_context(self, pdf_path: str, context_proximity_px: int = 100) -> List[Dict[str, Any]]:
        """
        Detect tables with surrounding context information

        Args:
            pdf_path: Path to PDF file
            context_proximity_px: Proximity in pixels to search for context

        Returns:
            List of dictionaries with table info and context
        """
        tables = self.detect_tables(pdf_path)

        # Extract context for each table
        result = []
        doc = None

        try:
            doc = fitz.open(pdf_path)

            for table in tables:
                # Extract context text
                context_above = self._extract_context_above(doc, table.page_number, table.bbox, context_proximity_px)
                context_below = self._extract_context_below(doc, table.page_number, table.bbox, context_proximity_px)

                table_dict = {
                    'page_number': table.page_number,
                    'bbox': table.bbox,
                    'rows': table.rows,
                    'cols': table.cols,
                    'data_preview': table.table_data,
                    'confidence': table.confidence,
                    'context_above': context_above,
                    'context_below': context_below,
                }

                # Debug logging for table dictionary creation
                logger.debug(f"Created PDF table dict for page {table.page_number}:")
                logger.debug(f"  - page_number: {table_dict['page_number']} (type: {type(table_dict['page_number'])})")
                logger.debug(f"  - rows: {table_dict['rows']}, cols: {table_dict['cols']}")
                logger.debug(f"  - bbox: {table_dict['bbox']}")
                logger.debug(f"  - dict keys: {list(table_dict.keys())}")
                result.append(table_dict)

        finally:
            if doc:
                doc.close()

        return result

    def _extract_context_above(self, doc: fitz.Document, page_number: int, table_bbox: Tuple[float, float, float, float], proximity_px: int) -> str:
        """
        Extract text appearing above the table within proximity

        Args:
            doc: Opened PyMuPDF document
            page_number: Page number (1-indexed)
            table_bbox: Table bounding box (x0, y0, x1, y1)
            proximity_px: Maximum distance above table to search

        Returns:
            Extracted context text above the table
        """
        page = doc[page_number - 1]  # 0-indexed
        x0, y0, x1, y1 = table_bbox

        # Define search area above table (same width, proximity height above)
        search_rect = fitz.Rect(x0, max(0, y0 - proximity_px), x1, y0)

        # Extract text from the search area
        text_blocks = page.get_text("dict", clip=search_rect)

        # Collect text from blocks, ordered by position (top to bottom, left to right)
        context_parts = []

        if "blocks" in text_blocks:
            # Sort blocks by vertical position (top first), then horizontal
            sorted_blocks = sorted(text_blocks["blocks"],
                                 key=lambda b: (b["bbox"][1], b["bbox"][0]))  # y0, then x0

            for block in sorted_blocks:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                context_parts.append(text)

        # Join and limit to reasonable word count (200-300 words)
        context_text = " ".join(context_parts)
        words = context_text.split()

        # Limit to 300 words to avoid excessive context
        if len(words) > 300:
            context_text = " ".join(words[-300:])  # Take the most recent 300 words

        return context_text.strip()

    def _extract_context_below(self, doc: fitz.Document, page_number: int, table_bbox: Tuple[float, float, float, float], proximity_px: int) -> str:
        """
        Extract text appearing below the table within proximity

        Args:
            doc: Opened PyMuPDF document
            page_number: Page number (1-indexed)
            table_bbox: Table bounding box (x0, y0, x1, y1)
            proximity_px: Maximum distance below table to search

        Returns:
            Extracted context text below the table
        """
        page = doc[page_number - 1]  # 0-indexed
        x0, y0, x1, y1 = table_bbox
        page_height = page.rect.height

        # Define search area below table (same width, proximity height below)
        search_rect = fitz.Rect(x0, y1, x1, min(page_height, y1 + proximity_px))

        # Extract text from the search area
        text_blocks = page.get_text("dict", clip=search_rect)

        # Collect text from blocks, ordered by position (top to bottom, left to right)
        context_parts = []

        if "blocks" in text_blocks:
            # Sort blocks by vertical position (top first), then horizontal
            sorted_blocks = sorted(text_blocks["blocks"],
                                 key=lambda b: (b["bbox"][1], b["bbox"][0]))  # y0, then x0

            for block in sorted_blocks:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                context_parts.append(text)

        # Join and limit to reasonable word count (100-150 words)
        context_text = " ".join(context_parts)
        words = context_text.split()

        # Limit to 150 words to avoid excessive context
        if len(words) > 150:
            context_text = " ".join(words[:150])  # Take the first 150 words

        return context_text.strip()


def create_table_detector(config: Optional[Dict[str, Any]] = None) -> PDFTableDetector:
    """
    Factory function to create a PDF table detector

    Args:
        config: Optional configuration

    Returns:
        Configured PDFTableDetector instance
    """
    return PDFTableDetector(config)


# Example usage and testing
if __name__ == "__main__":
    # Test the detector
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_table_detector.py <pdf_path>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    try:
        detector = PDFTableDetector()
        tables = detector.detect_tables(pdf_path)

        print(f"Detected {len(tables)} tables in {pdf_path}")
        print("\nFirst 5 tables:")
        for i, table in enumerate(tables[:5]):
            print(f"Table {i+1}: Page {table.page_number}, {table.rows}x{table.cols}, bbox={table.bbox}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
