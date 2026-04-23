#!/usr/bin/env python3
"""
Table Metadata Extractor Service

This service extracts and stores metadata for tables, including page numbers,
context text, and other relevant information for enhanced RAG retrieval.

Key Features:
- Stores page_number, context_above, context_below for each table
- Creates intermediate JSON metadata files
- Integrates with existing document processing pipeline
- Supports batch processing and error handling

Author: Table Metadata Extraction System (Phase 4)
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass, asdict

import numpy as np
from coloredlogs import install as colored_install

# Configure logging
logger = logging.getLogger(__name__)
colored_install(level='INFO', fmt='%(asctime)s - %(levelname)s - %(message}s')


@dataclass
class TableMetadata:
    """Metadata for a single table"""
    table_id: str
    page_number: Optional[int] = None
    page_content: Optional[str] = None
    confidence_score: Optional[float] = None
    matching_reasons: Optional[List[str]] = None
    cannot_identify: Optional[bool] = None
    extraction_timestamp: Optional[str] = None
    context_above: Optional[str] = None
    context_below: Optional[str] = None
    bbox: Optional[tuple] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding only None values"""
        data = asdict(self)
        # Include all fields except None values
        # This naturally keeps False boolean values since False is not None
        return {k: v for k, v in data.items() if v is not None}


def _make_json_serializable(obj: Any) -> Any:
    """
    Recursively convert numpy scalars to native Python types so that json.dump() does not raise.
    """
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_serializable(v) for v in obj]
    return obj


class TableMetadataExtractor:
    """
    Table Metadata Extractor Service

    This service handles the extraction, storage, and retrieval of table metadata,
    including page numbers and context text for enhanced table understanding.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the metadata extractor

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.metadata_suffix = self.config.get('metadata_suffix', '_metadata.json')
        self.max_context_words_above = self.config.get('max_context_words_above', 300)
        self.max_context_words_below = self.config.get('max_context_words_below', 150)

        logger.info("Table Metadata Extractor initialized")

    def store_table_metadata(self, table_id: str, metadata_dir: Path,
                           metadata: TableMetadata) -> Path:
        """
        Store metadata for a single table

        Args:
            table_id: Unique identifier for the table
            metadata_dir: Directory to store metadata files
            metadata: TableMetadata object containing all metadata

        Returns:
            Path to the stored metadata file
        """
        metadata_dir.mkdir(parents=True, exist_ok=True)

        # Create filename
        metadata_filename = f"{table_id}{self.metadata_suffix}"
        metadata_path = metadata_dir / metadata_filename

        # Convert metadata to dictionary
        metadata_dict = metadata.to_dict()

        # Add timestamp if not present
        if 'extraction_timestamp' not in metadata_dict:
            import datetime
            metadata_dict['extraction_timestamp'] = datetime.datetime.now().isoformat()

        # Ensure all values are JSON-serializable (e.g. convert numpy scalars to native Python)
        metadata_dict = _make_json_serializable(metadata_dict)

        # Write to JSON file with robust error handling
        try:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata_dict, f, indent=2, ensure_ascii=False)

            logger.debug(f"Stored metadata for table {table_id} at {metadata_path}")
            return metadata_path

        except Exception as e:
            logger.error(f"Failed to store metadata for table {table_id}: {e}")
            logger.error(f"Metadata dict: {metadata_dict}")
            raise

    def load_table_metadata(self, table_id: str, metadata_dir: Path) -> Optional[TableMetadata]:
        """
        Load metadata for a single table

        Args:
            table_id: Unique identifier for the table
            metadata_dir: Directory containing metadata files

        Returns:
            TableMetadata object or None if not found
        """
        metadata_filename = f"{table_id}{self.metadata_suffix}"
        metadata_path = metadata_dir / metadata_filename

        if not metadata_path.exists():
            return None

        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Convert back to TableMetadata object
            # Filter to only valid fields for the current TableMetadata class
            valid_fields = {k: v for k, v in data.items()
                          if k in TableMetadata.__dataclass_fields__}
            metadata = TableMetadata(**valid_fields)

            return metadata

        except Exception as e:
            logger.warning(f"Failed to load metadata for table {table_id}: {e}")
            return None

    def store_batch_metadata(self, table_matches: List[Dict[str, Any]],
                           metadata_dir: Path, docx_tables_dir: Path) -> Dict[str, Any]:
        """
        Store metadata for a batch of matched tables

        Args:
            table_matches: List of match dictionaries from TableMatcher
            metadata_dir: Directory to store metadata files
            docx_tables_dir: Directory containing DOCX table CSV files

        Returns:
            Dictionary with processing statistics
        """
        stats = {
            'tables_processed': 0,
            'metadata_files_created': 0,
            'errors': []
        }

        for match in table_matches:
            try:
                table_id = match['docx_table_id']

                # Create TableMetadata object
                metadata = TableMetadata(
                    table_id=table_id,
                    page_number=match['page_number'],
                    context_above=match.get('context_above'),
                    context_below=match.get('context_below'),
                    bbox=match.get('bbox'),
                    confidence_score=match.get('confidence'),
                    matching_reasons=match.get('match_reasons', [])
                )

                # Store metadata
                metadata_path = self.store_table_metadata(table_id, metadata_dir, metadata)

                stats['tables_processed'] += 1
                stats['metadata_files_created'] += 1

                logger.info(f"Stored metadata for table {table_id} (page {match['page_number']})")

            except Exception as e:
                error_msg = f"Failed to store metadata for table {match.get('docx_table_id', 'unknown')}: {e}"
                logger.error(error_msg)
                stats['errors'].append(error_msg)

        logger.info(f"Batch metadata storage completed: {stats['metadata_files_created']} files created")
        return stats

    def get_metadata_summary(self, metadata_dir: Path) -> Dict[str, Any]:
        """
        Get summary of all metadata files in a directory

        Args:
            metadata_dir: Directory containing metadata files

        Returns:
            Dictionary with summary statistics
        """
        if not metadata_dir.exists():
            return {'error': f'Metadata directory {metadata_dir} does not exist'}

        summary = {
            'total_metadata_files': 0,
            'tables_with_page_numbers': 0,
            'tables_with_context_above': 0,
            'tables_with_context_below': 0,
            'tables_with_both_contexts': 0,
            'page_numbers': [],
            'confidence_scores': [],
            'extraction_timestamps': []
        }

        try:
            for metadata_file in metadata_dir.glob(f"*{self.metadata_suffix}"):
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    summary['total_metadata_files'] += 1

                    if data.get('page_number') is not None:
                        summary['tables_with_page_numbers'] += 1
                        summary['page_numbers'].append(data['page_number'])

                    if data.get('context_above'):
                        summary['tables_with_context_above'] += 1

                    if data.get('context_below'):
                        summary['tables_with_context_below'] += 1

                    if data.get('context_above') and data.get('context_below'):
                        summary['tables_with_both_contexts'] += 1

                    if data.get('confidence_score'):
                        summary['confidence_scores'].append(data['confidence_score'])

                    if data.get('extraction_timestamp'):
                        summary['extraction_timestamps'].append(data['extraction_timestamp'])

                except Exception as e:
                    logger.warning(f"Error reading metadata file {metadata_file}: {e}")

        except Exception as e:
            logger.error(f"Error scanning metadata directory: {e}")
            return {'error': str(e)}

        # Calculate statistics
        if summary['page_numbers']:
            summary['unique_pages'] = len(set(summary['page_numbers']))
            summary['page_range'] = f"{min(summary['page_numbers'])}-{max(summary['page_numbers'])}"

        if summary['confidence_scores']:
            summary['avg_confidence'] = sum(summary['confidence_scores']) / len(summary['confidence_scores'])
            summary['min_confidence'] = min(summary['confidence_scores'])
            summary['max_confidence'] = max(summary['confidence_scores'])

        return summary

    def validate_metadata_integrity(self, metadata_dir: Path,
                                  expected_tables: List[str]) -> Dict[str, Any]:
        """
        Validate that all expected tables have metadata

        Args:
            metadata_dir: Directory containing metadata files
            expected_tables: List of expected table IDs

        Returns:
            Dictionary with validation results
        """
        validation = {
            'expected_tables': len(expected_tables),
            'found_metadata': 0,
            'missing_metadata': [],
            'invalid_metadata': [],
            'validation_passed': True
        }

        for table_id in expected_tables:
            metadata = self.load_table_metadata(table_id, metadata_dir)

            if metadata is None:
                validation['missing_metadata'].append(table_id)
                validation['validation_passed'] = False
            else:
                validation['found_metadata'] += 1

                # Basic validation of required fields
                if metadata.page_number is None:
                    validation['invalid_metadata'].append(f"{table_id}: missing page_number")
                    validation['validation_passed'] = False

        validation['missing_count'] = len(validation['missing_metadata'])
        validation['invalid_count'] = len(validation['invalid_metadata'])

        return validation

    def merge_metadata_with_existing(self, table_id: str, metadata_dir: Path,
                                   new_metadata: Dict[str, Any]) -> bool:
        """
        Merge new metadata with existing metadata for a table

        Args:
            table_id: Table identifier
            metadata_dir: Metadata directory
            new_metadata: New metadata to merge

        Returns:
            True if merge was successful
        """
        existing_metadata = self.load_table_metadata(table_id, metadata_dir)

        if existing_metadata is None:
            # Create new metadata
            metadata = TableMetadata(table_id=table_id, **new_metadata)
        else:
            # Merge with existing
            for key, value in new_metadata.items():
                if hasattr(existing_metadata, key):
                    setattr(existing_metadata, key, value)

            # Update timestamp
            import datetime
            existing_metadata.extraction_timestamp = datetime.datetime.now().isoformat()
            metadata = existing_metadata

        try:
            self.store_table_metadata(table_id, metadata_dir, metadata)
            return True
        except Exception as e:
            logger.error(f"Failed to merge metadata for table {table_id}: {e}")
            return False


def create_metadata_extractor(config: Optional[Dict[str, Any]] = None) -> TableMetadataExtractor:
    """
    Factory function to create a metadata extractor

    Args:
        config: Optional configuration

    Returns:
        Configured TableMetadataExtractor instance
    """
    return TableMetadataExtractor(config)
