"""
Simple Table Processor Service

This service provides straightforward table extraction with focus on:
- Formula detection and result extraction
- Basic numeric value cleaning
- Simple text normalization
- Direct table-to-DataFrame conversion
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from docx import Document
from docx.table import Table, _Cell
import logging
import re
import json
from tqdm import tqdm

from app.utils.logging_config import get_logger

logger = get_logger(__name__)


class EnhancedTableProcessor:
    """
    Simple table processor focused on core functionality.
    
    This service handles:
    - Formula detection and result extraction
    - Basic numeric value cleaning
    - Simple text normalization
    - Direct table extraction to DataFrame
    """
    
    def __init__(self):
        self.stats = {
            'tables_processed': 0,
            'formulas_found': 0
        }
    
    def extract_cell_value(self, cell: _Cell) -> str:
        """
        Enhanced cell value extraction with formula detection and improved formatting.
        
        Args:
            cell: DOCX table cell
            
        Returns:
            Extracted cell value as string
        """
        try:
            raw_text = cell.text.strip()
            
            if not raw_text:
                return ''
            
            # Normalize whitespace first
            raw_text = self._normalize_whitespace(raw_text)
            
            # Check for formulas and extract result if available
            if self._has_formula(raw_text):
                self.stats['formulas_found'] += 1
                result = self._extract_formula_result(raw_text)
                if result != raw_text:
                    return self._format_cell_value(result)
            
            # Format the cell value based on its content
            return self._format_cell_value(raw_text)
            
        except Exception as e:
            logger.warning(f"Error extracting cell value: {str(e)}")
            return raw_text if 'raw_text' in locals() else ''
    
    
    def _has_formula(self, text: str) -> bool:
        """Check if text contains formula indicators."""
        return (text.startswith('=') or 
                'SUM(' in text.upper() or 
                'COUNT(' in text.upper() or 
                'AVERAGE(' in text.upper() or
                re.search(r'[A-Z]+\d+', text))
    
    def _extract_formula_result(self, text: str) -> str:
        """Try to extract the calculated result from formula text."""
        # Look for patterns like "=SUM(...) [Result: 123.45]" or similar
        result_match = re.search(r'\[Result:\s*([^\]]+)\]', text, re.IGNORECASE)
        if result_match:
            return result_match.group(1).strip()
        return text
    
    def _looks_like_number(self, text: str) -> bool:
        """Check if text looks like it could be a number."""
        cleaned = re.sub(r'[\s,$%€£¥₹()]+', '', text)
        return bool(re.match(r'^[-+]?\d*\.?\d+$', cleaned))
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text by replacing newlines and multiple spaces."""
        if not text:
            return text
        
        # Replace newlines with spaces
        text = text.replace('\n', ' ')
        
        # Replace multiple spaces with a single space
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _format_cell_value(self, value: Any, number_format: str = None) -> str:
        """
        Format a cell value based on its content with enhanced number handling.
        
        Args:
            value: The cell value
            number_format: Optional number format string
            
        Returns:
            Formatted string value
        """
        # Handle empty or None values
        if pd.isna(value) or value is None:
            return ""
        
        # Convert to string first
        text = str(value).strip()
        
        if not text:
            return ""
        
        # Handle numeric values with special formatting
        if self._looks_like_number(text):
            return self._format_numeric_value(text, number_format)
        
        # Handle text values
        return self._clean_text_value(text)
    
    def _format_numeric_value(self, text: str, number_format: str = None) -> str:
        """Format numeric values with enhanced handling for various formats."""
        if not text:
            return text
        
        # Handle null indicators first
        if text.strip() in ['-', '--', '---', 'n/a', 'N/A', 'nil', 'NIL']:
            return '0'
        
        # Handle percentage format
        if '%' in text:
            # Extract the number part
            number_part = re.sub(r'[^\d.,-]', '', text)
            if number_part:
                try:
                    value = float(number_part.replace(',', ''))
                    return f"{value:.2f}%"
                except ValueError:
                    pass
        
        # Handle parentheses (negative numbers in accounting)
        if '(' in text and ')' in text:
            inner_match = re.search(r'\(([^)]+)\)', text)
            if inner_match:
                cleaned_inner = re.sub(r'[^\d.,]', '', inner_match.group(1))
                if cleaned_inner:
                    try:
                        value = float(cleaned_inner.replace(',', ''))
                        return f"({value:,.2f})" if value != int(value) else f"({int(value):,})"
                    except ValueError:
                        return f'-{cleaned_inner}'
        
        # Remove currency symbols, spaces, but preserve numbers
        cleaned = re.sub(r'[\$€£¥₹\s]', '', text)
        
        # Handle comma-separated numbers
        if ',' in cleaned and re.match(r'^[\d,]+\.?\d*$', cleaned):
            try:
                value = float(cleaned.replace(',', ''))
                # Format with commas for thousands
                if abs(value) >= 1000:
                    return f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"
                else:
                    return str(int(value)) if value == int(value) else f"{value:.2f}"
            except ValueError:
                pass
        
        return cleaned.strip()
    
    
    def _clean_text_value(self, text: str) -> str:
        """Clean text values with enhanced normalization."""
        if not text:
            return text
        
        # Normalize whitespace (already done in _normalize_whitespace, but ensure it's applied)
        cleaned = self._normalize_whitespace(text)
        
        # Handle common encoding issues
        replacements = {
            '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&apos;': "'",
            '\u00a0': ' ', '\u2013': '-', '\u2014': '--', '\u2019': "'",
            '\u201c': '"', '\u201d': '"'
        }
        
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        return cleaned.strip()
    
    
    def extract_table(self, table: Table, table_index: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extract table data with simple processing.
        
        Args:
            table: DOCX table object
            table_index: Index of the table in the document
            
        Returns:
            Tuple of (DataFrame, simple_metadata)
        """
        metadata = {
            'table_index': table_index,
            'row_count': len(table.rows),
            'col_count': len(table.columns) if table.rows else 0,
            'has_header_row': False,
            'header_row_extracted': [],
            'header_col_extracted': []
        }
        
        if not table.rows:
            return pd.DataFrame(), metadata
        
        # Extract all cell data
        table_data = []
        for row in table.rows:
            row_data = []
            for cell in row.cells:
                value = self.extract_cell_value(cell)
                row_data.append(value)
            table_data.append(row_data)
        
        # Create DataFrame
        df = pd.DataFrame(table_data)
        
        # Simple header detection - use first row if it looks like headers
        has_header = self._has_header_row(table_data)
        metadata['has_header_row'] = has_header
        
        if has_header and len(table_data) > 1:
            headers = [str(h) if h else f'Column_{i}' for i, h in enumerate(table_data[0])]
            df.columns = headers
            df = df.iloc[1:].reset_index(drop=True)
        
        # Extract header information
        metadata['header_row_extracted'] = list(df.columns) if has_header else []
        metadata['header_col_extracted'] = df.iloc[:, 0].tolist() if len(df.columns) > 0 else []
        
        # Enhanced cleanup with better empty cell handling
        # Count empty and non-empty cells for statistics
        total_cells = df.size
        empty_cells = df.isnull().sum().sum() + (df == '').sum().sum()
        non_empty_cells = total_cells - empty_cells
        
        # Remove completely empty rows and columns
        df = df.dropna(how='all').reset_index(drop=True)  # Remove empty rows
        df = df.dropna(axis=1, how='all')  # Remove empty columns
        
        # Add statistics to metadata
        metadata['total_cells'] = total_cells
        metadata['empty_cells'] = int(empty_cells)
        metadata['non_empty_cells'] = int(non_empty_cells)
        metadata['fill_percentage'] = round((non_empty_cells / total_cells * 100), 1) if total_cells > 0 else 0
        
        self.stats['tables_processed'] += 1
        return df, metadata
    
    def _has_header_row(self, table_data: List[List[str]]) -> bool:
        """Enhanced header detection - check if first row looks like headers."""
        if len(table_data) < 2:
            return False
        
        first_row = table_data[0]
        second_row = table_data[1]
        
        # If first row has no numbers but second row does, likely headers
        first_has_numbers = any(self._looks_like_number(str(cell)) for cell in first_row if cell)
        second_has_numbers = any(self._looks_like_number(str(cell)) for cell in second_row if cell)
        
        return not first_has_numbers and second_has_numbers
    
    def _extract_header_information(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract header information from a DataFrame for compatibility with document processor.
        Skips NaN values and numeric-only headers, continuing until meaningful text headers are found.

        Args:
            df: pandas DataFrame
            metadata: Optional metadata dictionary

        Returns:
            Dictionary with header_row and header_col information
        """
        try:
            header_info = {
                'header_row': [],
                'header_col': []
            }

            if df.empty:
                return header_info

            # Extract column headers (first row or column names)
            if hasattr(df, 'columns') and len(df.columns) > 0:
                header_info['header_col'] = self._filter_meaningful_headers([str(col) for col in df.columns])

            # Extract row headers (first column)
            if len(df) > 0 and len(df.columns) > 0:
                header_info['header_row'] = self._filter_meaningful_headers([str(val) for val in df.iloc[:, 0].tolist()])

            return header_info

        except Exception as e:
            logger.warning(f"Error extracting header information: {str(e)}")
            return {'header_row': [], 'header_col': []}

    def _filter_meaningful_headers(self, headers: List[str]) -> List[str]:
        """
        Filter headers to keep only meaningful text headers, skipping NaN and numeric-only values.

        Args:
            headers: List of header strings to filter

        Returns:
            List of meaningful header strings
        """
        meaningful_headers = []

        for header in headers:
            # Clean excessive dots first
            cleaned_header = re.sub(r'\.{10,}', ' ', header)

            # Skip NaN values
            if pd.isna(cleaned_header) or cleaned_header.lower() in ['nan', 'none', 'null']:
                continue

            # Skip empty strings
            if not cleaned_header.strip():
                continue

            # Skip meaningless purely numeric headers (like "0", "1", "2", etc.)
            # But keep meaningful numeric headers like years (2023, 2024, 2025)
            if cleaned_header.strip().isdigit():
                # Keep 4-digit years (19xx, 20xx, 21xx)
                if len(cleaned_header.strip()) == 4 and cleaned_header.strip().startswith(('19', '20', '21')):
                    pass  # Keep years
                # Keep meaningful numeric sequences (like row numbers in certain contexts)
                elif len(cleaned_header.strip()) <= 2:
                    continue  # Skip single/double digit numbers
                # Keep other numeric headers that might be meaningful

            # Skip headers that are just numbers with decimals or commas (but keep formatted numbers)
            numeric_cleaned = cleaned_header.strip().replace(',', '').replace('.', '').replace(' ', '')
            if numeric_cleaned.isdigit() and not cleaned_header.strip().replace(',', '').replace('.', '').replace(' ', '').isdigit():
                # This handles cases where the header has formatting but is still just a number
                continue

            # Keep meaningful text headers
            meaningful_headers.append(cleaned_header.strip())

        return meaningful_headers
    
    def format_table_content(self, df: pd.DataFrame, include_headers: bool = True) -> str:
        """
        Format table content without excessive spacing and proper alignment.

        Args:
            df: pandas DataFrame
            include_headers: Whether to include column names as the first row

        Returns:
            Clean formatted table content string
        """
        try:
            if df.empty:
                return ""

            # Convert all values to strings and clean them
            formatted_rows = []

            # Include column headers if requested
            if include_headers and len(df.columns) > 0:
                # Clean column names
                header_values = []
                for col in df.columns:
                    clean_header = str(col).strip() if col is not None else ""
                    # Remove excessive whitespace and clean dots
                    clean_header = re.sub(r'\s+', ' ', clean_header)
                    clean_header = re.sub(r'\.{10,}', ' ', clean_header)
                    header_values.append(clean_header)

                formatted_rows.append(" | ".join(header_values))

            # Process each data row
            for idx, row in df.iterrows():
                row_values = []
                for value in row:
                    # Clean and format each cell value
                    if pd.isna(value) or value is None:
                        clean_value = ""
                    else:
                        clean_value = str(value).strip()
                        # Remove excessive whitespace
                        clean_value = re.sub(r'\s+', ' ', clean_value)
                        # Clean excessive dots (more than 10 consecutive dots)
                        clean_value = re.sub(r'\.{10,}', ' ', clean_value)

                    row_values.append(clean_value)

                # Join row values with pipe separator for clean formatting
                formatted_rows.append(" | ".join(row_values))

            # Join all rows with newlines
            return "\n".join(formatted_rows)
            
        except Exception as e:
            logger.warning(f"Error formatting table content: {str(e)}")
            # Fallback to basic string conversion
            return df.to_string(index=False, max_colwidth=50)
    
    def process_extracted_csv(self, csv_path: Path) -> List[Dict[str, Any]]:
        """
        Process a CSV file that was extracted from a DOCX table.
        
        Args:
            csv_path: Path to the CSV file
            
        Returns:
            List of processed table data with enhanced formatting
        """
        logger.info(f"Processing extracted CSV: {csv_path.name}")
        
        try:
            # Read the CSV file
            df = pd.read_csv(csv_path, dtype=object, na_values=['', 'NA', 'N/A', 'null', 'NULL'], 
                           keep_default_na=True, encoding='utf-8')
            
            logger.info(f"Loaded CSV with shape: {df.shape}")
            
            # Apply enhanced formatting to all cells
            formatted_data = []
            empty_cells_count = 0
            non_empty_cells_count = 0
            
            for row_idx in range(len(df)):
                row_data = []
                for col_idx in range(len(df.columns)):
                    value = df.iloc[row_idx, col_idx]
                    formatted_value = self._format_cell_value(value)
                    row_data.append(formatted_value)
                    
                    if formatted_value.strip():
                        non_empty_cells_count += 1
                    else:
                        empty_cells_count += 1
                
                formatted_data.append(row_data)
            
            # Create result with enhanced metadata
            result = {
                'content': formatted_data,
                'dimensions': df.shape,
                'empty_cells': empty_cells_count,
                'non_empty_cells': non_empty_cells_count,
                'fill_percentage': round((non_empty_cells_count / df.size * 100), 1) if df.size > 0 else 0,
                'columns': list(df.columns),
                'source_file': csv_path.name
            }
            
            logger.info(f"Processed CSV: {non_empty_cells_count} non-empty cells, "
                       f"{empty_cells_count} empty cells ({result['fill_percentage']}% filled)")
            
            return [result]
            
        except Exception as e:
            logger.error(f"Failed to process CSV file {csv_path}: {str(e)}")
            return []
    
    
    def _merge_consecutive_header_tables(self, extracted_tables_data: List[Tuple[pd.DataFrame, Dict, str]]) -> List[Tuple[pd.DataFrame, Dict, str]]:
        """
        Merge consecutive tables where:
        - Table N: Single row with meaningful text (headers)
        - Table N+1: Multi-row data table with compatible columns

        Args:
            extracted_tables_data: List of (dataframe, metadata, csv_filename) tuples

        Returns:
            List of merged tables with updated metadata and filenames
        """

        if len(extracted_tables_data) < 2:
            return extracted_tables_data

        merged_tables = []
        skip_next = False

        for i in range(len(extracted_tables_data)):
            if skip_next:
                skip_next = False
                continue

            current_df, current_metadata, current_filename = extracted_tables_data[i]

            # Check if we can merge with next table
            if i + 1 < len(extracted_tables_data):
                next_df, next_metadata, next_filename = extracted_tables_data[i + 1]

                if self._should_merge_tables(current_df, next_df, current_metadata, next_metadata):
                    # Perform merge
                    merged_df, merged_metadata, merged_filename = self._merge_header_with_data(
                        current_df, current_metadata, current_filename,
                        next_df, next_metadata, next_filename
                    )
                    merged_tables.append((merged_df, merged_metadata, merged_filename))
                    skip_next = True  # Skip the next table since it's been merged
                    logger.info(f"✅ Merged {current_filename} + {next_filename} → {merged_filename}")
                    continue

            # No merge needed, keep original
            merged_tables.append((current_df, current_metadata, current_filename))

        return merged_tables

    def _should_merge_tables(self, table1_df: pd.DataFrame, table2_df: pd.DataFrame,
                            meta1: Dict, meta2: Dict) -> bool:
        """
        Determine if two consecutive tables should be merged.

        Criteria:
        1. Table1 has exactly 1 row (potential header)
        2. Table2 has 2+ rows (actual data)
        3. Compatible column counts (same or ±1)
        4. Table1 contains meaningful text (not just numbers)
        """

        # Rule 1: First table must be single row
        if table1_df.shape[0] != 1 or table1_df.shape[1] <= 1:
            return False

        # Rule 2: Second table must have multiple rows
        if table2_df.shape[0] < 2 or table2_df.shape[1] <= 1:
            return False

        # Rule 3: Compatible column counts
        cols1, cols2 = table1_df.shape[1], table2_df.shape[1]
        if not (cols1 == cols2):
            return False

        # Rule 4: First table should contain meaningful text (headers)
        first_row = table1_df.iloc[0].tolist()
        meaningful_cells = 0

        for cell in first_row:
            cell_str = str(cell).strip()
            if cell_str and len(cell_str) > 1:
                # Check if it's meaningful text (not just numbers)
                if not self._looks_like_number(cell_str):
                    # Additional check: contains letters
                    if any(c.isalpha() for c in cell_str):
                        meaningful_cells += 1

        # At least 70% of cells should be meaningful text
        meaningful_ratio = meaningful_cells / len(first_row) if first_row else 0
        if meaningful_ratio < 0.7:
            return False

        # Rule 5: Second table should have mixed content (data)
        # Check if second table has some numeric content (indicating it's data, not headers)
        sample_rows = table2_df.head(min(3, len(table2_df)))
        has_numbers = False
        for _, row in sample_rows.iterrows():
            for cell in row:
                if self._looks_like_number(str(cell)):
                    has_numbers = True
                    break
            if has_numbers:
                break

        return has_numbers

    def _merge_header_with_data(self, header_df: pd.DataFrame, header_meta: Dict, header_filename: str,
                               data_df: pd.DataFrame, data_meta: Dict, data_filename: str) -> Tuple[pd.DataFrame, Dict, str]:
        """
        Merge a header table with a data table.
        """

        # Extract header row
        header_row = header_df.iloc[0].tolist()

        # Handle column count mismatch
        if len(header_row) == data_df.shape[1]:
            # Perfect match
            new_columns = [str(h).strip() if h and str(h).strip() else f'Column_{i}' for i, h in enumerate(header_row)]
        elif len(header_row) == data_df.shape[1] - 1:
            # Data has one extra column (likely row index), prepend a default name
            new_columns = ['Row_Label'] + [str(h).strip() if h and str(h).strip() else f'Column_{i+1}' for i, h in enumerate(header_row)]
        elif len(header_row) == data_df.shape[1] + 1:
            # Header has one extra column, truncate
            new_columns = [str(h).strip() if h and str(h).strip() else f'Column_{i}' for i, h in enumerate(header_row[:data_df.shape[1]])]
        else:
            # Fallback: use header as much as possible, fill rest with defaults
            new_columns = []
            for i in range(data_df.shape[1]):
                if i < len(header_row):
                    col_name = str(header_row[i]).strip() if header_row[i] and str(header_row[i]).strip() else f'Column_{i}'
                else:
                    col_name = f'Column_{i}'
                new_columns.append(col_name)

        # Apply new column names
        merged_df = data_df.copy()
        merged_df.columns = new_columns

        # Merge metadata
        merged_metadata = {
            **data_meta,
            'merged_from_tables': [header_filename, data_filename],
            'has_header_row': True,
            'header_row_extracted': new_columns,
            'header_col_extracted': merged_df.iloc[:, 0].tolist() if len(merged_df.columns) > 0 else [],
            'original_table_count': 2,
            'merge_type': 'header_data_merge'
        }

        # Generate new filename (keep the data table's number - no "_merged" suffix)
        # The merging info is stored in metadata, not filename
        data_table_num = data_filename.replace('table_', '').replace('.csv', '')
        merged_filename = f"table_{data_table_num}.csv"

        return merged_df, merged_metadata, merged_filename

    def extract_tables_to_csv(self, docx_path: Path, tables_dir: Path) -> Dict[str, Any]:
        """
        Enhanced table extraction with consecutive table merging.

        Args:
            docx_path: Path to the original DOCX file
            tables_dir: Directory where CSV files will be saved

        Returns:
            Dict containing extraction statistics
        """
        logger.info(f"Enhanced table extraction from DOCX: {docx_path.name}")

        try:
            doc = Document(docx_path)

            if not doc.tables:
                logger.info("No tables found in the document")
                return {
                    "tables_extracted": 0,
                    "csv_files_created": [],
                    "formulas_found": 0
                }

            # STEP 1: Extract all tables to memory first
            extracted_tables_data = []
            total_tables_processed = 0

            with tqdm(total=len(doc.tables), desc="Extracting tables", unit="table") as pbar:
                for table_idx, table in enumerate(doc.tables):
                    try:
                        df, metadata = self.extract_table(table, table_idx + 1)

                        # Don't skip empty tables - save them all (including 1-row headers)
                        if df.empty:
                            logger.debug(f"Empty table {table_idx + 1}, but saving anyway")
                            df = pd.DataFrame()  # Ensure we have a valid DataFrame

                        csv_filename = f"table_{table_idx + 1}.csv"
                        extracted_tables_data.append((df, metadata, csv_filename))
                        total_tables_processed += 1

                        pbar.update(1)

                    except Exception as e:
                        logger.warning(f"Error processing table {table_idx + 1}: {str(e)}")
                        pbar.update(1)
                        continue

            # STEP 2: Merge consecutive compatible tables
            merged_tables_data = self._merge_consecutive_header_tables(extracted_tables_data)

            # STEP 3: Save final merged tables to CSV
            csv_files_created = []

            for df, metadata, csv_filename in merged_tables_data:
                try:
                    csv_path = tables_dir / csv_filename
                    df.to_csv(csv_path, index=False, encoding='utf-8', na_rep='')
                    csv_files_created.append(csv_filename)

                    # Save metadata
                    metadata_filename = csv_filename.replace('.csv', '_metadata.json')
                    metadata_path = tables_dir / metadata_filename

                    with open(metadata_path, 'w', encoding='utf-8') as f:
                        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

                    logger.debug(f"Saved table: {csv_filename} - Shape: {df.shape}")

                except Exception as e:
                    logger.error(f"Error saving table {csv_filename}: {str(e)}")
                    continue

            result = {
                "tables_extracted": len(csv_files_created),
                "csv_files_created": csv_files_created,
                "formulas_found": self.stats['formulas_found'],
                "tables_processed": total_tables_processed,
                "tables_merged": len(extracted_tables_data) - len(merged_tables_data)
            }

            logger.info(f"Table extraction completed: {len(csv_files_created)} final tables "
                       f"({result['tables_merged']} merges performed from {total_tables_processed} processed)")

            return result

        except Exception as e:
            logger.error(f"Error in table extraction: {str(e)}")
            return {
                "tables_extracted": 0,
                "csv_files_created": [],
                "error": str(e)
            }
