#!/usr/bin/env python3
"""
Collection Stats Service

This service generates statistics about document collections including table counts,
categorization, and other metadata aggregations.

Key Features:
- Generate collection statistics from table metadata
- Categorize tables by type, priority, and data category
- Calculate various metrics for document collections

Author: Collection Stats Service
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from coloredlogs import install as colored_install

# Configure logging
logger = logging.getLogger(__name__)
colored_install(level='INFO', fmt='%(asctime)s - %(levelname)s - %(message)s')


class CollectionStatsService:
    """
    Service for generating collection statistics from processed documents
    """

    def __init__(self):
        pass

    def generate_collection_stats(self, base_dir: Path) -> Dict[str, Any]:
        """
        Generate collection statistics from table metadata

        Args:
            base_dir: Base directory containing processed document files

        Returns:
            Dictionary with collection statistics
        """
        stats = {
            "total_tables": 0,
            "priority_tables": 0,
            "balance_sheets": 0,
            "profit_loss_statements": 0,
            "standalone_tables": 0,
            "consolidated_tables": 0,
            "both_category_tables": 0,
            "not_applicable_category_tables": 0,
            "tables_without_page_numbers": 0,
            "tables_cannot_identify": 0
        }

        # Look for table_metadata.json file
        table_metadata_file = base_dir / "table_metadata.json"

        if not table_metadata_file.exists():
            logger.warning(f"Table metadata file not found: {table_metadata_file}")
            return stats

        try:
            with open(table_metadata_file, 'r', encoding='utf-8') as f:
                table_metadata = json.load(f)

            stats["total_tables"] = len(table_metadata)

            for table_id, metadata in table_metadata.items():
                # Priority tables will be counted based on table types below

                # Count by data category
                data_category = metadata.get("data_category", "").lower()
                if data_category:
                    if 'both' in data_category:
                        # Tables with "both" category contain data for both standalone and consolidated
                        # Count them in both categories to reflect their dual nature
                        stats["standalone_tables"] += 1
                        stats["consolidated_tables"] += 1
                        stats["both_category_tables"] += 1
                    elif 'standalone' in data_category:
                        stats["standalone_tables"] += 1
                    elif 'consolidated' in data_category:
                        stats["consolidated_tables"] += 1
                    elif 'not_applicable' in data_category or 'n/a' in data_category:
                        stats["not_applicable_category_tables"] += 1

                # Check for page numbers
                page_number = metadata.get("page_number")
                if page_number is None or page_number == 0:
                    stats["tables_without_page_numbers"] += 1

                # Check if table couldn't be identified (though this field might not exist in table_metadata.json)
                cannot_identify = metadata.get("cannot_identify", False)
                if cannot_identify:
                    stats["tables_cannot_identify"] += 1

                # Count table types
                table_type = metadata.get("table_type", "").lower()
                if 'balance' in table_type and 'sheet' in table_type:
                    stats["balance_sheets"] += 1
                elif ('profit' in table_type and 'loss' in table_type) or ('p&l' in table_type) or ('income' in table_type and 'statement' in table_type):
                    stats["profit_loss_statements"] += 1

                # Update priority count to include key financial statements
                # Priority tables include balance sheets, P&L statements, and cash flow statements
                if ('balance' in table_type and 'sheet' in table_type) or \
                   (('profit' in table_type and 'loss' in table_type) or ('p&l' in table_type) or ('income' in table_type and 'statement' in table_type)) or \
                   ('cash' in table_type and 'flow' in table_type):
                    stats["priority_tables"] += 1

        except Exception as e:
            logger.warning(f"Error generating collection stats from {table_metadata_file}: {e}")

        return stats
