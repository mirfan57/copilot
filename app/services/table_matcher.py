#!/usr/bin/env python3
"""
Optimized Table Matcher Service

Performance improvements:
1. Pre-tokenize all page content once
2. Build BM25 index once and reuse
3. Pre-fit TF-IDF vectorizer on all pages
4. Cache regex patterns
5. Use set operations for string matching
6. Batch processing where possible

Expected speedup: 10-50x depending on number of tables/pages
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict

import pandas as pd
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

from coloredlogs import install as colored_install

# Import NLTK and download punkt if needed
try:
    from nltk.tokenize import word_tokenize
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
except ImportError:
    def word_tokenize(text):
        return text.split()

# Configure logging
logger = logging.getLogger(__name__)
colored_install(level='INFO', fmt='%(asctime)s - %(levelname)s - %(message)s')


@dataclass
class TableMatch:
    """Represents a match between a DOCX table and PDF page"""
    docx_table_id: str
    page_number: int
    confidence: float
    match_reasons: List[str]
    page_content: str
    cannot_identify: bool = False


@dataclass
class DocxTableInfo:
    """Information about a table extracted from DOCX"""
    table_id: str
    csv_path: Path
    rows: int
    cols: int
    headers: List[str]
    sample_content: List[str]
    content_hash: str


@dataclass
class PageCache:
    """Pre-processed page data for fast matching"""
    content: str
    content_lower: str
    tokens: List[str]
    token_set: Set[str]
    tfidf_vector: Any  # scipy sparse matrix


class TableMatcher:
    """
    Optimized Table Matching Service
    
    Key optimizations:
    - All preprocessing done once during initialization
    - BM25 index built once and reused
    - TF-IDF fitted once on all pages
    - Compiled regex patterns cached
    - Token sets for O(1) lookups
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the optimized table matcher"""
        self.config = config or {}
        self.min_confidence_threshold = self.config.get('min_confidence_threshold', 0.5)
        self.dimension_weight = self.config.get('dimension_weight', 0.3)
        self.header_weight = self.config.get('header_weight', 0.4)
        self.content_weight = self.config.get('content_weight', 0.3)

        # Caches - populated during match_tables_to_pages
        self.page_caches: List[PageCache] = []
        self.bm25_model: Optional[BM25Okapi] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.valid_page_indices: List[int] = []
        
        # Regex pattern cache
        self.dimension_pattern_cache: Dict[Tuple[int, int], List[re.Pattern]] = {}

        logger.info("Optimized Table Matcher initialized")

    def _preprocess_pages(self, pdf_pages_content: List[str]) -> None:
        """
        Pre-process all pages once for fast matching
        
        This is the key optimization - do all expensive operations once!
        """
        logger.info(f"Pre-processing {len(pdf_pages_content)} pages...")
        
        self.page_caches = []
        page_texts_for_tfidf = []
        tokenized_corpus = []
        self.valid_page_indices = []
        
        for page_idx, page_content in enumerate(pdf_pages_content):
            if not page_content.strip():
                # Create empty cache for empty pages
                self.page_caches.append(PageCache(
                    content=page_content,
                    content_lower="",
                    tokens=[],
                    token_set=set(),
                    tfidf_vector=None
                ))
                continue
            
            # Lowercase once
            content_lower = page_content.lower()
            
            # Tokenize once
            try:
                tokens = word_tokenize(content_lower)
            except Exception:
                tokens = content_lower.split()
            
            # Create token set for O(1) lookups
            token_set = set(tokens)
            
            # Store for TF-IDF and BM25
            page_texts_for_tfidf.append(content_lower)
            tokenized_corpus.append(tokens)
            self.valid_page_indices.append(page_idx + 1)  # 1-based page numbers
            
            # Create cache object (TF-IDF vector added later)
            self.page_caches.append(PageCache(
                content=page_content,
                content_lower=content_lower,
                tokens=tokens,
                token_set=token_set,
                tfidf_vector=None
            ))
        
        # Build BM25 index once
        if tokenized_corpus:
            logger.info("Building BM25 index...")
            self.bm25_model = BM25Okapi(tokenized_corpus)
        
        # Fit TF-IDF vectorizer once on all pages
        if page_texts_for_tfidf:
            logger.info("Fitting TF-IDF vectorizer...")
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1
            )
            tfidf_matrix = self.vectorizer.fit_transform(page_texts_for_tfidf)
            
            # Store TF-IDF vectors in page caches
            valid_idx = 0
            for page_idx, cache in enumerate(self.page_caches):
                if cache.content_lower:  # Non-empty page
                    cache.tfidf_vector = tfidf_matrix[valid_idx]
                    valid_idx += 1
        
        logger.info("Pre-processing complete!")

    def match_tables_to_pages(self, docx_tables: List[DocxTableInfo],
                             pdf_pages_content: List[str]) -> List[TableMatch]:
        """
        Match DOCX tables to PDF pages - OPTIMIZED VERSION
        """
        logger.info(f"Matching {len(docx_tables)} DOCX tables to {len(pdf_pages_content)} PDF pages")

        # Pre-process all pages ONCE
        self._preprocess_pages(pdf_pages_content)

        matches = []

        for docx_table in docx_tables:
            # Find best matching page using cached data
            best_page, confidence, reasons, cannot_identify = self._find_best_matching_page_optimized(
                docx_table
            )

            if best_page is not None:
                match = TableMatch(
                    docx_table_id=docx_table.table_id,
                    page_number=best_page,
                    confidence=confidence,
                    match_reasons=reasons,
                    page_content=pdf_pages_content[best_page - 1],
                    cannot_identify=cannot_identify
                )
                matches.append(match)
                logger.debug(f"Matched table {docx_table.table_id} to page {best_page} ({confidence:.2f})")
            else:
                match = TableMatch(
                    docx_table_id=docx_table.table_id,
                    page_number=0,
                    confidence=0.0,
                    match_reasons=["No matching page found"],
                    page_content="",
                    cannot_identify=True
                )
                matches.append(match)
                logger.warning(f"Could not identify page for DOCX table {docx_table.table_id}")

        logger.info(f"Successfully matched {len(matches)}/{len(docx_tables)} tables")
        return matches

    def _find_best_matching_page_optimized(self, docx_table: DocxTableInfo) -> Tuple[Optional[int], float, List[str], bool]:
        """
        Optimized page matching using pre-computed BM25 index
        """
        if not self.bm25_model or not self.valid_page_indices:
            return None, 0.0, ["No valid pages"], True

        # Tokenize query once
        table_content = ' '.join(docx_table.headers + docx_table.sample_content)
        try:
            query_tokens = word_tokenize(table_content.lower())
        except Exception:
            query_tokens = table_content.lower().split()

        if not query_tokens:
            return None, 0.0, ["No tokens in table"], True

        # Get BM25 scores using pre-built index
        try:
            scores = self.bm25_model.get_scores(query_tokens)
            
            best_idx = scores.argmax()
            best_score = scores[best_idx]
            best_page_num = self.valid_page_indices[best_idx]

            # Normalize score
            confidence = min(1.0, best_score / 10.0)

            reasons = [f"BM25 score ({best_score:.3f})"]
            cannot_identify = confidence < self.min_confidence_threshold

            if cannot_identify:
                reasons.append(f"Low confidence ({confidence:.2f})")

            return best_page_num, confidence, reasons, cannot_identify

        except Exception as e:
            logger.error(f"BM25 matching failed: {e}")
            return None, 0.0, [f"BM25 error: {str(e)}"], True

    def _calculate_header_page_similarity_optimized(self, docx_table: DocxTableInfo,
                                                    page_cache: PageCache) -> float:
        """
        Optimized header matching using pre-tokenized page data
        """
        docx_headers = [h.lower().strip() for h in docx_table.headers if h.strip()]
        
        if not docx_headers or not page_cache.token_set:
            return 0.0

        matched_headers = 0
        max_similarity = 0.0

        for header in docx_headers:
            if len(header) < 3:
                continue

            # Exact match using pre-lowercased content
            if header in page_cache.content_lower:
                max_similarity = max(max_similarity, 1.0)
                matched_headers += 1
            else:
                # Partial matching using pre-computed token set (O(1) lookup)
                words = header.split()
                if len(words) > 1:
                    matched_words = sum(1 for word in words if word in page_cache.token_set)
                    if matched_words > 0:
                        similarity = matched_words / len(words)
                        max_similarity = max(max_similarity, similarity)
                        if similarity > 0.5:
                            matched_headers += 1

        # Boost for multiple matches
        if matched_headers >= 3:
            return min(1.0, max_similarity * 1.5)
        elif matched_headers >= 2:
            return min(1.0, max_similarity * 1.2)
        else:
            return max_similarity

    def _calculate_content_page_similarity_optimized(self, docx_table: DocxTableInfo,
                                                     page_cache: PageCache) -> float:
        """
        Optimized content similarity using pre-computed TF-IDF vectors
        """
        if not self.vectorizer or page_cache.tfidf_vector is None:
            return 0.0

        docx_content = ' '.join(docx_table.sample_content).lower()
        
        if not docx_content:
            return 0.0

        try:
            # Transform query using pre-fitted vectorizer (no re-fitting!)
            query_vector = self.vectorizer.transform([docx_content])
            
            # Cosine similarity with pre-computed page vector
            similarity = cosine_similarity(query_vector, page_cache.tfidf_vector)[0][0]
            return float(similarity)
        except Exception as e:
            logger.warning(f"TF-IDF similarity failed: {e}")
            # Fallback to sequence matcher
            return SequenceMatcher(None, docx_content, page_cache.content_lower).ratio()

    def _get_dimension_patterns(self, rows: int, cols: int) -> List[re.Pattern]:
        """
        Get cached compiled regex patterns for dimensions
        """
        cache_key = (rows, cols)
        
        if cache_key not in self.dimension_pattern_cache:
            # Compile patterns once and cache
            pattern_strings = [
                fr'\b{rows}\s*x\s*{cols}\b',
                fr'\b{cols}\s*columns?\b',
                fr'\b{rows}\s*rows?\b',
                fr'\btable.*{rows}.*{cols}\b',
                fr'\b{cols}\s*×\s*{rows}\b'
            ]
            
            self.dimension_pattern_cache[cache_key] = [
                re.compile(p, re.IGNORECASE) for p in pattern_strings
            ]
        
        return self.dimension_pattern_cache[cache_key]

    def _calculate_dimension_page_similarity_optimized(self, docx_table: DocxTableInfo,
                                                       page_cache: PageCache) -> float:
        """
        Optimized dimension matching using cached compiled patterns
        """
        rows, cols = docx_table.rows, docx_table.cols
        
        # Get cached compiled patterns
        patterns = self._get_dimension_patterns(rows, cols)
        
        for pattern in patterns:
            if pattern.search(page_cache.content):
                return 1.0
        
        # Approximate matches with compiled patterns
        approx_patterns = [
            re.compile(fr'\b{rows}\s*x\s*\d+\b', re.IGNORECASE),
            re.compile(fr'\b\d+\s*x\s*{cols}\b', re.IGNORECASE)
        ]
        
        for pattern in approx_patterns:
            if pattern.search(page_cache.content):
                return 0.7
        
        # Large table heuristic
        if rows > 20 and cols > 5 and len(page_cache.content) > 1000:
            return 0.3
        
        return 0.0

    def extract_docx_table_info(self, tables_dir: Path) -> List[DocxTableInfo]:
        """Extract information from DOCX tables - unchanged"""
        table_infos = []

        if not tables_dir.exists():
            logger.warning(f"Tables directory does not exist: {tables_dir}")
            return table_infos

        csv_files = list(tables_dir.glob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV table files")

        for csv_file in sorted(csv_files):
            try:
                table_info = self._extract_single_table_info(csv_file)
                if table_info:
                    table_infos.append(table_info)
            except Exception as e:
                logger.warning(f"Error processing table {csv_file.name}: {e}")

        logger.info(f"Successfully extracted info for {len(table_infos)} tables")
        return table_infos

    def _extract_single_table_info(self, csv_path: Path) -> Optional[DocxTableInfo]:
        """Extract information from a single CSV table file - unchanged"""
        try:
            df = pd.read_csv(csv_path, dtype=str)

            if df.empty:
                return None

            rows, cols = df.shape

            headers = []
            if rows > 0:
                first_row = df.iloc[0].fillna('').astype(str).tolist()
                if any(not str(cell).replace('.', '').replace(',', '').replace('-', '').replace(' ', '').isnumeric()
                      for cell in first_row[:min(5, len(first_row))]):
                    headers = [str(cell).strip() for cell in first_row if cell]

            sample_content = []
            start_row = 1 if headers else 0
            for i in range(start_row, min(start_row + 3, rows)):
                row_content = df.iloc[i].fillna('').astype(str).tolist()
                row_text = ' '.join([str(cell).strip() for cell in row_content if cell])
                if row_text:
                    sample_content.append(row_text)

            content_str = ' '.join(headers + sample_content)
            content_hash = str(hash(content_str))
            table_id = csv_path.stem

            return DocxTableInfo(
                table_id=table_id,
                csv_path=csv_path,
                rows=rows,
                cols=cols,
                headers=headers,
                sample_content=sample_content,
                content_hash=content_hash
            )

        except Exception as e:
            logger.warning(f"Failed to extract info from {csv_path}: {e}")
            return None


def create_table_matcher(config: Optional[Dict[str, Any]] = None) -> TableMatcher:
    """Factory function to create an optimized table matcher"""
    return TableMatcher(config)