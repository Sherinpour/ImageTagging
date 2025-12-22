"""
Entity Value Cleaning Module
Cleans and normalizes entity values by removing noise, normalizing text,
and collapsing near-duplicates.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Set, Optional
from collections import Counter, defaultdict
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class EntityValueCleaner:
    """Cleans and normalizes entity values."""
    
    # Patterns for noise detection
    NOISE_PATTERNS = [
        r'^[A-Z0-9\-_]{8,}$',  # Long alphanumeric codes (e.g., model numbers)
        r'^[0-9]{6,}$',  # Long numeric codes
        r'^[a-f0-9]{32,}$',  # MD5 hashes or similar
        r'^[A-Z]{2,}\d{4,}',  # Product codes like "ABC1234"
    ]
    
    # Common meaningless tokens to remove
    MEANINGLESS_TOKENS = [
        'کد', 'code', 'مدل', 'model', 'شماره', 'number',
        'id', 'ID', 'uuid', 'UUID', 'key', 'KEY'
    ]
    
    def __init__(self):
        """Initialize the cleaner."""
        self.value_mapping: Dict[str, str] = {}  # original -> cleaned
        self.normalization_stats: Dict = {}
        
    def normalize_text(self, text: str) -> str:
        """
        Normalize text similar to entity name normalization.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text
        """
        if not text or not isinstance(text, str):
            return text
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Remove meaningless tokens
        for token in self.MEANINGLESS_TOKENS:
            # Remove token if it appears as a standalone word
            pattern = r'\b' + re.escape(token) + r'\b'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def is_noise(self, value: str) -> bool:
        """
        Check if a value appears to be noise (code, ID, etc.).
        
        Args:
            value: Value to check
            
        Returns:
            True if value appears to be noise
        """
        if not value or not isinstance(value, str):
            return False
        
        value = value.strip()
        
        # Check against noise patterns
        for pattern in self.NOISE_PATTERNS:
            if re.match(pattern, value, re.IGNORECASE):
                return True
        
        # Check if it's mostly non-Persian/Arabic characters and very short
        persian_arabic_chars = len(re.findall(r'[\u0600-\u06FF]', value))
        if len(value) < 4 and persian_arabic_chars == 0:
            return True
        
        return False
    
    def collapse_similar_values(self, values: List[str], similarity_threshold: float = 0.85) -> Dict[str, str]:
        """
        Collapse similar values into canonical forms.
        Uses simple heuristics for now (exact match after normalization).
        
        Args:
            values: List of values to collapse
            similarity_threshold: Not used in current simple implementation
            
        Returns:
            Dictionary mapping original -> canonical value
        """
        # Normalize all values
        normalized_to_originals = defaultdict(list)
        value_freq = Counter(values)
        
        for value in values:
            if self.is_noise(value):
                # Skip noise values
                continue
            
            normalized = self.normalize_text(value)
            if normalized:
                normalized_to_originals[normalized].append(value)
        
        # Build mapping: choose most frequent as canonical
        mapping = {}
        for normalized, originals in normalized_to_originals.items():
            if len(originals) > 1:
                # Multiple originals -> choose most frequent
                canonical = max(originals, key=lambda x: value_freq[x])
                for original in originals:
                    if original != canonical:
                        mapping[original] = canonical
            else:
                # Single original
                mapping[originals[0]] = originals[0]
        
        return mapping
    
    def clean_value(self, value: str, entity_name: Optional[str] = None) -> str:
        """
        Clean a single value.
        
        Args:
            value: Value to clean
            entity_name: Optional entity name for context-specific cleaning
            
        Returns:
            Cleaned value
        """
        if not value or not isinstance(value, str):
            return value
        
        # Check if it's noise
        if self.is_noise(value):
            return None  # Mark as noise to be filtered
        
        # Normalize
        cleaned = self.normalize_text(value)
        
        # Apply mapping if available
        if cleaned in self.value_mapping:
            cleaned = self.value_mapping[cleaned]
        
        return cleaned if cleaned else None
    
    def build_cleaning_from_dataframe(self, df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
        """
        Build cleaning mapping from DataFrame, grouped by entity name.
        
        Args:
            df: DataFrame with entity_name and entity_value columns
            
        Returns:
            Dictionary mapping entity_name -> {original_value -> cleaned_value}
        """
        all_mappings = {}
        
        # Process each entity name separately
        for entity_name in df['entity_name'].dropna().unique():
            entity_df = df[df['entity_name'] == entity_name]
            values = entity_df['entity_value'].dropna().unique().tolist()
            
            if not values:
                continue
            
            # Build mapping for this entity
            mapping = self.collapse_similar_values(values)
            all_mappings[entity_name] = mapping
            
            # Update global mapping
            self.value_mapping.update(mapping)
        
        return all_mappings
    
    def apply_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cleaning to DataFrame.
        
        Args:
            df: DataFrame with entity_name and entity_value columns
            
        Returns:
            DataFrame with cleaned entity_value column
        """
        df = df.copy()
        
        # Apply cleaning
        df['entity_value_cleaned'] = df.apply(
            lambda row: self.clean_value(
                row.get('entity_value'),
                row.get('entity_name')
            ),
            axis=1
        )
        
        # Filter out noise values
        df_cleaned = df[df['entity_value_cleaned'].notna()].copy()
        
        return df_cleaned
    
    def get_statistics(self, df_original: pd.DataFrame, df_cleaned: pd.DataFrame) -> Dict:
        """
        Get statistics about the cleaning process.
        
        Args:
            df_original: Original DataFrame
            df_cleaned: Cleaned DataFrame
            
        Returns:
            Dictionary with statistics
        """
        original_count = len(df_original)
        cleaned_count = len(df_cleaned)
        removed_count = original_count - cleaned_count
        removed_pct = (removed_count / original_count * 100) if original_count > 0 else 0
        
        original_unique_values = df_original['entity_value'].nunique()
        cleaned_unique_values = df_cleaned['entity_value_cleaned'].nunique()
        reduction = original_unique_values - cleaned_unique_values
        reduction_pct = (reduction / original_unique_values * 100) if original_unique_values > 0 else 0
        
        return {
            'original_record_count': original_count,
            'cleaned_record_count': cleaned_count,
            'removed_records': removed_count,
            'removed_percentage': round(removed_pct, 2),
            'original_unique_values': original_unique_values,
            'cleaned_unique_values': cleaned_unique_values,
            'value_reduction': reduction,
            'value_reduction_percentage': round(reduction_pct, 2)
        }


def main():
    """Main function for standalone execution."""
    import sys
    from pathlib import Path
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load data
    data_dir = Path("entities_dataset_v2")
    output_dir = Path("data_refactoring_output")
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Loading data...")
    from eda.data_loader import DataLoader
    
    loader = DataLoader(str(data_dir))
    raw_data = loader.load_all_json_files()
    df = loader.normalize_to_dataframe()
    
    logger.info(f"Loaded {len(df)} records")
    
    # Build cleaning
    logger.info("Building entity value cleaning...")
    cleaner = EntityValueCleaner()
    mappings = cleaner.build_cleaning_from_dataframe(df)
    
    # Apply cleaning
    logger.info("Applying cleaning...")
    df_cleaned = cleaner.apply_cleaning(df)
    
    # Get statistics
    stats = cleaner.get_statistics(df, df_cleaned)
    
    logger.info("=" * 80)
    logger.info("ENTITY VALUE CLEANING STATISTICS")
    logger.info("=" * 80)
    logger.info(f"Original records: {stats['original_record_count']}")
    logger.info(f"Cleaned records: {stats['cleaned_record_count']}")
    logger.info(f"Removed (noise): {stats['removed_records']} ({stats['removed_percentage']}%)")
    logger.info(f"Original unique values: {stats['original_unique_values']}")
    logger.info(f"Cleaned unique values: {stats['cleaned_unique_values']}")
    logger.info(f"Value reduction: {stats['value_reduction']} ({stats['value_reduction_percentage']}%)")
    
    # Show examples
    logger.info("\nSample cleaning examples:")
    sample = df_cleaned[
        df_cleaned['entity_value'] != df_cleaned['entity_value_cleaned']
    ][['entity_name', 'entity_value', 'entity_value_cleaned']].drop_duplicates().head(20)
    
    if len(sample) > 0:
        for _, row in sample.iterrows():
            logger.info(f"  '{row['entity_value']}' → '{row['entity_value_cleaned']}'")
    else:
        logger.info("No cleaning changes found in sample")
    
    # Save sample comparison
    sample_comparison_path = output_dir / "entity_value_cleaning_examples.csv"
    sample.to_csv(sample_comparison_path, index=False, encoding='utf-8')
    logger.info(f"\nSample comparison saved to: {sample_comparison_path}")


if __name__ == "__main__":
    main()
