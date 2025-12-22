"""
Entity Name Normalization Module
Normalizes entity names by handling Persian/Arabic character variations,
removing punctuation, and merging duplicates.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import Counter, defaultdict
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class EntityNameNormalizer:
    """Normalizes entity names for consistent tagging."""
    
    # Persian/Arabic character normalization mappings
    PERSIAN_ARABIC_NORMALIZATION = {
        # Arabic/Persian ی variations
        '\u064A': '\u06CC',  # Arabic ي → Persian ی
        '\u0649': '\u06CC',  # Arabic ى → Persian ی
        
        # Arabic/Persian ک variations
        '\u0643': '\u06A9',  # Arabic ك → Persian ک
        
        # Zero-width characters
        '\u200C': '',  # Zero-width non-joiner
        '\u200D': '',  # Zero-width joiner
        '\u200E': '',  # Left-to-right mark
        '\u200F': '',  # Right-to-left mark
        '\uFEFF': '',  # Zero-width no-break space
    }
    
    def __init__(self):
        """Initialize the normalizer."""
        self.mapping: Dict[str, str] = {}  # original -> normalized
        self.reverse_mapping: Dict[str, List[str]] = defaultdict(list)  # normalized -> [originals]
        
    def normalize_text(self, text: str) -> str:
        """
        Normalize a text string.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text
        """
        if not text or not isinstance(text, str):
            return text
        
        # Step 1: Normalize Persian/Arabic characters
        normalized = text
        for arabic_char, persian_char in self.PERSIAN_ARABIC_NORMALIZATION.items():
            normalized = normalized.replace(arabic_char, persian_char)
        
        # Step 2: Lowercase (for mixed case)
        normalized = normalized.lower()
        
        # Step 3: Remove punctuation and special characters (keep Persian/Arabic letters and spaces)
        # Keep: Persian/Arabic letters, digits, spaces
        normalized = re.sub(r'[^\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFFa-z0-9\s]', '', normalized)
        
        # Step 4: Remove underscores, hyphens, replace with spaces
        normalized = normalized.replace('_', ' ').replace('-', ' ').replace('/', ' ')
        
        # Step 5: Normalize whitespace (multiple spaces -> single space)
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Step 6: Strip leading/trailing whitespace
        normalized = normalized.strip()
        
        return normalized
    
    def find_duplicates(self, entity_names: List[str], similarity_threshold: float = 0.95) -> Dict[str, str]:
        """
        Find duplicate entity names using normalized comparison.
        
        Args:
            entity_names: List of entity names to check
            similarity_threshold: Minimum similarity to consider duplicates (not used in current implementation)
            
        Returns:
            Dictionary mapping original -> canonical form
        """
        # Normalize all names
        normalized_to_originals = defaultdict(list)
        for name in entity_names:
            normalized = self.normalize_text(name)
            if normalized:  # Skip empty normalizations
                normalized_to_originals[normalized].append(name)
        
        # Build mapping: for each group, choose the most frequent as canonical
        mapping = {}
        name_freq = Counter(entity_names)
        
        for normalized, originals in normalized_to_originals.items():
            if len(originals) > 1:
                # Multiple originals map to same normalized form - these are duplicates
                # Choose the most frequent one as canonical
                canonical = max(originals, key=lambda x: name_freq[x])
                for original in originals:
                    if original != canonical:
                        mapping[original] = canonical
            else:
                # Single original, map to itself
                mapping[originals[0]] = originals[0]
        
        # Also map all names to their normalized form (for consistency)
        for name in entity_names:
            normalized = self.normalize_text(name)
            if normalized and name not in mapping:
                # Check if normalized form already has a canonical
                if normalized in normalized_to_originals:
                    canonical = max(normalized_to_originals[normalized], key=lambda x: name_freq[x])
                    mapping[name] = canonical
                else:
                    mapping[name] = name
        
        return mapping
    
    def build_mapping_from_dataframe(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Build normalization mapping from a DataFrame with entity_name column.
        
        Args:
            df: DataFrame with entity_name column
            
        Returns:
            Dictionary mapping original -> normalized entity name
        """
        entity_names = df['entity_name'].dropna().unique().tolist()
        logger.info(f"Found {len(entity_names)} unique entity names")
        
        # Build mapping
        mapping = self.find_duplicates(entity_names)
        
        # Store mappings
        self.mapping = mapping
        
        # Build reverse mapping for statistics
        for original, normalized in mapping.items():
            self.reverse_mapping[normalized].append(original)
        
        return mapping
    
    def apply_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply normalization mapping to a DataFrame.
        
        Args:
            df: DataFrame with entity_name column
            
        Returns:
            DataFrame with normalized entity_name column
        """
        if not self.mapping:
            raise ValueError("Mapping not built. Call build_mapping_from_dataframe first.")
        
        df = df.copy()
        df['entity_name_normalized'] = df['entity_name'].map(self.mapping).fillna(df['entity_name'])
        
        return df
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the normalization.
        
        Returns:
            Dictionary with statistics
        """
        if not self.mapping:
            return {}
        
        total_originals = len(self.mapping)
        unique_normalized = len(self.reverse_mapping)
        reduction = total_originals - unique_normalized
        reduction_pct = (reduction / total_originals * 100) if total_originals > 0 else 0
        
        # Find groups with most duplicates
        duplicate_groups = {
            norm: originals 
            for norm, originals in self.reverse_mapping.items() 
            if len(originals) > 1
        }
        
        top_duplicate_groups = sorted(
            duplicate_groups.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )[:20]
        
        return {
            'total_original_entity_names': total_originals,
            'unique_normalized_entity_names': unique_normalized,
            'reduction_count': reduction,
            'reduction_percentage': round(reduction_pct, 2),
            'duplicate_groups_count': len(duplicate_groups),
            'top_20_duplicate_groups': [
                {
                    'canonical': norm,
                    'variants': variants,
                    'variant_count': len(variants)
                }
                for norm, variants in top_duplicate_groups
            ]
        }
    
    def save_mapping(self, output_path: Path):
        """
        Save the mapping to JSON file.
        
        Args:
            output_path: Path to save the mapping JSON file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        mapping_data = {
            'mapping': self.mapping,
            'reverse_mapping': {
                k: list(v) for k, v in self.reverse_mapping.items()
            },
            'statistics': self.get_statistics()
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved entity name mapping to {output_path}")
    
    def load_mapping(self, input_path: Path):
        """
        Load mapping from JSON file.
        
        Args:
            input_path: Path to load the mapping JSON file
        """
        input_path = Path(input_path)
        
        with open(input_path, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        
        self.mapping = mapping_data['mapping']
        self.reverse_mapping = {
            k: v if isinstance(v, list) else [v]
            for k, v in mapping_data['reverse_mapping'].items()
        }
        
        logger.info(f"Loaded entity name mapping from {input_path}")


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
    
    # Build normalization mapping
    logger.info("Building entity name normalization mapping...")
    normalizer = EntityNameNormalizer()
    mapping = normalizer.build_mapping_from_dataframe(df)
    
    # Get statistics
    stats = normalizer.get_statistics()
    
    logger.info("=" * 80)
    logger.info("ENTITY NAME NORMALIZATION STATISTICS")
    logger.info("=" * 80)
    logger.info(f"Original unique entity names: {stats['total_original_entity_names']}")
    logger.info(f"Normalized unique entity names: {stats['unique_normalized_entity_names']}")
    logger.info(f"Reduction: {stats['reduction_count']} ({stats['reduction_percentage']}%)")
    logger.info(f"Duplicate groups found: {stats['duplicate_groups_count']}")
    logger.info("")
    logger.info("Top 10 duplicate groups:")
    for i, group in enumerate(stats['top_20_duplicate_groups'][:10], 1):
        logger.info(f"  {i}. Canonical: '{group['canonical']}'")
        logger.info(f"     Variants ({group['variant_count']}): {group['variants'][:5]}")
        if len(group['variants']) > 5:
            logger.info(f"     ... and {len(group['variants']) - 5} more")
    
    # Save mapping
    mapping_path = output_dir / "entity_name_mapping.json"
    normalizer.save_mapping(mapping_path)
    
    logger.info(f"\nMapping saved to: {mapping_path}")
    
    # Apply mapping and show sample
    logger.info("\nApplying normalization to sample data...")
    df_normalized = normalizer.apply_mapping(df)
    
    # Show before/after comparison
    sample_comparison = df_normalized[
        df_normalized['entity_name'] != df_normalized['entity_name_normalized']
    ][['entity_name', 'entity_name_normalized']].drop_duplicates().head(20)
    
    if len(sample_comparison) > 0:
        logger.info("\nSample normalization examples:")
        for _, row in sample_comparison.iterrows():
            logger.info(f"  '{row['entity_name']}' → '{row['entity_name_normalized']}'")
    else:
        logger.info("No normalization changes found in sample (all names already normalized)")


if __name__ == "__main__":
    main()
