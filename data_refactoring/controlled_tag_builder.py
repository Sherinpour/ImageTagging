"""
Controlled Tag Vocabulary Construction
Builds a controlled tag set suitable for production modeling.
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import Counter
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ControlledTagBuilder:
    """Builds controlled tag vocabulary from cleaned data."""
    
    def __init__(self, frequency_threshold: int = 20):
        """
        Initialize the builder.
        
        Args:
            frequency_threshold: Minimum frequency for a tag to be included in controlled set
        """
        self.frequency_threshold = frequency_threshold
        self.controlled_tags: Set[str] = set()
        self.long_tail_tags: Set[str] = set()
        self.tag_frequencies: Dict[str, int] = {}
        
    def build_vocabulary(self, df: pd.DataFrame) -> Tuple[Dict[str, int], Set[str], Set[str]]:
        """
        Build controlled tag vocabulary from cleaned DataFrame.
        
        Args:
            df: DataFrame with entity_name_normalized and entity_value_cleaned columns
            
        Returns:
            Tuple of (tag_frequencies, controlled_tags, long_tail_tags)
        """
        # Create tags from normalized entity names and cleaned values
        df_valid = df[
            df['entity_name_normalized'].notna() & 
            df['entity_value_cleaned'].notna()
        ].copy()
        
        df_valid['tag'] = df_valid.apply(
            lambda row: f"{row['entity_name_normalized']}:{row['entity_value_cleaned']}",
            axis=1
        )
        
        # Count tag frequencies
        tag_freq = df_valid['tag'].value_counts().to_dict()
        self.tag_frequencies = tag_freq
        
        # Split into controlled and long-tail
        controlled_tags = {
            tag for tag, freq in tag_freq.items() 
            if freq >= self.frequency_threshold
        }
        
        long_tail_tags = {
            tag for tag, freq in tag_freq.items() 
            if freq < self.frequency_threshold
        }
        
        self.controlled_tags = controlled_tags
        self.long_tail_tags = long_tail_tags
        
        return tag_freq, controlled_tags, long_tail_tags
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the vocabulary.
        
        Returns:
            Dictionary with statistics
        """
        total_tags = len(self.tag_frequencies)
        controlled_count = len(self.controlled_tags)
        long_tail_count = len(self.long_tail_tags)
        
        total_occurrences = sum(self.tag_frequencies.values())
        controlled_occurrences = sum(
            freq for tag, freq in self.tag_frequencies.items() 
            if tag in self.controlled_tags
        )
        long_tail_occurrences = total_occurrences - controlled_occurrences
        
        controlled_coverage = (controlled_occurrences / total_occurrences * 100) if total_occurrences > 0 else 0
        
        # Top controlled tags
        controlled_tag_freq = {
            tag: freq for tag, freq in self.tag_frequencies.items()
            if tag in self.controlled_tags
        }
        top_controlled = sorted(
            controlled_tag_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )[:50]
        
        return {
            'frequency_threshold': self.frequency_threshold,
            'total_unique_tags': total_tags,
            'controlled_tags_count': controlled_count,
            'long_tail_tags_count': long_tail_count,
            'controlled_tags_percentage': round(controlled_count / total_tags * 100, 2) if total_tags > 0 else 0,
            'total_tag_occurrences': total_occurrences,
            'controlled_tag_occurrences': controlled_occurrences,
            'long_tail_tag_occurrences': long_tail_occurrences,
            'controlled_coverage_percentage': round(controlled_coverage, 2),
            'top_50_controlled_tags': [
                {'tag': tag, 'frequency': freq}
                for tag, freq in top_controlled
            ]
        }
    
    def save_vocabulary(self, output_dir: Path):
        """
        Save controlled and long-tail tag vocabularies.
        
        Args:
            output_dir: Directory to save vocabulary files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save controlled tags with frequencies
        controlled_data = {
            'frequency_threshold': self.frequency_threshold,
            'tags': sorted(list(self.controlled_tags)),
            'tag_frequencies': {
                tag: self.tag_frequencies[tag]
                for tag in sorted(self.controlled_tags)
            }
        }
        
        controlled_path = output_dir / "controlled_tags.json"
        with open(controlled_path, 'w', encoding='utf-8') as f:
            json.dump(controlled_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(self.controlled_tags)} controlled tags to {controlled_path}")
        
        # Save long-tail tags
        long_tail_data = {
            'frequency_threshold': self.frequency_threshold,
            'tags': sorted(list(self.long_tail_tags)),
            'tag_frequencies': {
                tag: self.tag_frequencies[tag]
                for tag in sorted(self.long_tail_tags)
            }
        }
        
        long_tail_path = output_dir / "long_tail_tags.json"
        with open(long_tail_path, 'w', encoding='utf-8') as f:
            json.dump(long_tail_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(self.long_tail_tags)} long-tail tags to {long_tail_path}")
        
        return controlled_path, long_tail_path


def main():
    """Main function for standalone execution."""
    import sys
    from pathlib import Path
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Configuration
    frequency_threshold = 20  # Minimum frequency for controlled tags
    output_dir = Path("data_refactoring_output")
    output_dir.mkdir(exist_ok=True)
    
    # Load cleaned data (assuming it exists from previous steps)
    # For now, we'll load raw and apply normalization/cleaning
    logger.info("Loading and processing data...")
    from eda.data_loader import DataLoader
    from entity_name_normalizer import EntityNameNormalizer
    from entity_value_cleaner import EntityValueCleaner
    
    data_dir = Path("entities_dataset_v2")
    loader = DataLoader(str(data_dir))
    raw_data = loader.load_all_json_files()
    df = loader.normalize_to_dataframe()
    
    logger.info(f"Loaded {len(df)} records")
    
    # Apply normalization
    logger.info("Applying entity name normalization...")
    normalizer = EntityNameNormalizer()
    normalizer.build_mapping_from_dataframe(df)
    df = normalizer.apply_mapping(df)
    
    # Apply cleaning
    logger.info("Applying entity value cleaning...")
    cleaner = EntityValueCleaner()
    cleaner.build_cleaning_from_dataframe(df)
    df = cleaner.apply_cleaning(df)
    
    # Build vocabulary
    logger.info(f"Building controlled tag vocabulary (threshold: {frequency_threshold})...")
    builder = ControlledTagBuilder(frequency_threshold=frequency_threshold)
    tag_freq, controlled_tags, long_tail_tags = builder.build_vocabulary(df)
    
    # Get statistics
    stats = builder.get_statistics()
    
    logger.info("=" * 80)
    logger.info("CONTROLLED TAG VOCABULARY STATISTICS")
    logger.info("=" * 80)
    logger.info(f"Frequency threshold: {stats['frequency_threshold']}")
    logger.info(f"Total unique tags: {stats['total_unique_tags']}")
    logger.info(f"Controlled tags: {stats['controlled_tags_count']} ({stats['controlled_tags_percentage']}%)")
    logger.info(f"Long-tail tags: {stats['long_tail_tags_count']}")
    logger.info(f"Controlled tag coverage: {stats['controlled_coverage_percentage']}% of occurrences")
    logger.info("")
    logger.info("Top 20 controlled tags:")
    for i, tag_info in enumerate(stats['top_50_controlled_tags'][:20], 1):
        logger.info(f"  {i}. {tag_info['tag']}: {tag_info['frequency']} occurrences")
    
    # Save vocabulary
    builder.save_vocabulary(output_dir)
    
    logger.info(f"\nVocabulary saved to: {output_dir}")


if __name__ == "__main__":
    main()
