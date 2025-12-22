"""
Dataset Refactoring Script
Creates a cleaned, normalized dataset version (v3) ready for modeling.
"""

import json
from pathlib import Path
from typing import Dict, List, Set
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class CleanDatasetBuilder:
    """Builds cleaned dataset version."""
    
    def __init__(self, controlled_tags: Set[str]):
        """
        Initialize the builder.
        
        Args:
            controlled_tags: Set of controlled tags to use
        """
        self.controlled_tags = controlled_tags
        
    def build_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build cleaned dataset from normalized DataFrame.
        
        Args:
            df: DataFrame with normalized entity names and cleaned values
            
        Returns:
            Cleaned dataset with image-level aggregation
        """
        # Create tags from normalized data
        df_valid = df[
            df['entity_name_normalized'].notna() & 
            df['entity_value_cleaned'].notna()
        ].copy()
        
        df_valid['tag'] = df_valid.apply(
            lambda row: f"{row['entity_name_normalized']}:{row['entity_value_cleaned']}",
            axis=1
        )
        
        # Group by image (using random_key as image_id)
        image_data = []
        
        for image_id, group in df_valid.groupby('random_key'):
            # Get image metadata (first row has all metadata)
            first_row = group.iloc[0]
            
            # Collect all tags for this image
            all_tags = set(group['tag'].unique())
            
            # Split into controlled and long-tail
            controlled_tags_image = sorted(list(all_tags & self.controlled_tags))
            long_tail_tags_image = sorted(list(all_tags - self.controlled_tags))
            
            # Only include images with at least one controlled tag
            if len(controlled_tags_image) > 0:
                image_data.append({
                    'image_id': image_id,
                    'image_url': first_row.get('image_url'),
                    'title': first_row.get('title'),
                    'group': first_row.get('group'),
                    'product': first_row.get('product'),
                    'controlled_tags': controlled_tags_image,
                    'long_tail_tags': long_tail_tags_image,
                    'num_controlled_tags': len(controlled_tags_image),
                    'num_long_tail_tags': len(long_tail_tags_image),
                    'num_total_tags': len(all_tags)
                })
        
        # Create DataFrame
        df_clean = pd.DataFrame(image_data)
        
        return df_clean
    
    def save_dataset(self, df: pd.DataFrame, output_path: Path, format: str = 'parquet'):
        """
        Save cleaned dataset.
        
        Args:
            df: Cleaned dataset DataFrame
            output_path: Path to save the dataset
            format: Format to save ('parquet' or 'csv')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert lists to JSON strings for both formats
        df_save = df.copy()
        df_save['controlled_tags'] = df_save['controlled_tags'].apply(
            lambda x: json.dumps(x) if isinstance(x, list) else x
        )
        df_save['long_tail_tags'] = df_save['long_tail_tags'].apply(
            lambda x: json.dumps(x) if isinstance(x, list) else x
        )
        
        if format == 'parquet':
            try:
                df_save.to_parquet(output_path, index=False, engine='pyarrow')
            except ImportError:
                logger.warning("pyarrow not available, falling back to CSV format")
                output_path = output_path.with_suffix('.csv')
                df_save.to_csv(output_path, index=False, encoding='utf-8')
        else:
            df_save.to_csv(output_path, index=False, encoding='utf-8')
        
        logger.info(f"Saved cleaned dataset ({len(df)} images) to {output_path}")
    
    def get_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Get statistics about the cleaned dataset.
        
        Args:
            df: Cleaned dataset DataFrame
            
        Returns:
            Dictionary with statistics
        """
        total_images = len(df)
        
        # Tag distribution
        controlled_tag_counts = df['num_controlled_tags'].values
        long_tail_tag_counts = df['num_long_tail_tags'].values
        total_tag_counts = df['num_total_tags'].values
        
        # Collect all controlled tags
        all_controlled_tags = set()
        for tags in df['controlled_tags']:
            all_controlled_tags.update(tags)
        
        stats = {
            'total_images': total_images,
            'unique_controlled_tags_used': len(all_controlled_tags),
            'avg_controlled_tags_per_image': float(np.mean(controlled_tag_counts)),
            'median_controlled_tags_per_image': float(np.median(controlled_tag_counts)),
            'min_controlled_tags_per_image': int(np.min(controlled_tag_counts)),
            'max_controlled_tags_per_image': int(np.max(controlled_tag_counts)),
            'avg_long_tail_tags_per_image': float(np.mean(long_tail_tag_counts)),
            'avg_total_tags_per_image': float(np.mean(total_tag_counts)),
            'images_with_1_controlled_tag': int((controlled_tag_counts == 1).sum()),
            'images_with_2_controlled_tags': int((controlled_tag_counts == 2).sum()),
            'images_with_3_controlled_tags': int((controlled_tag_counts == 3).sum()),
            'images_with_4plus_controlled_tags': int((controlled_tag_counts >= 4).sum()),
        }
        
        return stats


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
    output_dir = Path("data_refactoring_output")
    output_dir.mkdir(exist_ok=True)
    
    # Load controlled tags
    controlled_tags_path = output_dir / "controlled_tags.json"
    if not controlled_tags_path.exists():
        logger.error(f"Controlled tags file not found: {controlled_tags_path}")
        logger.error("Please run controlled_tag_builder.py first")
        return
    
    with open(controlled_tags_path, 'r', encoding='utf-8') as f:
        controlled_data = json.load(f)
    
    controlled_tags = set(controlled_data['tags'])
    logger.info(f"Loaded {len(controlled_tags)} controlled tags")
    
    # Load and process data
    logger.info("Loading and processing data...")
    from eda.data_loader import DataLoader
    from entity_name_normalizer import EntityNameNormalizer
    from entity_value_cleaner import EntityValueCleaner
    
    data_dir = Path("entities_dataset_v2")
    loader = DataLoader(str(data_dir))
    raw_data = loader.load_all_json_files()
    df = loader.normalize_to_dataframe()
    
    logger.info(f"Loaded {len(df)} records from {len(raw_data)} images")
    
    # Apply normalization
    logger.info("Applying entity name normalization...")
    normalizer = EntityNameNormalizer()
    mapping_path = output_dir / "entity_name_mapping.json"
    if mapping_path.exists():
        normalizer.load_mapping(mapping_path)
        logger.info("Loaded existing entity name mapping")
    else:
        normalizer.build_mapping_from_dataframe(df)
        normalizer.save_mapping(mapping_path)
    
    df = normalizer.apply_mapping(df)
    
    # Apply cleaning
    logger.info("Applying entity value cleaning...")
    cleaner = EntityValueCleaner()
    cleaner.build_cleaning_from_dataframe(df)
    df = cleaner.apply_cleaning(df)
    
    # Build cleaned dataset
    logger.info("Building cleaned dataset...")
    builder = CleanDatasetBuilder(controlled_tags)
    df_clean = builder.build_dataset(df)
    
    # Get statistics
    stats = builder.get_statistics(df_clean)
    
    logger.info("=" * 80)
    logger.info("CLEANED DATASET STATISTICS")
    logger.info("=" * 80)
    logger.info(f"Total images (with controlled tags): {stats['total_images']}")
    logger.info(f"Unique controlled tags used: {stats['unique_controlled_tags_used']}")
    logger.info(f"Average controlled tags per image: {stats['avg_controlled_tags_per_image']:.2f}")
    logger.info(f"Median controlled tags per image: {stats['median_controlled_tags_per_image']:.1f}")
    logger.info(f"Range: {stats['min_controlled_tags_per_image']} - {stats['max_controlled_tags_per_image']}")
    logger.info("")
    logger.info("Tag distribution:")
    logger.info(f"  Images with 1 controlled tag: {stats['images_with_1_controlled_tag']}")
    logger.info(f"  Images with 2 controlled tags: {stats['images_with_2_controlled_tags']}")
    logger.info(f"  Images with 3 controlled tags: {stats['images_with_3_controlled_tags']}")
    logger.info(f"  Images with 4+ controlled tags: {stats['images_with_4plus_controlled_tags']}")
    
    # Save dataset
    dataset_path = output_dir / "dataset_v3_cleaned.parquet"
    builder.save_dataset(df_clean, dataset_path, format='parquet')
    
    # Also save as CSV for easy inspection
    csv_path = output_dir / "dataset_v3_cleaned.csv"
    builder.save_dataset(df_clean, csv_path, format='csv')
    
    logger.info(f"\nCleaned dataset saved to:")
    logger.info(f"  - {dataset_path}")
    logger.info(f"  - {csv_path}")


if __name__ == "__main__":
    main()
