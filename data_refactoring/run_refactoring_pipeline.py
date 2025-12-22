"""
Main Data Refactoring Pipeline
Orchestrates the entire data refactoring process.
"""

import sys
from pathlib import Path
import logging
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eda.data_loader import DataLoader
from data_refactoring.entity_name_normalizer import EntityNameNormalizer
from data_refactoring.entity_value_cleaner import EntityValueCleaner
from data_refactoring.controlled_tag_builder import ControlledTagBuilder
from data_refactoring.build_clean_dataset import CleanDatasetBuilder
from data_refactoring.data_validation import DataValidator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main refactoring pipeline."""
    # Configuration
    data_dir = Path("entities_dataset_v2")
    output_dir = Path("data_refactoring_output")
    output_dir.mkdir(exist_ok=True)
    
    frequency_threshold = 20  # Minimum frequency for controlled tags
    
    logger.info("=" * 80)
    logger.info("DATA REFACTORING PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Frequency threshold: {frequency_threshold}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("")
    
    # Step 1: Load data
    logger.info("[Step 1/6] Loading raw data...")
    loader = DataLoader(str(data_dir))
    raw_data = loader.load_all_json_files()
    df = loader.normalize_to_dataframe()
    
    original_image_count = len(loader.get_image_level_dataframe())
    logger.info(f"Loaded {len(raw_data)} records from {original_image_count:,} images")
    logger.info(f"Created normalized DataFrame with {len(df):,} rows")
    
    # Step 2: Entity Name Normalization
    logger.info("\n[Step 2/6] Normalizing entity names...")
    normalizer = EntityNameNormalizer()
    normalizer.build_mapping_from_dataframe(df)
    df = normalizer.apply_mapping(df)
    
    norm_stats = normalizer.get_statistics()
    logger.info(f"Reduced entity names: {norm_stats['total_original_entity_names']} → {norm_stats['unique_normalized_entity_names']} "
                f"({norm_stats['reduction_percentage']:.1f}% reduction)")
    
    # Save mapping
    mapping_path = output_dir / "entity_name_mapping.json"
    normalizer.save_mapping(mapping_path)
    
    # Step 3: Entity Value Cleaning
    logger.info("\n[Step 3/6] Cleaning entity values...")
    cleaner = EntityValueCleaner()
    cleaner.build_cleaning_from_dataframe(df)
    df = cleaner.apply_cleaning(df)
    
    clean_stats = cleaner.get_statistics(df, df)
    logger.info(f"Records after cleaning: {len(df):,}")
    logger.info(f"Unique values: {clean_stats['original_unique_values']} → {clean_stats['cleaned_unique_values']} "
                f"({clean_stats['value_reduction_percentage']:.1f}% reduction)")
    
    # Step 4: Build Controlled Tag Vocabulary
    logger.info(f"\n[Step 4/6] Building controlled tag vocabulary (threshold: {frequency_threshold})...")
    builder = ControlledTagBuilder(frequency_threshold=frequency_threshold)
    tag_freq, controlled_tags, long_tail_tags = builder.build_vocabulary(df)
    
    vocab_stats = builder.get_statistics()
    logger.info(f"Total unique tags: {vocab_stats['total_unique_tags']:,}")
    logger.info(f"Controlled tags: {vocab_stats['controlled_tags_count']:,} "
                f"({vocab_stats['controlled_tags_percentage']:.1f}%)")
    logger.info(f"Long-tail tags: {vocab_stats['long_tail_tags_count']:,}")
    logger.info(f"Controlled tag coverage: {vocab_stats['controlled_coverage_percentage']:.1f}% of occurrences")
    
    # Save vocabulary
    builder.save_vocabulary(output_dir)
    
    # Step 5: Build Cleaned Dataset
    logger.info("\n[Step 5/6] Building cleaned dataset...")
    dataset_builder = CleanDatasetBuilder(controlled_tags)
    df_clean = dataset_builder.build_dataset(df)
    
    dataset_stats = dataset_builder.get_statistics(df_clean)
    logger.info(f"Images with controlled tags: {dataset_stats['total_images']:,}")
    logger.info(f"Average controlled tags per image: {dataset_stats['avg_controlled_tags_per_image']:.2f}")
    logger.info(f"Unique controlled tags used: {dataset_stats['unique_controlled_tags_used']:,}")
    
    # Save dataset
    dataset_path = output_dir / "dataset_v3_cleaned.parquet"
    csv_path = output_dir / "dataset_v3_cleaned.csv"
    dataset_builder.save_dataset(df_clean, dataset_path, format='parquet')
    dataset_builder.save_dataset(df_clean, csv_path, format='csv')
    
    # Step 6: Validation
    logger.info("\n[Step 6/6] Validating cleaned dataset...")
    validator = DataValidator(output_dir)
    validation_results = validator.validate_dataset(df_clean, controlled_tags)
    
    # Create plots
    validator.create_plots(df_clean, validation_results)
    
    # Generate report
    original_stats = {
        'total_images': original_image_count,
        'unique_tags': vocab_stats['total_unique_tags'],
    }
    validator.save_report(validation_results, original_stats)
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nOutput files saved to: {output_dir}")
    logger.info("\nKey outputs:")
    logger.info(f"  - Entity name mapping: {mapping_path}")
    logger.info(f"  - Controlled tags: {output_dir / 'controlled_tags.json'}")
    logger.info(f"  - Long-tail tags: {output_dir / 'long_tail_tags.json'}")
    logger.info(f"  - Cleaned dataset: {dataset_path}")
    logger.info(f"  - Validation report: {output_dir / 'data_validation_report.md'}")
    
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY STATISTICS")
    logger.info("=" * 80)
    logger.info(f"Original images: {original_image_count:,}")
    logger.info(f"Cleaned images (with controlled tags): {dataset_stats['total_images']:,}")
    logger.info(f"Image retention: {dataset_stats['total_images'] / original_image_count * 100:.1f}%")
    logger.info("")
    logger.info(f"Original entity names: {norm_stats['total_original_entity_names']:,}")
    logger.info(f"Normalized entity names: {norm_stats['unique_normalized_entity_names']:,}")
    logger.info("")
    logger.info(f"Original unique tags: {vocab_stats['total_unique_tags']:,}")
    logger.info(f"Controlled tags: {vocab_stats['controlled_tags_count']:,}")
    logger.info(f"Controlled tag coverage: {vocab_stats['controlled_coverage_percentage']:.1f}%")
    logger.info("")
    logger.info("✅ Dataset is now ready for modeling!")


if __name__ == "__main__":
    main()
