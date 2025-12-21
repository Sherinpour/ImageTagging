"""
Image-Level Analyzer Module
Analyzes tags per image and image-level statistics.
"""

from typing import Dict, Any
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ImageAnalyzer:
    """Analyzes image-level statistics and tag distributions."""
    
    def __init__(self, image_df: pd.DataFrame):
        """
        Initialize the image analyzer.
        
        Args:
            image_df: Image-level DataFrame with tag information
        """
        self.image_df = image_df
        
    def analyze_tags_per_image(self) -> Dict[str, Any]:
        """
        Analyze the distribution of tags per image.
        
        Returns:
            Dictionary with tags-per-image statistics
        """
        tag_counts = self.image_df['num_tags'].values
        
        stats = {
            'total_images': len(self.image_df),
            'images_with_zero_tags': int((tag_counts == 0).sum()),
            'images_with_one_tag': int((tag_counts == 1).sum()),
            'images_with_many_tags': int((tag_counts > 10).sum()),
            'images_with_very_many_tags': int((tag_counts > 20).sum()),
            'mean_tags_per_image': float(np.mean(tag_counts)),
            'median_tags_per_image': float(np.median(tag_counts)),
            'std_tags_per_image': float(np.std(tag_counts)),
            'min_tags_per_image': int(np.min(tag_counts)),
            'max_tags_per_image': int(np.max(tag_counts)),
            'percentiles': {
                'p25': float(np.percentile(tag_counts, 25)),
                'p50': float(np.percentile(tag_counts, 50)),
                'p75': float(np.percentile(tag_counts, 75)),
                'p90': float(np.percentile(tag_counts, 90)),
                'p95': float(np.percentile(tag_counts, 95)),
                'p99': float(np.percentile(tag_counts, 99))
            }
        }
        
        return stats
    
    def analyze_entity_types_per_image(self) -> Dict[str, Any]:
        """
        Analyze the distribution of entity types per image.
        
        Returns:
            Dictionary with entity-types-per-image statistics
        """
        entity_type_counts = self.image_df['num_entity_types'].values
        
        stats = {
            'mean_entity_types': float(np.mean(entity_type_counts)),
            'median_entity_types': float(np.median(entity_type_counts)),
            'std_entity_types': float(np.std(entity_type_counts)),
            'min_entity_types': int(np.min(entity_type_counts)),
            'max_entity_types': int(np.max(entity_type_counts))
        }
        
        return stats
    
    def analyze_images_by_group(self) -> pd.DataFrame:
        """
        Analyze tag distribution by group (category).
        
        Returns:
            DataFrame with group-level statistics
        """
        group_stats = self.image_df.groupby('group').agg({
            'num_tags': ['count', 'mean', 'median', 'std', 'min', 'max'],
            'num_entity_types': 'mean'
        }).round(2)
        
        group_stats.columns = ['image_count', 'avg_tags', 'median_tags', 'std_tags', 'min_tags', 'max_tags', 'avg_entity_types']
        group_stats = group_stats.sort_values('image_count', ascending=False)
        
        return group_stats
    
    def analyze_images_by_product(self) -> pd.DataFrame:
        """
        Analyze tag distribution by product type.
        
        Returns:
            DataFrame with product-level statistics
        """
        product_stats = self.image_df.groupby('product').agg({
            'num_tags': ['count', 'mean', 'median', 'std'],
            'num_entity_types': 'mean'
        }).round(2)
        
        product_stats.columns = ['image_count', 'avg_tags', 'median_tags', 'std_tags', 'avg_entity_types']
        product_stats = product_stats.sort_values('image_count', ascending=False)
        
        return product_stats
    
    def get_extreme_cases(self, n: int = 10) -> Dict[str, pd.DataFrame]:
        """
        Get images with extreme tag counts (zero tags, very many tags).
        
        Args:
            n: Number of examples to return
            
        Returns:
            Dictionary with DataFrames of extreme cases
        """
        zero_tags = self.image_df[self.image_df['num_tags'] == 0].head(n)
        many_tags = self.image_df.nlargest(n, 'num_tags')
        
        return {
            'zero_tags': zero_tags[['title', 'group', 'product', 'num_tags', 'image_url']],
            'many_tags': many_tags[['title', 'group', 'product', 'num_tags', 'image_url']]
        }
    
    def generate_image_report(self) -> str:
        """
        Generate a human-readable image-level analysis report.
        
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 80)
        report.append("IMAGE-LEVEL ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Tags per image
        tags_per_image = self.analyze_tags_per_image()
        report.append("TAGS PER IMAGE")
        report.append("-" * 80)
        report.append(f"Total images: {tags_per_image['total_images']}")
        report.append(f"Images with zero tags: {tags_per_image['images_with_zero_tags']} ({tags_per_image['images_with_zero_tags']/tags_per_image['total_images']*100:.2f}%)")
        report.append(f"Images with one tag: {tags_per_image['images_with_one_tag']} ({tags_per_image['images_with_one_tag']/tags_per_image['total_images']*100:.2f}%)")
        report.append(f"Images with >10 tags: {tags_per_image['images_with_many_tags']} ({tags_per_image['images_with_many_tags']/tags_per_image['total_images']*100:.2f}%)")
        report.append(f"Images with >20 tags: {tags_per_image['images_with_very_many_tags']} ({tags_per_image['images_with_very_many_tags']/tags_per_image['total_images']*100:.2f}%)")
        report.append("")
        report.append("Tag count statistics:")
        report.append(f"  Mean: {tags_per_image['mean_tags_per_image']:.2f}")
        report.append(f"  Median: {tags_per_image['median_tags_per_image']:.2f}")
        report.append(f"  Std: {tags_per_image['std_tags_per_image']:.2f}")
        report.append(f"  Min: {tags_per_image['min_tags_per_image']}")
        report.append(f"  Max: {tags_per_image['max_tags_per_image']}")
        report.append("")
        report.append("Percentiles:")
        for percentile, value in tags_per_image['percentiles'].items():
            report.append(f"  {percentile}: {value:.1f}")
        report.append("")
        
        # Entity types per image
        entity_types = self.analyze_entity_types_per_image()
        report.append("ENTITY TYPES PER IMAGE")
        report.append("-" * 80)
        report.append(f"  Mean: {entity_types['mean_entity_types']:.2f}")
        report.append(f"  Median: {entity_types['median_entity_types']:.2f}")
        report.append(f"  Min: {entity_types['min_entity_types']}")
        report.append(f"  Max: {entity_types['max_entity_types']}")
        report.append("")
        
        # By group
        group_stats = self.analyze_images_by_group()
        report.append("TAG DISTRIBUTION BY GROUP")
        report.append("-" * 80)
        report.append(group_stats.head(10).to_string())
        report.append("")
        
        # By product
        product_stats = self.analyze_images_by_product()
        report.append("TAG DISTRIBUTION BY PRODUCT (Top 10)")
        report.append("-" * 80)
        report.append(product_stats.head(10).to_string())
        report.append("")
        
        # Extreme cases
        extremes = self.get_extreme_cases(n=5)
        if len(extremes['zero_tags']) > 0:
            report.append("SAMPLE IMAGES WITH ZERO TAGS")
            report.append("-" * 80)
            for idx, row in extremes['zero_tags'].iterrows():
                report.append(f"  {row['title'][:60]}... ({row['group']}, {row['product']})")
        report.append("")
        
        if len(extremes['many_tags']) > 0:
            report.append("SAMPLE IMAGES WITH MANY TAGS")
            report.append("-" * 80)
            for idx, row in extremes['many_tags'].iterrows():
                report.append(f"  {row['title'][:60]}... ({row['num_tags']} tags)")
        report.append("")
        
        return "\n".join(report)

