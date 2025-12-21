"""
Tag/Entity Analyzer Module
Analyzes tags, entities, their frequencies, and co-occurrences.
"""

from typing import Dict, List, Tuple, Any
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TagAnalyzer:
    """Analyzes tags and entities in the dataset."""
    
    def __init__(self, df: pd.DataFrame, image_df: pd.DataFrame):
        """
        Initialize the tag analyzer.
        
        Args:
            df: Normalized DataFrame with entity_name and entity_value columns
            image_df: Image-level DataFrame with all_tags column
        """
        self.df = df
        self.image_df = image_df
        self.tag_stats: Dict[str, Any] = {}
        
    def analyze_unique_tags(self) -> Dict[str, Any]:
        """
        Analyze unique entity names and values.
        
        Returns:
            Dictionary with unique tag statistics
        """
        # Unique entity names (tag types)
        unique_entity_names = self.df['entity_name'].dropna().unique()
        
        # Unique entity values (tag values)
        unique_entity_values = self.df['entity_value'].dropna().unique()
        
        # Unique tag combinations (entity_name:entity_value)
        tag_combinations = self.df[
            self.df['entity_name'].notna() & self.df['entity_value'].notna()
        ].apply(
            lambda row: f"{row['entity_name']}:{row['entity_value']}", 
            axis=1
        ).unique()
        
        self.tag_stats['unique_entity_names'] = len(unique_entity_names)
        self.tag_stats['unique_entity_values'] = len(unique_entity_values)
        self.tag_stats['unique_tag_combinations'] = len(tag_combinations)
        self.tag_stats['entity_names_list'] = sorted(unique_entity_names.tolist())
        
        return {
            'unique_entity_names': len(unique_entity_names),
            'unique_entity_values': len(unique_entity_values),
            'unique_tag_combinations': len(tag_combinations),
            'entity_names_list': sorted(unique_entity_names.tolist()),
            'entity_values_sample': sorted(unique_entity_values.tolist())[:20]  # Sample
        }
    
    def analyze_tag_frequency(self) -> pd.DataFrame:
        """
        Analyze frequency of each tag (entity_name:entity_value combination).
        
        Returns:
            DataFrame with tag frequencies sorted by frequency
        """
        # Create tag strings
        tag_df = self.df[
            self.df['entity_name'].notna() & self.df['entity_value'].notna()
        ].copy()
        
        tag_df['tag'] = tag_df.apply(
            lambda row: f"{row['entity_name']}:{row['entity_value']}", 
            axis=1
        )
        
        # Count frequencies
        tag_freq = tag_df['tag'].value_counts().reset_index()
        tag_freq.columns = ['tag', 'frequency']
        
        # Split tag back into entity_name and entity_value
        tag_freq[['entity_name', 'entity_value']] = tag_freq['tag'].str.split(':', n=1, expand=True)
        
        # Calculate percentage
        total_tag_occurrences = tag_freq['frequency'].sum()
        tag_freq['percentage'] = (tag_freq['frequency'] / total_tag_occurrences) * 100
        
        # Sort by frequency
        tag_freq = tag_freq.sort_values('frequency', ascending=False).reset_index(drop=True)
        
        return tag_freq
    
    def analyze_entity_name_frequency(self) -> pd.DataFrame:
        """
        Analyze frequency of entity names (tag types).
        
        Returns:
            DataFrame with entity name frequencies
        """
        entity_name_freq = self.df['entity_name'].value_counts().reset_index()
        entity_name_freq.columns = ['entity_name', 'frequency']
        
        total = entity_name_freq['frequency'].sum()
        entity_name_freq['percentage'] = (entity_name_freq['frequency'] / total) * 100
        
        return entity_name_freq.sort_values('frequency', ascending=False).reset_index(drop=True)
    
    def analyze_long_tail(self, tag_freq_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze long-tail distribution of tags.
        
        Args:
            tag_freq_df: DataFrame with tag frequencies
            
        Returns:
            Dictionary with long-tail statistics
        """
        frequencies = tag_freq_df['frequency'].values
        
        # Calculate percentiles
        percentiles = {
            'p50': np.percentile(frequencies, 50),
            'p75': np.percentile(frequencies, 75),
            'p90': np.percentile(frequencies, 90),
            'p95': np.percentile(frequencies, 95),
            'p99': np.percentile(frequencies, 99)
        }
        
        # Categorize tags
        total_tags = len(tag_freq_df)
        very_rare = len(tag_freq_df[tag_freq_df['frequency'] == 1])
        rare = len(tag_freq_df[tag_freq_df['frequency'] <= 5])
        common = len(tag_freq_df[tag_freq_df['frequency'] > 100])
        very_common = len(tag_freq_df[tag_freq_df['frequency'] > 1000])
        
        # Calculate coverage (how many tags account for X% of occurrences)
        cumulative_freq = tag_freq_df['frequency'].cumsum()
        total_occurrences = tag_freq_df['frequency'].sum()
        
        top_10_pct_tags = len(cumulative_freq[cumulative_freq <= total_occurrences * 0.1])
        top_50_pct_tags = len(cumulative_freq[cumulative_freq <= total_occurrences * 0.5])
        
        return {
            'percentiles': percentiles,
            'very_rare_tags': very_rare,
            'rare_tags': rare,
            'common_tags': common,
            'very_common_tags': very_common,
            'total_unique_tags': total_tags,
            'top_10_pct_coverage': top_10_pct_tags,
            'top_50_pct_coverage': top_50_pct_tags,
            'long_tail_ratio': rare / total_tags if total_tags > 0 else 0
        }
    
    def analyze_co_occurrence(self, top_n: int = 50) -> pd.DataFrame:
        """
        Analyze tag co-occurrence (which tags appear together on the same image).
        
        Args:
            top_n: Number of top tags to analyze for co-occurrence
            
        Returns:
            DataFrame with co-occurrence pairs and counts
        """
        # Get top N tags
        tag_freq = self.analyze_tag_frequency()
        top_tags = set(tag_freq.head(top_n)['tag'].tolist())
        
        # Build co-occurrence matrix
        co_occurrence = defaultdict(int)
        
        for tags in self.image_df['all_tags']:
            if not isinstance(tags, list) or len(tags) < 2:
                continue
            
            # Filter to only top tags
            filtered_tags = [tag for tag in tags if tag in top_tags]
            
            # Count pairs
            for i, tag1 in enumerate(filtered_tags):
                for tag2 in filtered_tags[i+1:]:
                    # Sort to avoid duplicates
                    pair = tuple(sorted([tag1, tag2]))
                    co_occurrence[pair] += 1
        
        # Convert to DataFrame
        if not co_occurrence:
            return pd.DataFrame(columns=['tag1', 'tag2', 'co_occurrence_count'])
        
        co_occurrence_df = pd.DataFrame([
            {'tag1': pair[0], 'tag2': pair[1], 'co_occurrence_count': count}
            for pair, count in co_occurrence.items()
        ])
        
        co_occurrence_df = co_occurrence_df.sort_values('co_occurrence_count', ascending=False)
        
        return co_occurrence_df
    
    def generate_tag_report(self) -> str:
        """
        Generate a human-readable tag analysis report.
        
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 80)
        report.append("TAG/ENTITY ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Unique tags
        unique_stats = self.analyze_unique_tags()
        report.append("UNIQUE TAGS")
        report.append("-" * 80)
        report.append(f"Unique entity names (tag types): {unique_stats['unique_entity_names']}")
        report.append(f"Unique entity values: {unique_stats['unique_entity_values']}")
        report.append(f"Unique tag combinations: {unique_stats['unique_tag_combinations']}")
        report.append("")
        
        # Entity names
        report.append("ENTITY NAMES (Tag Types)")
        report.append("-" * 80)
        entity_name_freq = self.analyze_entity_name_frequency()
        report.append(f"Top 10 entity names:")
        for idx, row in entity_name_freq.head(10).iterrows():
            report.append(f"  {row['entity_name']}: {row['frequency']} occurrences ({row['percentage']:.2f}%)")
        report.append("")
        
        # Tag frequency
        tag_freq = self.analyze_tag_frequency()
        report.append("TAG FREQUENCY")
        report.append("-" * 80)
        report.append(f"Total tag occurrences: {tag_freq['frequency'].sum()}")
        report.append(f"Top 20 most frequent tags:")
        for idx, row in tag_freq.head(20).iterrows():
            report.append(f"  {row['tag']}: {row['frequency']} occurrences ({row['percentage']:.2f}%)")
        report.append("")
        
        # Long-tail analysis
        long_tail = self.analyze_long_tail(tag_freq)
        report.append("LONG-TAIL ANALYSIS")
        report.append("-" * 80)
        report.append(f"Tags appearing only once: {long_tail['very_rare_tags']} ({long_tail['very_rare_tags']/long_tail['total_unique_tags']*100:.2f}%)")
        report.append(f"Tags appearing ≤5 times: {long_tail['rare_tags']} ({long_tail['rare_tags']/long_tail['total_unique_tags']*100:.2f}%)")
        report.append(f"Tags appearing >100 times: {long_tail['common_tags']} ({long_tail['common_tags']/long_tail['total_unique_tags']*100:.2f}%)")
        report.append(f"Tags appearing >1000 times: {long_tail['very_common_tags']} ({long_tail['very_common_tags']/long_tail['total_unique_tags']*100:.2f}%)")
        report.append(f"Long-tail ratio: {long_tail['long_tail_ratio']:.2%}")
        report.append("")
        report.append("Frequency percentiles:")
        for percentile, value in long_tail['percentiles'].items():
            report.append(f"  {percentile}: {value:.1f}")
        report.append("")
        
        # Co-occurrence
        co_occurrence = self.analyze_co_occurrence(top_n=50)
        if len(co_occurrence) > 0:
            report.append("TOP TAG CO-OCCURRENCES")
            report.append("-" * 80)
            report.append("Top 20 co-occurring tag pairs:")
            for idx, row in co_occurrence.head(20).iterrows():
                report.append(f"  {row['tag1']} <-> {row['tag2']}: {row['co_occurrence_count']} times")
        report.append("")
        
        return "\n".join(report)

