"""
Data Validation Module
Performs sanity checks and validation on the cleaned dataset.
"""

import json
from pathlib import Path
from typing import Dict, List, Set
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates cleaned dataset quality."""
    
    def __init__(self, output_dir: Path):
        """
        Initialize validator.
        
        Args:
            output_dir: Directory to save validation reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def validate_dataset(self, df: pd.DataFrame, controlled_tags: Set[str]) -> Dict:
        """
        Perform comprehensive validation.
        
        Args:
            df: Cleaned dataset DataFrame
            controlled_tags: Set of controlled tags
            
        Returns:
            Dictionary with validation results
        """
        results = {}
        
        # Basic statistics
        results['basic_stats'] = self._basic_statistics(df)
        
        # Tag distribution
        results['tag_distribution'] = self._tag_distribution(df)
        
        # Coverage analysis
        results['coverage'] = self._coverage_analysis(df, controlled_tags)
        
        # Top tags analysis
        results['top_tags'] = self._top_tags_analysis(df)
        
        # Quality checks
        results['quality_checks'] = self._quality_checks(df)
        
        return results
    
    def _basic_statistics(self, df: pd.DataFrame) -> Dict:
        """Compute basic statistics."""
        return {
            'total_images': len(df),
            'images_with_controlled_tags': len(df[df['num_controlled_tags'] > 0]),
            'images_with_long_tail_tags': len(df[df['num_long_tail_tags'] > 0]),
            'images_with_zero_controlled_tags': len(df[df['num_controlled_tags'] == 0]),
        }
    
    def _tag_distribution(self, df: pd.DataFrame) -> Dict:
        """Analyze tag distribution."""
        controlled_counts = df['num_controlled_tags'].values
        long_tail_counts = df['num_long_tail_tags'].values
        total_counts = df['num_total_tags'].values
        
        return {
            'controlled_tags': {
                'mean': float(np.mean(controlled_counts)),
                'median': float(np.median(controlled_counts)),
                'std': float(np.std(controlled_counts)),
                'min': int(np.min(controlled_counts)),
                'max': int(np.max(controlled_counts)),
                'percentiles': {
                    'p25': float(np.percentile(controlled_counts, 25)),
                    'p50': float(np.percentile(controlled_counts, 50)),
                    'p75': float(np.percentile(controlled_counts, 75)),
                    'p90': float(np.percentile(controlled_counts, 90)),
                    'p95': float(np.percentile(controlled_counts, 95)),
                    'p99': float(np.percentile(controlled_counts, 99)),
                }
            },
            'long_tail_tags': {
                'mean': float(np.mean(long_tail_counts)),
                'median': float(np.median(long_tail_counts)),
                'std': float(np.std(long_tail_counts)),
            },
            'total_tags': {
                'mean': float(np.mean(total_counts)),
                'median': float(np.median(total_counts)),
            }
        }
    
    def _coverage_analysis(self, df: pd.DataFrame, controlled_tags: Set[str]) -> Dict:
        """Analyze tag coverage."""
        # Count tag frequencies
        all_controlled_tags = []
        for tags in df['controlled_tags']:
            all_controlled_tags.extend(tags)
        
        tag_freq = Counter(all_controlled_tags)
        
        # Coverage metrics
        tags_used = len(tag_freq)
        tags_available = len(controlled_tags)
        coverage_pct = (tags_used / tags_available * 100) if tags_available > 0 else 0
        
        return {
            'controlled_tags_available': tags_available,
            'controlled_tags_used': tags_used,
            'coverage_percentage': round(coverage_pct, 2),
            'unused_tags_count': tags_available - tags_used,
        }
    
    def _top_tags_analysis(self, df: pd.DataFrame, top_n: int = 50) -> Dict:
        """Analyze top tags by frequency."""
        all_controlled_tags = []
        for tags in df['controlled_tags']:
            all_controlled_tags.extend(tags)
        
        tag_freq = Counter(all_controlled_tags)
        top_tags = tag_freq.most_common(top_n)
        
        return {
            'top_tags': [
                {'tag': tag, 'frequency': freq, 'percentage': round(freq / len(df) * 100, 2)}
                for tag, freq in top_tags
            ]
        }
    
    def _quality_checks(self, df: pd.DataFrame) -> Dict:
        """Perform quality checks."""
        checks = {}
        
        # Check for missing image URLs
        missing_urls = df['image_url'].isna().sum()
        checks['missing_image_urls'] = {
            'count': int(missing_urls),
            'percentage': round(missing_urls / len(df) * 100, 2),
            'status': 'PASS' if missing_urls == 0 else 'WARNING'
        }
        
        # Check for empty controlled tags (shouldn't happen after filtering)
        empty_controlled = (df['num_controlled_tags'] == 0).sum()
        checks['images_with_zero_controlled_tags'] = {
            'count': int(empty_controlled),
            'percentage': round(empty_controlled / len(df) * 100, 2),
            'status': 'PASS' if empty_controlled == 0 else 'FAIL'
        }
        
        # Check for duplicate image IDs
        duplicate_ids = df['image_id'].duplicated().sum()
        checks['duplicate_image_ids'] = {
            'count': int(duplicate_ids),
            'status': 'PASS' if duplicate_ids == 0 else 'FAIL'
        }
        
        return checks
    
    def create_plots(self, df: pd.DataFrame, results: Dict):
        """Create validation plots."""
        # Plot 1: Distribution of controlled tags per image
        plt.figure(figsize=(12, 6))
        controlled_counts = df['num_controlled_tags'].values
        
        plt.subplot(1, 2, 1)
        plt.hist(controlled_counts, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Number of Controlled Tags per Image')
        plt.ylabel('Number of Images')
        plt.title('Distribution of Controlled Tags per Image')
        plt.axvline(np.mean(controlled_counts), color='r', linestyle='--', 
                   label=f'Mean: {np.mean(controlled_counts):.2f}')
        plt.axvline(np.median(controlled_counts), color='g', linestyle='--', 
                   label=f'Median: {np.median(controlled_counts):.1f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Top 30 tags
        plt.subplot(1, 2, 2)
        top_tags = results['top_tags']['top_tags'][:30]
        tags = [item['tag'] for item in top_tags]
        freqs = [item['frequency'] for item in top_tags]
        
        plt.barh(range(len(tags)), freqs)
        plt.yticks(range(len(tags)), tags)
        plt.xlabel('Frequency')
        plt.title('Top 30 Controlled Tags by Frequency')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        plot_path = self.output_dir / "data_validation_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved validation plots to {plot_path}")
    
    def generate_report(self, results: Dict, original_stats: Dict = None) -> str:
        """
        Generate markdown validation report.
        
        Args:
            results: Validation results
            original_stats: Original dataset statistics for comparison
            
        Returns:
            Markdown report string
        """
        report = []
        report.append("# Data Validation Report")
        report.append("")
        report.append("## Basic Statistics")
        report.append("")
        basic = results['basic_stats']
        report.append(f"- **Total Images**: {basic['total_images']:,}")
        report.append(f"- **Images with Controlled Tags**: {basic['images_with_controlled_tags']:,}")
        report.append(f"- **Images with Long-Tail Tags**: {basic['images_with_long_tail_tags']:,}")
        report.append("")
        
        report.append("## Tag Distribution")
        report.append("")
        dist = results['tag_distribution']
        report.append("### Controlled Tags")
        report.append(f"- **Mean**: {dist['controlled_tags']['mean']:.2f}")
        report.append(f"- **Median**: {dist['controlled_tags']['median']:.1f}")
        report.append(f"- **Std**: {dist['controlled_tags']['std']:.2f}")
        report.append(f"- **Range**: {dist['controlled_tags']['min']} - {dist['controlled_tags']['max']}")
        report.append("")
        report.append("Percentiles:")
        for p, v in dist['controlled_tags']['percentiles'].items():
            report.append(f"- **{p}**: {v:.1f}")
        report.append("")
        
        report.append("## Coverage Analysis")
        report.append("")
        coverage = results['coverage']
        report.append(f"- **Controlled Tags Available**: {coverage['controlled_tags_available']:,}")
        report.append(f"- **Controlled Tags Used**: {coverage['controlled_tags_used']:,}")
        report.append(f"- **Coverage**: {coverage['coverage_percentage']:.2f}%")
        report.append(f"- **Unused Tags**: {coverage['unused_tags_count']:,}")
        report.append("")
        
        report.append("## Top 20 Tags by Frequency")
        report.append("")
        top_tags = results['top_tags']['top_tags'][:20]
        for i, tag_info in enumerate(top_tags, 1):
            report.append(f"{i}. **{tag_info['tag']}**: {tag_info['frequency']:,} occurrences ({tag_info['percentage']}%)")
        report.append("")
        
        report.append("## Quality Checks")
        report.append("")
        checks = results['quality_checks']
        for check_name, check_result in checks.items():
            status_emoji = "✅" if check_result['status'] == 'PASS' else "⚠️" if check_result['status'] == 'WARNING' else "❌"
            report.append(f"### {check_name.replace('_', ' ').title()} {status_emoji}")
            for key, value in check_result.items():
                if key != 'status':
                    report.append(f"- **{key.replace('_', ' ').title()}**: {value}")
            report.append("")
        
        if original_stats:
            report.append("## Comparison with Original Dataset")
            report.append("")
            report.append("| Metric | Original | Cleaned | Change |")
            report.append("|--------|----------|---------|--------|")
            # Add comparison rows here if needed
            report.append("")
        
        return "\n".join(report)
    
    def save_report(self, results: Dict, original_stats: Dict = None):
        """Save validation report."""
        report = self.generate_report(results, original_stats)
        
        report_path = self.output_dir / "data_validation_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Saved validation report to {report_path}")
        
        # Also save JSON for programmatic access
        json_path = self.output_dir / "data_validation_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved validation results to {json_path}")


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
    
    # Load cleaned dataset
    dataset_path = output_dir / "dataset_v3_cleaned.parquet"
    if not dataset_path.exists():
        logger.error(f"Cleaned dataset not found: {dataset_path}")
        logger.error("Please run build_clean_dataset.py first")
        return
    
    logger.info("Loading cleaned dataset...")
    df = pd.read_parquet(dataset_path)
    
    # Parse JSON strings back to lists (if they're strings)
    if isinstance(df['controlled_tags'].iloc[0], str):
        df['controlled_tags'] = df['controlled_tags'].apply(json.loads)
    if isinstance(df['long_tail_tags'].iloc[0], str):
        df['long_tail_tags'] = df['long_tail_tags'].apply(json.loads)
    
    logger.info(f"Loaded {len(df)} images")
    
    # Load controlled tags
    controlled_tags_path = output_dir / "controlled_tags.json"
    with open(controlled_tags_path, 'r', encoding='utf-8') as f:
        controlled_data = json.load(f)
    controlled_tags = set(controlled_data['tags'])
    
    # Validate
    logger.info("Validating dataset...")
    validator = DataValidator(output_dir)
    results = validator.validate_dataset(df, controlled_tags)
    
    # Create plots
    logger.info("Creating validation plots...")
    validator.create_plots(df, results)
    
    # Generate and save report
    logger.info("Generating validation report...")
    validator.save_report(results)
    
    logger.info("=" * 80)
    logger.info("VALIDATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Report saved to: {output_dir / 'data_validation_report.md'}")


if __name__ == "__main__":
    main()
