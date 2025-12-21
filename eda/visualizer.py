"""
Visualization Module
Creates EDA plots and visualizations.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import os
import shutil

# Try to import Persian text shaping libraries
try:
    import arabic_reshaper
    import bidi.algorithm as bidi
    HAS_PERSIAN_SUPPORT = True
except ImportError:
    HAS_PERSIAN_SUPPORT = False
    logger.warning("arabic-reshaper and python-bidi not installed. Persian text may not render correctly.")
    logger.warning("Install with: pip install arabic-reshaper python-bidi")

logger = logging.getLogger(__name__)

# Clear matplotlib font cache to detect newly installed fonts
def clear_matplotlib_cache():
    """Clear matplotlib font cache."""
    cache_dir = Path.home() / '.cache' / 'matplotlib'
    if cache_dir.exists():
        try:
            shutil.rmtree(cache_dir)
            logger.info("Cleared matplotlib font cache")
        except Exception as e:
            logger.warning(f"Could not clear matplotlib cache: {e}")

# Configure font for Persian/Farsi text
def setup_persian_font():
    """Setup a font that supports Persian/Farsi characters."""
    # Clear cache first to detect newly installed fonts
    clear_matplotlib_cache()
    
    # Rebuild font manager to detect new fonts
    try:
        # Try different methods to rebuild font cache
        if hasattr(fm, '_rebuild'):
            fm._rebuild()
        elif hasattr(fm.fontManager, 'addfont'):
            # Force font manager to rescan
            pass
    except:
        pass
    
    # List of fonts that support Persian/Arabic (in order of preference)
    persian_fonts = [
        'Vazir',           # Persian-specific font
        'Tahoma',          # Common on Windows, supports Persian
        'Arial Unicode MS', # Good Unicode support
        'Noto Sans Arabic', # Google's Noto font
        'DejaVu Sans',     # Fallback with some support
        'Arial',           # Sometimes has Persian support
    ]
    
    # Try to find an available font
    available_fonts = {}
    for font in fm.fontManager.ttflist:
        font_name_lower = font.name.lower()
        if font_name_lower not in available_fonts:
            available_fonts[font_name_lower] = font.name
    
    for font_name in persian_fonts:
        font_name_lower = font_name.lower()
        if font_name_lower in available_fonts:
            actual_font = available_fonts[font_name_lower]
            plt.rcParams['font.family'] = actual_font
            logger.info(f"Using font: {actual_font} for Persian text rendering")
            return actual_font
    
    # Try to find any font with Arabic/Persian in the name
    for font_name_lower, font_name in available_fonts.items():
        if 'arabic' in font_name_lower or 'persian' in font_name_lower or 'vazir' in font_name_lower:
            plt.rcParams['font.family'] = font_name
            logger.info(f"Using font: {font_name} for Persian text rendering")
            return font_name
    
    # If no Persian font found, use DejaVu Sans as it has some Unicode support
    plt.rcParams['font.family'] = 'DejaVu Sans'
    logger.warning("No dedicated Persian font found. Using DejaVu Sans (may have limited Persian support).")
    logger.warning("For better Persian text rendering, consider installing Vazir font.")
    return 'DejaVu Sans'

# Setup Persian font
PERSIAN_FONT = setup_persian_font()

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
# Enable right-to-left text support
plt.rcParams['axes.unicode_minus'] = False

# Check if running in interactive environment
SHOW_PLOTS = os.getenv('SHOW_PLOTS', 'False').lower() == 'true'


class Visualizer:
    """Creates visualizations for EDA."""
    
    def __init__(self, output_dir: str = "eda_output"):
        """
        Initialize the visualizer.
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.persian_font = PERSIAN_FONT
    
    def _reshape_persian_text(self, text):
        """Reshape Persian text for proper rendering."""
        if not text or not isinstance(text, str):
            return text
        
        if not HAS_PERSIAN_SUPPORT:
            return text
        
        try:
            # Reshape Arabic/Persian text
            reshaped_text = arabic_reshaper.reshape(text)
            # Apply bidirectional algorithm
            bidi_text = bidi.get_display(reshaped_text)
            return bidi_text
        except Exception as e:
            logger.warning(f"Error reshaping Persian text: {e}")
            return text
    
    def _set_persian_font_properties(self):
        """Set font properties for Persian text rendering."""
        # Set font properties
        font_prop = fm.FontProperties()
        if self.persian_font and self.persian_font != 'DejaVu Sans':
            try:
                font_prop.set_family(self.persian_font)
            except:
                pass
        return font_prop
    
    def _configure_plot_for_persian(self, ax=None):
        """Configure plot axes for Persian text rendering."""
        if ax is None:
            ax = plt.gca()
        
        # Set font for all text elements
        font_prop = self._set_persian_font_properties()
        
        # Apply font and reshape Persian text for labels
        for label in ax.get_xticklabels():
            text = label.get_text()
            if text:
                reshaped = self._reshape_persian_text(text)
                label.set_text(reshaped)
            label.set_fontproperties(font_prop)
        
        for label in ax.get_yticklabels():
            text = label.get_text()
            if text:
                reshaped = self._reshape_persian_text(text)
                label.set_text(reshaped)
            label.set_fontproperties(font_prop)
        
        # Apply to axis labels and title
        xlabel = ax.get_xlabel()
        if xlabel:
            ax.set_xlabel(self._reshape_persian_text(xlabel), fontproperties=font_prop)
        
        ylabel = ax.get_ylabel()
        if ylabel:
            ax.set_ylabel(self._reshape_persian_text(ylabel), fontproperties=font_prop)
        
        title = ax.get_title()
        if title:
            ax.set_title(self._reshape_persian_text(title), fontproperties=font_prop)
        
        return ax
        
    def plot_top_tags(self, tag_freq_df: pd.DataFrame, top_n: int = 30, save: bool = True):
        """
        Plot top N most frequent tags.
        
        Args:
            tag_freq_df: DataFrame with tag frequencies
            top_n: Number of top tags to plot
            save: Whether to save the plot
        """
        top_tags = tag_freq_df.head(top_n)
        
        plt.figure(figsize=(14, 8))
        ax = sns.barplot(data=top_tags, y='tag', x='frequency', palette='viridis')
        ax.set_xlabel('Frequency', fontsize=12)
        ax.set_ylabel('Tag', fontsize=12)
        ax.set_title(f'Top {top_n} Most Frequent Tags', fontsize=14, fontweight='bold')
        
        # Configure for Persian text
        self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'top_tags.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved top tags plot to {self.output_dir / 'top_tags.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    
    def plot_tag_frequency_distribution(self, tag_freq_df: pd.DataFrame, log_scale: bool = True, save: bool = True):
        """
        Plot the distribution of tag frequencies.
        
        Args:
            tag_freq_df: DataFrame with tag frequencies
            log_scale: Whether to use log scale
            save: Whether to save the plot
        """
        frequencies = tag_freq_df['frequency'].values
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Histogram
        axes[0].hist(frequencies, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Tag Frequency', fontsize=12)
        axes[0].set_ylabel('Number of Tags', fontsize=12)
        axes[0].set_title('Tag Frequency Distribution', fontsize=14, fontweight='bold')
        if log_scale:
            axes[0].set_yscale('log')
            axes[0].set_xscale('log')
        
        # Cumulative distribution
        sorted_freq = np.sort(frequencies)[::-1]
        cumulative = np.cumsum(sorted_freq)
        cumulative_pct = (cumulative / cumulative[-1]) * 100
        
        axes[1].plot(range(len(sorted_freq)), cumulative_pct, linewidth=2)
        axes[1].axhline(y=50, color='r', linestyle='--', label='50% of occurrences')
        axes[1].axhline(y=90, color='orange', linestyle='--', label='90% of occurrences')
        axes[1].set_xlabel('Tag Rank', fontsize=12)
        axes[1].set_ylabel('Cumulative % of Occurrences', fontsize=12)
        axes[1].set_title('Cumulative Tag Frequency Distribution', fontsize=14, fontweight='bold')
        axes[1].legend()
        if log_scale:
            axes[1].set_xscale('log')
        
        # Configure for Persian text
        for ax in axes:
            self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'tag_frequency_distribution.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved tag frequency distribution plot to {self.output_dir / 'tag_frequency_distribution.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    
    def plot_tags_per_image(self, image_df: pd.DataFrame, save: bool = True):
        """
        Plot the distribution of tags per image.
        
        Args:
            image_df: Image-level DataFrame
            save: Whether to save the plot
        """
        tag_counts = image_df['num_tags'].values
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Histogram
        axes[0].hist(tag_counts, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        axes[0].set_xlabel('Number of Tags per Image', fontsize=12)
        axes[0].set_ylabel('Number of Images', fontsize=12)
        axes[0].set_title('Distribution of Tags per Image', fontsize=14, fontweight='bold')
        axes[0].axvline(np.mean(tag_counts), color='r', linestyle='--', label=f'Mean: {np.mean(tag_counts):.2f}')
        axes[0].axvline(np.median(tag_counts), color='g', linestyle='--', label=f'Median: {np.median(tag_counts):.2f}')
        axes[0].legend()
        
        # Box plot
        axes[1].boxplot(tag_counts, vert=True)
        axes[1].set_ylabel('Number of Tags per Image', fontsize=12)
        axes[1].set_title('Box Plot: Tags per Image', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # Configure for Persian text
        for ax in axes:
            self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'tags_per_image.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved tags per image plot to {self.output_dir / 'tags_per_image.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    
    def plot_entity_name_frequency(self, entity_name_freq_df: pd.DataFrame, top_n: int = 20, save: bool = True):
        """
        Plot frequency of entity names (tag types).
        
        Args:
            entity_name_freq_df: DataFrame with entity name frequencies
            top_n: Number of top entity names to plot
            save: Whether to save the plot
        """
        top_entities = entity_name_freq_df.head(top_n).copy()
        
        # Reshape Persian text in the entity_name column
        if 'entity_name' in top_entities.columns and HAS_PERSIAN_SUPPORT:
            top_entities['entity_name'] = top_entities['entity_name'].apply(self._reshape_persian_text)
        
        plt.figure(figsize=(12, 8))
        ax = sns.barplot(data=top_entities, y='entity_name', x='frequency', palette='coolwarm')
        ax.set_xlabel('Frequency', fontsize=12)
        ax.set_ylabel('Entity Name (Tag Type)', fontsize=12)
        ax.set_title(f'Top {top_n} Most Frequent Entity Names', fontsize=14, fontweight='bold')
        
        # Configure for Persian text
        self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'entity_name_frequency.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved entity name frequency plot to {self.output_dir / 'entity_name_frequency.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    
    def plot_co_occurrence_heatmap(self, co_occurrence_df: pd.DataFrame, top_n: int = 20, save: bool = True):
        """
        Plot a heatmap of tag co-occurrences.
        
        Args:
            co_occurrence_df: DataFrame with co-occurrence pairs
            top_n: Number of top tags to include
            save: Whether to save the plot
        """
        if len(co_occurrence_df) == 0:
            logger.warning("No co-occurrence data to plot")
            return
        
        # Get top N tags by co-occurrence
        top_pairs = co_occurrence_df.head(top_n * 2)  # Get more to ensure we have enough unique tags
        
        # Build matrix
        all_tags = set(top_pairs['tag1'].tolist() + top_pairs['tag2'].tolist())
        all_tags = sorted(list(all_tags))[:top_n]  # Limit to top N
        
        if len(all_tags) < 2:
            logger.warning("Not enough tags for heatmap")
            return
        
        # Reshape Persian text for tags
        if HAS_PERSIAN_SUPPORT:
            all_tags_reshaped = [self._reshape_persian_text(tag) for tag in all_tags]
        else:
            all_tags_reshaped = all_tags
        
        # Create mapping from original to reshaped
        tag_mapping = dict(zip(all_tags, all_tags_reshaped))
        
        # Create matrix with reshaped tags
        matrix = pd.DataFrame(0, index=all_tags_reshaped, columns=all_tags_reshaped)
        
        for _, row in top_pairs.iterrows():
            tag1, tag2 = row['tag1'], row['tag2']
            if tag1 in tag_mapping and tag2 in tag_mapping:
                reshaped_tag1 = tag_mapping[tag1]
                reshaped_tag2 = tag_mapping[tag2]
                matrix.loc[reshaped_tag1, reshaped_tag2] = row['co_occurrence_count']
                matrix.loc[reshaped_tag2, reshaped_tag1] = row['co_occurrence_count']  # Symmetric
        
        # Plot
        plt.figure(figsize=(14, 12))
        ax = sns.heatmap(matrix, annot=True, fmt='d', cmap='YlOrRd', cbar_kws={'label': 'Co-occurrence Count'})
        plt.title(f'Tag Co-occurrence Heatmap (Top {len(all_tags)} Tags)', fontsize=14, fontweight='bold')
        
        # Configure for Persian text
        self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'co_occurrence_heatmap.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved co-occurrence heatmap to {self.output_dir / 'co_occurrence_heatmap.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()
    
    def plot_tags_by_group(self, group_stats_df: pd.DataFrame, top_n: int = 15, save: bool = True):
        """
        Plot average tags per image by group.
        
        Args:
            group_stats_df: DataFrame with group-level statistics
            top_n: Number of top groups to plot
            save: Whether to save the plot
        """
        top_groups = group_stats_df.head(top_n)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Average tags
        axes[0].barh(range(len(top_groups)), top_groups['avg_tags'], color='steelblue')
        axes[0].set_yticks(range(len(top_groups)))
        axes[0].set_yticklabels(top_groups.index)
        axes[0].set_xlabel('Average Tags per Image', fontsize=12)
        axes[0].set_title('Average Tags per Image by Group', fontsize=14, fontweight='bold')
        axes[0].invert_yaxis()
        
        # Image count
        axes[1].barh(range(len(top_groups)), top_groups['image_count'], color='coral')
        axes[1].set_yticks(range(len(top_groups)))
        axes[1].set_yticklabels(top_groups.index)
        axes[1].set_xlabel('Number of Images', fontsize=12)
        axes[1].set_title('Number of Images by Group', fontsize=14, fontweight='bold')
        axes[1].invert_yaxis()
        
        # Configure for Persian text
        for ax in axes:
            self._configure_plot_for_persian(ax)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'tags_by_group.png', dpi=300, bbox_inches='tight')
            logger.info(f"Saved tags by group plot to {self.output_dir / 'tags_by_group.png'}")
        
        if SHOW_PLOTS:
            plt.show()
        plt.close()

