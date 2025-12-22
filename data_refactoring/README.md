# Data Refactoring Module

This module implements the data refactoring and tag system design phase, transforming raw datasets into clean, normalized, production-ready tagging datasets.

## Overview

The data refactoring pipeline performs:
1. **Entity Name Normalization** - Normalizes entity names (Persian/Arabic character variations, duplicates)
2. **Entity Value Cleaning** - Cleans entity values (removes noise, normalizes text)
3. **Controlled Tag Vocabulary Construction** - Builds controlled tag set with frequency threshold
4. **Dataset Refactoring** - Creates cleaned dataset version (v3)
5. **Validation** - Performs sanity checks and generates validation reports

## Quick Start

### Run the Complete Pipeline

```bash
python data_refactoring/run_refactoring_pipeline.py
```

This will:
- Load data from `entities_dataset_v2/`
- Apply normalization and cleaning
- Build controlled tag vocabulary (threshold: ≥20)
- Create cleaned dataset
- Generate validation reports
- Save all outputs to `data_refactoring_output/`

### Run Individual Components

#### 1. Entity Name Normalization
```bash
python data_refactoring/entity_name_normalizer.py
```

#### 2. Entity Value Cleaning
```bash
python data_refactoring/entity_value_cleaner.py
```

#### 3. Controlled Tag Vocabulary
```bash
python data_refactoring/controlled_tag_builder.py
```

#### 4. Build Cleaned Dataset
```bash
python data_refactoring/build_clean_dataset.py
```

#### 5. Validation
```bash
python data_refactoring/data_validation.py
```

## Configuration

### Frequency Threshold

The default frequency threshold for controlled tags is **20**. To change it, modify `run_refactoring_pipeline.py`:

```python
frequency_threshold = 20  # Change this value
```

**Recommendations**:
- **≥20**: Balanced (4,620 tags, 74.8% coverage) - **Recommended**
- **≥10**: More tags (8,000-9,000 tags, ~80% coverage)
- **≥50**: Fewer tags (2,000-3,000 tags, ~65% coverage)

## Output Files

### Core Outputs

1. **`entity_name_mapping.json`**
   - Maps original entity names to normalized forms
   - Includes statistics and duplicate groups

2. **`controlled_tags.json`**
   - 4,620 controlled tags (frequency ≥ 20)
   - Includes tag frequencies
   - Suitable for multi-label classification

3. **`long_tail_tags.json`**
   - 139,226 long-tail tags (frequency < 20)
   - For retrieval systems
   - Includes tag frequencies

4. **`dataset_v3_cleaned.csv`** / **`dataset_v3_cleaned.parquet`**
   - Cleaned dataset with 341,578 images
   - Columns:
     - `image_id`: Unique identifier
     - `image_url`: Image URL
     - `title`, `group`, `product`: Metadata
     - `controlled_tags`: List of controlled tags (JSON string)
     - `long_tail_tags`: List of long-tail tags (JSON string)
     - `num_controlled_tags`, `num_long_tail_tags`, `num_total_tags`: Counts

### Validation Outputs

1. **`data_validation_report.md`**
   - Comprehensive validation report
   - Statistics, distributions, quality checks

2. **`data_validation_results.json`**
   - Validation results in JSON format
   - For programmatic access

3. **`data_validation_plots.png`**
   - Distribution plots
   - Top tags visualization

## Module Structure

```
data_refactoring/
├── __init__.py                      # Package initialization
├── entity_name_normalizer.py       # Entity name normalization
├── entity_value_cleaner.py         # Entity value cleaning
├── controlled_tag_builder.py       # Controlled tag vocabulary builder
├── build_clean_dataset.py          # Dataset refactoring
├── data_validation.py               # Validation checks
├── run_refactoring_pipeline.py     # Main orchestration script
└── README.md                        # This file
```

## Usage Examples

### Load Cleaned Dataset

```python
import pandas as pd
import json

# Load cleaned dataset
df = pd.read_csv('data_refactoring_output/dataset_v3_cleaned.csv')

# Parse JSON strings back to lists
df['controlled_tags'] = df['controlled_tags'].apply(json.loads)
df['long_tail_tags'] = df['long_tail_tags'].apply(json.loads)

# Example: Get images with specific tag
tag = 'رنگ:مشکی'
images_with_tag = df[df['controlled_tags'].apply(lambda tags: tag in tags)]
```

### Load Controlled Tags

```python
import json

# Load controlled tags
with open('data_refactoring_output/controlled_tags.json', 'r', encoding='utf-8') as f:
    controlled_data = json.load(f)

controlled_tags = set(controlled_data['tags'])
tag_frequencies = controlled_data['tag_frequencies']

# Get top 10 tags
top_tags = sorted(tag_frequencies.items(), key=lambda x: x[1], reverse=True)[:10]
```

### Apply Normalization to New Data

```python
from data_refactoring.entity_name_normalizer import EntityNameNormalizer

# Load existing mapping
normalizer = EntityNameNormalizer()
normalizer.load_mapping('data_refactoring_output/entity_name_mapping.json')

# Apply to new data
df['entity_name_normalized'] = df['entity_name'].map(normalizer.mapping)
```

## Key Statistics

### After Refactoring

- **Total Images**: 341,578 (92.8% retention)
- **Controlled Tags**: 4,620 (3.2% of original tags)
- **Controlled Tag Coverage**: 74.8% of tag occurrences
- **Average Controlled Tags per Image**: 2.28
- **Entity Names**: 1,110 (normalized from 1,150)
- **Entity Values**: 115,834 (cleaned from 116,857)

### Quality Metrics

- ✅ **No missing image URLs**: 0 (100% complete)
- ✅ **No zero controlled tags**: All images have ≥1 controlled tag
- ✅ **No duplicate image IDs**: All unique
- ✅ **100% controlled tag coverage**: All 4,620 tags are used

## Dependencies

Required packages (see `requirements.txt`):
- `pandas>=1.5.0`
- `numpy>=1.21.0`
- `matplotlib>=3.5.0`
- `seaborn>=0.12.0`
- `pyarrow>=10.0.0` (optional, for parquet support)

## Notes

- The pipeline processes **all** JSON files in `entities_dataset_v2/`
- Processing time: ~5-10 minutes for 368K images
- Output files are saved to `data_refactoring_output/`
- The cleaned dataset is ready for train/val/test splits and modeling

## Next Steps

After data refactoring:
1. **Train/Validation/Test Split**: Create stratified splits
2. **Model Training**: Train multi-label classification on controlled tags
3. **Retrieval System**: Build retrieval system for long-tail tags
4. **Hybrid Approach**: Combine classification + retrieval

See `DATA_REFACTORING_SUMMARY.md` for detailed information about the refactoring process.
