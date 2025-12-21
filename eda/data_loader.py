"""
Data Loader Module
Handles loading and parsing JSON files from the entities dataset.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Loads and normalizes JSON data from the entities dataset."""
    
    def __init__(self, data_dir: str):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to the directory containing JSON files
        """
        self.data_dir = Path(data_dir)
        self.raw_data: List[Dict[str, Any]] = []
        self.df: Optional[pd.DataFrame] = None
        self.failed_files: List[str] = []
        
    def load_all_json_files(self) -> List[Dict[str, Any]]:
        """
        Load all JSON files from the data directory.
        
        Returns:
            List of all parsed JSON objects
        """
        json_files = list(self.data_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} JSON files in {self.data_dir}")
        
        all_data = []
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # Handle both list and single dict formats
                if isinstance(data, list):
                    all_data.extend(data)
                elif isinstance(data, dict):
                    all_data.append(data)
                else:
                    logger.warning(f"Unexpected data type in {json_file.name}: {type(data)}")
                    
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON in {json_file.name}: {e}")
                self.failed_files.append(json_file.name)
            except Exception as e:
                logger.error(f"Error loading {json_file.name}: {e}")
                self.failed_files.append(json_file.name)
        
        self.raw_data = all_data
        logger.info(f"Successfully loaded {len(all_data)} records from {len(json_files) - len(self.failed_files)} files")
        
        if self.failed_files:
            logger.warning(f"Failed to load {len(self.failed_files)} files")
            
        return all_data
    
    def normalize_to_dataframe(self) -> pd.DataFrame:
        """
        Normalize the nested JSON structure into a flat pandas DataFrame.
        
        Returns:
            DataFrame with normalized data
        """
        if not self.raw_data:
            self.load_all_json_files()
        
        normalized_records = []
        
        for record in self.raw_data:
            # Extract top-level fields
            base_record = {
                'title': record.get('title'),
                'group': record.get('group'),
                'product': record.get('product'),
                'random_key': record.get('random_key'),
                'image_url': record.get('image_url'),
                'source_file': record.get('_source_file', None)  # Will be set if needed
            }
            
            # Handle entities - create separate rows for each entity-value pair
            entities = record.get('entities', [])
            
            if not entities:
                # If no entities, create a single record with empty entity info
                normalized_records.append({
                    **base_record,
                    'entity_name': None,
                    'entity_value': None,
                    'num_entities': 0
                })
            else:
                # Count total entities for this image
                num_entities = sum(len(entity.get('values', [])) for entity in entities)
                
                # Create a row for each entity-value combination
                for entity in entities:
                    entity_name = entity.get('name')
                    values = entity.get('values', [])
                    
                    if not values:
                        # Entity with no values
                        normalized_records.append({
                            **base_record,
                            'entity_name': entity_name,
                            'entity_value': None,
                            'num_entities': num_entities
                        })
                    else:
                        for value in values:
                            normalized_records.append({
                                **base_record,
                                'entity_name': entity_name,
                                'entity_value': value,
                                'num_entities': num_entities
                            })
        
        self.df = pd.DataFrame(normalized_records)
        logger.info(f"Created DataFrame with {len(self.df)} rows and {len(self.df.columns)} columns")
        
        return self.df
    
    def get_image_level_dataframe(self) -> pd.DataFrame:
        """
        Create a DataFrame with one row per image (aggregated).
        
        Returns:
            DataFrame with image-level information
        """
        if self.df is None:
            self.normalize_to_dataframe()
        
        # Group by image identifier (using random_key)
        # First, get basic image info
        image_df = self.df.groupby('random_key').agg({
            'image_url': 'first',
            'title': 'first',
            'group': 'first',
            'product': 'first',
            'num_entities': 'first'
        }).reset_index()
        
        # Collect all tags for each image
        image_tags = {}
        for _, row in self.df.iterrows():
            key = row['random_key']
            if key not in image_tags:
                image_tags[key] = {'tags': [], 'entity_names': []}
            
            if pd.notna(row['entity_name']) and pd.notna(row['entity_value']):
                tag = f"{row['entity_name']}:{row['entity_value']}"
                image_tags[key]['tags'].append(tag)
                image_tags[key]['entity_names'].append(row['entity_name'])
        
        # Create tag columns
        image_df['all_tags'] = image_df['random_key'].apply(
            lambda k: image_tags.get(k, {}).get('tags', [])
        )
        image_df['entity_name'] = image_df['random_key'].apply(
            lambda k: image_tags.get(k, {}).get('entity_names', [])
        )
        image_df['num_tags'] = image_df['all_tags'].apply(len)
        image_df['num_entity_types'] = image_df['entity_name'].apply(
            lambda names: len(set(names)) if names else 0
        )
        
        return image_df
    
    def get_raw_data(self) -> List[Dict[str, Any]]:
        """Get the raw loaded data."""
        return self.raw_data
    
    def get_dataframe(self) -> pd.DataFrame:
        """Get the normalized DataFrame."""
        if self.df is None:
            self.normalize_to_dataframe()
        return self.df

