"""
Schema Analyzer Module
Analyzes the structure and schema of the JSON data.
"""

import json
from typing import Dict, Set, List, Any
from collections import defaultdict, Counter
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class SchemaAnalyzer:
    """Analyzes schema variability and structure of the dataset."""
    
    def __init__(self, raw_data: List[Dict[str, Any]]):
        """
        Initialize the schema analyzer.
        
        Args:
            raw_data: List of raw JSON records
        """
        self.raw_data = raw_data
        self.field_stats: Dict[str, Any] = {}
        self.schema_variability: Dict[str, Set[str]] = defaultdict(set)
        
    def discover_fields(self) -> Dict[str, Any]:
        """
        Discover all fields/keys present in the JSON data.
        
        Returns:
            Dictionary with field statistics
        """
        all_fields = set()
        field_types = defaultdict(set)
        field_presence = Counter()
        nested_structures = defaultdict(int)
        
        for record in self.raw_data:
            record_fields = set(record.keys())
            all_fields.update(record_fields)
            
            for field in record_fields:
                field_presence[field] += 1
                value = record.get(field)
                
                # Determine type
                if value is None:
                    field_types[field].add('null')
                elif isinstance(value, list):
                    field_types[field].add('list')
                    nested_structures[field] += 1
                    # Analyze list contents
                    if value:
                        list_item_types = [type(item).__name__ for item in value]
                        field_types[field].update(list_item_types)
                elif isinstance(value, dict):
                    field_types[field].add('dict')
                    nested_structures[field] += 1
                else:
                    field_types[field].add(type(value).__name__)
        
        total_records = len(self.raw_data)
        
        self.field_stats = {
            'all_fields': sorted(all_fields),
            'field_types': {k: sorted(v) for k, v in field_types.items()},
            'field_presence': {k: {'count': v, 'percentage': (v / total_records) * 100} 
                             for k, v in field_presence.items()},
            'nested_structures': dict(nested_structures),
            'total_records': total_records
        }
        
        return self.field_stats
    
    def analyze_schema_variability(self) -> Dict[str, Any]:
        """
        Analyze schema differences between records.
        
        Returns:
            Dictionary with schema variability information
        """
        field_combinations = Counter()
        missing_fields_per_record = []
        
        all_fields = set()
        for record in self.raw_data:
            all_fields.update(record.keys())
        
        for record in self.raw_data:
            record_fields = frozenset(record.keys())
            field_combinations[record_fields] += 1
            
            missing = all_fields - record_fields
            missing_fields_per_record.append(len(missing))
        
        # Get most common schema as a list of field names
        most_common_schema_fields = []
        if field_combinations:
            most_common_schema = field_combinations.most_common(1)[0][0]
            most_common_schema_fields = sorted(list(most_common_schema))
        
        variability_stats = {
            'unique_schemas': len(field_combinations),
            'most_common_schema': most_common_schema_fields,
            'schema_frequency': {str(sorted(list(k))): v for k, v in field_combinations.most_common(10)},
            'avg_missing_fields': sum(missing_fields_per_record) / len(missing_fields_per_record) if missing_fields_per_record else 0,
            'max_missing_fields': max(missing_fields_per_record) if missing_fields_per_record else 0
        }
        
        self.schema_variability = variability_stats
        return variability_stats
    
    def analyze_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze missing, null, and empty values in the DataFrame.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with missing value statistics
        """
        missing_stats = {}
        
        for col in df.columns:
            null_count = df[col].isna().sum()
            null_percentage = (null_count / len(df)) * 100
            
            # Check for empty strings if column is string type
            empty_count = 0
            if df[col].dtype == 'object':
                empty_count = (df[col].astype(str).str.strip() == '').sum()
            
            missing_stats[col] = {
                'null_count': int(null_count),
                'null_percentage': round(null_percentage, 2),
                'empty_string_count': int(empty_count),
                'non_null_count': int(len(df) - null_count),
                'dtype': str(df[col].dtype)
            }
        
        return missing_stats
    
    def analyze_nested_structures(self) -> Dict[str, Any]:
        """
        Analyze nested structures (lists, dicts) in the data.
        
        Returns:
            Dictionary with nested structure statistics
        """
        nested_stats = defaultdict(lambda: {
            'count': 0,
            'empty_count': 0,
            'size_distribution': Counter(),
            'sample_items': []
        })
        
        for record in self.raw_data:
            for field, value in record.items():
                if isinstance(value, list):
                    nested_stats[field]['count'] += 1
                    size = len(value)
                    nested_stats[field]['size_distribution'][size] += 1
                    
                    if size == 0:
                        nested_stats[field]['empty_count'] += 1
                    elif len(nested_stats[field]['sample_items']) < 5:
                        # Store sample items
                        nested_stats[field]['sample_items'].append(value[:3])  # First 3 items
                        
                elif isinstance(value, dict):
                    nested_stats[field]['count'] += 1
                    size = len(value)
                    nested_stats[field]['size_distribution'][size] += 1
                    
                    if size == 0:
                        nested_stats[field]['empty_count'] += 1
                    elif len(nested_stats[field]['sample_items']) < 5:
                        nested_stats[field]['sample_items'].append(value)
        
        # Convert Counter to dict for JSON serialization
        for field in nested_stats:
            nested_stats[field]['size_distribution'] = dict(nested_stats[field]['size_distribution'])
        
        return dict(nested_stats)
    
    def generate_schema_report(self, df: pd.DataFrame) -> str:
        """
        Generate a human-readable schema report.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Formatted report string
        """
        if not self.field_stats:
            self.discover_fields()
        
        if not self.schema_variability:
            self.analyze_schema_variability()
        
        missing_analysis = self.analyze_missing_values(df)
        nested_analysis = self.analyze_nested_structures()
        
        report = []
        report.append("=" * 80)
        report.append("SCHEMA ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Field Discovery
        report.append("FIELD DISCOVERY")
        report.append("-" * 80)
        report.append(f"Total unique fields found: {len(self.field_stats['all_fields'])}")
        report.append(f"Fields: {', '.join(self.field_stats['all_fields'])}")
        report.append("")
        
        # Field Presence
        report.append("FIELD PRESENCE")
        report.append("-" * 80)
        for field, stats in sorted(self.field_stats['field_presence'].items()):
            report.append(f"  {field}:")
            report.append(f"    Present in: {stats['count']}/{self.field_stats['total_records']} records ({stats['percentage']:.2f}%)")
            report.append(f"    Types: {', '.join(self.field_stats['field_types'][field])}")
        report.append("")
        
        # Schema Variability
        report.append("SCHEMA VARIABILITY")
        report.append("-" * 80)
        report.append(f"Unique schema combinations: {self.schema_variability['unique_schemas']}")
        if self.schema_variability['most_common_schema']:
            report.append(f"Most common schema fields: {', '.join(self.schema_variability['most_common_schema'])}")
        report.append(f"Average missing fields per record: {self.schema_variability['avg_missing_fields']:.2f}")
        report.append(f"Maximum missing fields: {self.schema_variability['max_missing_fields']}")
        report.append("")
        
        # Missing Values
        report.append("MISSING VALUES ANALYSIS")
        report.append("-" * 80)
        for col, stats in sorted(missing_analysis.items()):
            if stats['null_count'] > 0 or stats['empty_string_count'] > 0:
                report.append(f"  {col}:")
                report.append(f"    Null values: {stats['null_count']} ({stats['null_percentage']:.2f}%)")
                report.append(f"    Empty strings: {stats['empty_string_count']}")
                report.append(f"    Data type: {stats['dtype']}")
        report.append("")
        
        # Nested Structures
        report.append("NESTED STRUCTURES ANALYSIS")
        report.append("-" * 80)
        for field, stats in nested_analysis.items():
            report.append(f"  {field}:")
            report.append(f"    Occurrences: {stats['count']}")
            report.append(f"    Empty occurrences: {stats['empty_count']}")
            if stats['size_distribution']:
                avg_size = sum(size * count for size, count in stats['size_distribution'].items()) / sum(stats['size_distribution'].values())
                report.append(f"    Average size: {avg_size:.2f}")
                report.append(f"    Size distribution: {dict(list(stats['size_distribution'].items())[:5])}")
        report.append("")
        
        return "\n".join(report)

