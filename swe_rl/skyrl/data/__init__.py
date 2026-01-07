"""
Data utilities for SkyRL integration.

Provides Parquet conversion for SWE-bench tasks and schema definitions
compatible with SkyRL's data loading.
"""

from swe_rl.skyrl.data.parquet_converter import convert_swebench_to_parquet
from swe_rl.skyrl.data.schema import SWEBENCH_PARQUET_SCHEMA

__all__ = ["convert_swebench_to_parquet", "SWEBENCH_PARQUET_SCHEMA"]
