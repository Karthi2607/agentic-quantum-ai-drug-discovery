"""
pytest configuration — adds backend to sys.path so all tests
can import modules without installing the package first.
"""
import sys
from pathlib import Path

# Make backend/ importable as the root package
sys.path.insert(0, str(Path(__file__).parent))
