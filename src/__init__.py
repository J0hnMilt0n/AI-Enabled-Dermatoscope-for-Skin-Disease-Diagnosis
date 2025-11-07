"""
Initialize src package
"""

from pathlib import Path

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent

# Create necessary directories
DIRS = [
    PROJECT_ROOT / 'data' / 'raw',
    PROJECT_ROOT / 'data' / 'processed',
    PROJECT_ROOT / 'models' / 'checkpoints',
    PROJECT_ROOT / 'logs',
    PROJECT_ROOT / 'evaluation_results'
]

for dir_path in DIRS:
    dir_path.mkdir(parents=True, exist_ok=True)
