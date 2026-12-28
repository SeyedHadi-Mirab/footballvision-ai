import sys
from pathlib import Path

repository_root = str(Path(__file__).resolve().parents[2])
if repository_root not in sys.path:
    sys.path.insert(0, repository_root)
