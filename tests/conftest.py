import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep test data out of the real database.
os.environ["DATABASE_PATH"] = str(Path(tempfile.mkdtemp(prefix="intelliroute-test-")) / "test.db")
