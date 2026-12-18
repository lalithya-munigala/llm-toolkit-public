import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "athena" / "chroma_db"


def ensure_database():
    """On a fresh server the notes database does not exist yet: build it from the PDFs."""
    if DB_DIR.exists() and any(DB_DIR.iterdir()):
        return
    print("Building the notes database from athena/corpus ...")
    subprocess.run([sys.executable, str(ROOT / "athena" / "ingest.py")], cwd=ROOT, check=True)
    print("Notes database ready.")