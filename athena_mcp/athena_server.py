import os

# Work offline: the model is already cached, and a network check at start-up can hang
# inside Claude Desktop's subprocess. These must be set before the libraries are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import json
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

HERE = Path(__file__).parent
CORPUS_DIR = HERE.parent / "athena" / "corpus"
MAX_CHARS = 20000  # cap on what get_full_doc returns, so one call can't flood the chat
sys.path.insert(0, str(HERE.parent / "athena"))  # so we can reuse athena/retrieve.py

# A stdio server must never print to the screen (stdout is the protocol channel),
# so everything goes to a log file instead.
logging.basicConfig(
    filename=HERE / "athena-mcp.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

WEAK_DISTANCE = 0.5  # same cutoff Athena uses: above this, the notes don't really cover it
_ready = threading.Event()


def _warm_up():
    """Load the embedding model and notes database in the background at start-up,
    so the first real question doesn't have to wait for them."""
    try:
        started = time.time()
        from retrieve import get_collection, get_model

        get_model()
        get_collection()
        logging.info("warm-up done in %.1fs", time.time() - started)
    except Exception:
        logging.exception("warm-up failed")
    finally:
        _ready.set()


logging.info("server starting")
threading.Thread(target=_warm_up, daemon=True).start()

mcp = FastMCP("athena")


class ChunkResult(BaseModel):
    source: str
    page: int
    distance: float
    weak_match: bool
    text: str


@mcp.tool()
def athena_search_notes(query: str, k: int = 5) -> list[ChunkResult]:
    """Search the user's personal study notes (their Theory of Computation lecture slides) when they ask about something they have studied or written about before. Returns the closest note chunks with source file, page and a distance score (lower is closer). If weak_match is true, the notes probably don't cover the question."""
    logging.info("search_notes query=%r k=%s", query, k)
    try:
        if not _ready.wait(timeout=90):
            raise RuntimeError("The notes index is still loading. Try again in a minute.")
        from retrieve import retrieve

        k = max(1, min(int(k), 10))
        chunks = retrieve(query, k=k)
        results = [
            ChunkResult(
                source=c["source"],
                page=int(c["page"]),
                distance=round(float(c["distance"]), 4),
                weak_match=c["distance"] > WEAK_DISTANCE,
                text=c["text"],
            )
            for c in chunks
        ]
        logging.info("returned %d chunks", len(results))
        return results
    except Exception:
        logging.exception("search_notes failed")
        raise


@mcp.tool()
def athena_get_full_doc(source: str) -> str:
    """Get the full text of one of the user's lecture note PDFs, page by page, when they want to read a whole lecture or when search results are too short to answer. Use athena_search_notes first to find the right file. source must be a file name such as ToC_2025_Lec26.pdf (the corpus index resource lists them)."""
    logging.info("get_full_doc source=%r", source)
    try:
        name = Path(source).name  # drop any folders, so only files inside the corpus can be read
        path = CORPUS_DIR / name
        if path.suffix.lower() != ".pdf" or not path.is_file():
            available = ", ".join(sorted(p.name for p in CORPUS_DIR.glob("*.pdf")))
            raise ValueError(f"No note file named '{name}'. Available files: {available}")

        import pymupdf

        parts = []
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                text = page.get_text().strip()
                if text:
                    parts.append(f"--- page {number} ---\n{text}")
        full = "\n\n".join(parts)
        if len(full) > MAX_CHARS:
            full = full[:MAX_CHARS] + "\n\n[truncated]"
        logging.info("returned %d characters", len(full))
        return full
    except Exception:
        logging.exception("get_full_doc failed")
        raise


@mcp.resource("athena://corpus-index", mime_type="application/json")
def corpus_index() -> str:
    """Every note file in the corpus, with its size in bytes and last-modified time."""
    files = []
    for p in sorted(CORPUS_DIR.glob("*.pdf")):
        info = p.stat()
        files.append({
            "file": p.name,
            "bytes": info.st_size,
            "modified": datetime.fromtimestamp(info.st_mtime).isoformat(timespec="seconds"),
        })
    return json.dumps(files, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")