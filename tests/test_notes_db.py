import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "athena" / "chroma_db" / "chroma.sqlite3"
import pytest

pytestmark = pytest.mark.skipif(
    not DB.exists(),
    reason="Notes database is not in the public repo (lecture slides are not shared).",
)

def _rows(sql):
    con = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_database_file_is_in_the_repo():
    assert DB.exists()


def test_collection_is_study_notes():
    assert [r[0] for r in _rows("select name from collections")] == ["study_notes"]


def test_database_has_28_chunks():
    assert _rows("select count(*) from embeddings")[0][0] == 28


def test_every_chunk_has_a_source_and_a_page():
    sources = _rows("select count(*) from embedding_metadata where key = 'source'")[0][0]
    pages = _rows("select count(*) from embedding_metadata where key = 'page'")[0][0]
    assert sources == 28
    assert pages == 28