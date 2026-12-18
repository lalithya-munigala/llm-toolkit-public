import importlib.util
import sys
from pathlib import Path

# scout/__init__.py imports llm_toolkit (which needs API libraries), so load postings.py by its path
_path = Path(__file__).resolve().parent.parent / "scout" / "postings.py"
_spec = importlib.util.spec_from_file_location("scout_postings", _path)
postings = importlib.util.module_from_spec(_spec)
sys.modules["scout_postings"] = postings
_spec.loader.exec_module(postings)

JobPosting = postings.JobPosting
dedupe = postings.dedupe
is_early_career = postings.is_early_career


def test_student_titles_match():
    titles = [
        "Software Engineer Intern",
        "Machine Learning Internship - Summer 2027",
        "New Grad Software Engineer",
        "University Graduate Engineer",
        "Software Engineer, Co-op",
        "Entry Level Data Analyst",
        "Early Career Program",
        "Anthropic Fellows Program, AI Safety & Security",
        "Anthropic Research Resident",
        "SOFTWARE ENGINEER INTERN",
    ]
    for title in titles:
        assert is_early_career(title), title


def test_other_titles_do_not_match():
    titles = [
        "Internal Tools Engineer",
        "International Payments Lead",
        "Staff Software Engineer",
        "University Recruiter",
        "Campus Recruiter",
    ]
    for title in titles:
        assert not is_early_career(title), title


def _posting(title, url, company="Acme"):
    return JobPosting(company=company, title=title, url=url, source="greenhouse")


def test_dedupe_removes_repeats_but_keeps_different_urls():
    postings_list = [
        _posting("Software Intern", "https://x.com/1"),
        _posting("  software intern ", "https://x.com/1", company="ACME"),
        _posting("Software Intern", "https://x.com/2"),
    ]
    result = dedupe(postings_list)
    assert len(result) == 2
    assert [p.url for p in result] == ["https://x.com/1", "https://x.com/2"]