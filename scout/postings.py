import re

from pydantic import BaseModel

# titles for students and new graduates; "intern" must not match "internal" or "international"
EARLY = re.compile(
    r"\b(interns?|internships?|new[\s-]?grad(uate)?s?|graduate|university|campus|"
    r"entry[\s-]level|early[\s-]career|apprentice(ship)?|co-?op|fellow(s|ship)?|"
    r"(research|ai|ml|software|engineering)\s+resident|residency)\b", re.IGNORECASE)
NOT_A_STUDENT_ROLE = re.compile(r"\b(recruit\w*|sourcer|high[\s-]school)\b", re.IGNORECASE)


class JobPosting(BaseModel):
    company: str
    title: str
    url: str
    location: str = ""
    posted_at: str | None = None   # Greenhouse gives updated_at, Lever createdAt, Ashby publishedAt
    source: str                    # "greenhouse" | "lever" | "ashby" | "browser"
    job_id: str = ""               # needed later to fetch a Greenhouse job's description
    description: str = ""          # plain text, filled in only when needed
    raw_html_path: str | None = None  # where the saved page lives (browser path)


def is_early_career(title: str) -> bool:
    return bool(EARLY.search(title)) and not NOT_A_STUDENT_ROLE.search(title)


def dedupe(postings: list[JobPosting]) -> list[JobPosting]:
    """Keep one posting per (company, title, url)."""
    seen, out = set(), []
    for p in postings:
        key = (p.company.lower(), p.title.lower().strip(), p.url)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out