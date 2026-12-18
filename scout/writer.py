import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from scout.analyzer import _format_resume_context
from scout.crew_llm import Usage, structured_call
from scout.crew_schemas import CompanyBrief, Revision
from scout.schemas import JobDescription, Resume

SKILL_DIR = Path(__file__).parent.parent / "claude-skills" / "cover-letter"


class CoverLetter(BaseModel):
    letter: str = Field(
        description="The complete cover letter as plain text: a greeting, 3 short paragraphs, and a closing "
                    "with the candidate's name. About 200 words (180 to 230). No headings, no bullet points, "
                    "no placeholders such as [Company]."
    )


def load_skill() -> str:
    """The Writer's instructions live in the Skill folder, not in this file."""
    skill_file = SKILL_DIR / "SKILL.md"
    if not skill_file.is_file():
        raise FileNotFoundError(f"Skill not found: {skill_file}")
    text = skill_file.read_text(encoding="utf-8")
    parts = text.split("---", 2)  # drop the frontmatter between the first two ---
    body = parts[2].strip() if len(parts) == 3 else text
    extras = []
    for name in ("tone.md", "examples.md"):
        f = SKILL_DIR / name
        if f.is_file():
            extras.append(f.read_text(encoding="utf-8").strip())
    return "\n\n".join([body] + extras)


WRITER_SYSTEM = load_skill()


def number_sentences(text):
    """Split a letter into sentences and number them, so the Editor can point at one."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return "\n".join(f"{i}. {s}" for i, s in enumerate(parts, 1))


def brief_text(brief: CompanyBrief):
    if not (brief.mission or brief.recent_news or brief.hiring_signals):
        return "(nothing was found about this company)"
    lines = []
    if brief.mission:
        lines.append(f"What it does: {brief.mission}")
    lines += [f"News: {n}" for n in brief.recent_news]
    lines += [f"Team and technology: {h}" for h in brief.hiring_signals]
    return "\n".join(lines)


def education_clause(resume: Resume):
    """Built in code, so the Writer cannot paste the raw resume line into a sentence."""
    if not resume.education:
        return "(no education listed: leave it out)"
    edu = resume.education[0]
    m = re.search(r"(20\d\d)", edu.year or "")
    if m and int(m.group(1)) > date.today().year:
        return f"I am studying for a {edu.degree} at {edu.institution}, expected to graduate in {edu.year}."
    if edu.year:
        return f"I hold a {edu.degree} from {edu.institution}, awarded in {edu.year}."
    return f"My degree is a {edu.degree} from {edu.institution}."


def build_prompt(resume: Resume, jd: JobDescription, brief: CompanyBrief, previous=None, revisions=None):
    years = f"{jd.min_years_experience:g}" if jd.min_years_experience else "not stated"
    parts = [
        f"TODAY'S DATE: {date.today():%B %d, %Y}",
        "RESUME:\n" + _format_resume_context(resume),
        "EDUCATION (use this sentence once, word for word, in paragraph 3):\n" + education_clause(resume),
        (
            f"JOB:\nTitle: {jd.title}\nCompany: {brief.name}\nSummary: {jd.summary}\n"
            f"Responsibilities: {'; '.join(jd.responsibilities) or '(not listed)'}\n"
            f"Required skills: {', '.join(jd.required_skills) or '(not listed)'}\n"
            f"Preferred skills: {', '.join(jd.preferred_skills) or '(not listed)'}\n"
            f"Minimum years of experience: {years}"
        ),
        "COMPANY BRIEF (the only company facts you may use):\n" + brief_text(brief),
    ]
    if previous and revisions:
        fixes = "\n".join(f"- sentence {r.line_number}: {r.issue} Fix: {r.suggestion}" for r in revisions)
        parts.append(
            "PREVIOUS DRAFT (numbered sentences):\n" + number_sentences(previous)
            + "\n\nAn editor asked for these fixes. Rewrite the whole letter and apply every one:\n" + fixes
        )
    return "\n\n".join(parts)


def write_letter(resume, jd, brief, usage: Usage = None, previous: str = None,
                 revisions: list[Revision] = None) -> CoverLetter:
    prompt = build_prompt(resume, jd, brief, previous, revisions)
    result = structured_call(prompt, WRITER_SYSTEM, CoverLetter, "write_letter", usage)
    result.letter = re.sub(r"Sincerely,[ \t]+", "Sincerely,\n", result.letter.strip())  # closing on its own line
    return result