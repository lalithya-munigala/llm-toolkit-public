import argparse
import re
from datetime import date
from pathlib import Path

from llm_toolkit.tool_loop import fetch_url
from scout.analyzer import _format_resume_context
from scout.crew_llm import Usage, structured_call, with_retry
from scout.crew_schemas import CompanyBrief, EditorVerdict, Revision
from scout.extractor import extract_jd, extract_resume
from scout.schemas import JobDescription, Resume
from scout.writer import brief_text, education_clause, number_sentences

SENT_SPLIT = r"(?<=[.!?])\s+"  # same split as number_sentences, so line numbers match
BANNED = ["inspired", "excited", "passionate", "dynamic", "furthermore", "i am writing to express"]
DONE_WORDS = ("completed", "graduated", "earned", "received", "finished", "obtained")
MEETS_CLAIM = re.compile(r"\b(align\w*|meet\w*|satisf\w+|fulfil\w*)\b[^.]{0,60}\brequirements?\b", re.IGNORECASE)
MONTH_NAMES = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
               r"|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)")
# matches "Aug. 2024", "May 2027" and "June 29, 2026"
MONTH_YEAR = re.compile(rf"\b({MONTH_NAMES})\.?\s+(?:\d{{1,2}},?\s+)?(20\d\d)\b", re.IGNORECASE)


def split_sentences(text):
    return [s.strip() for s in re.split(SENT_SPLIT, text.strip()) if s.strip()]


def code_checks(letter: str) -> list[Revision]:
    """Rules checked in code, so they do not depend on the model behaving."""
    found = []
    this_year = date.today().year
    for i, s in enumerate(split_sentences(letter), 1):
        low = s.lower()
        for word in BANNED:
            if word in low:
                found.append(Revision(
                    line_number=i, issue=f"uses '{word}', which states a feeling or is filler.",
                    suggestion="Remove it and state the plain fact instead."))
                break
        if re.search(r"\brecent(ly)?\b", low):
            found.append(Revision(
                line_number=i, issue="says 'recent' or 'recently', but the company facts can be months old.",
                suggestion="Give the month and year from the brief, or remove the time word."))
        years = [int(y) for y in re.findall(r"\b(20\d\d)\b", s)]
        if any(y > this_year for y in years) and any(w in low for w in DONE_WORDS):
            found.append(Revision(
                line_number=i, issue="describes a date in the future as already done.",
                suggestion="Write it as expected, for example 'expected to graduate in May 2027'."))
        if re.search(r"\b\d+\.0\s+years?\b", s):
            found.append(Revision(
                line_number=i, issue="writes the years as a decimal such as '3.0 years'.",
                suggestion="Write the number without '.0', or leave the number out."))
        if "[" in s and "]" in s:
            found.append(Revision(
                line_number=i, issue="contains a placeholder in square brackets.",
                suggestion="Replace it with the real text."))
        if MEETS_CLAIM.search(s):
            found.append(Revision(
                line_number=i,
                issue="says the candidate's background meets or aligns with the job's requirements, "
                      "which the resume does not show.",
                suggestion="Remove the claim. Describe the matching work instead, and state the expected "
                           "graduation date once."))
    words = len(letter.split())
    if words < 130 or words > 260:
        found.append(Revision(
            line_number=0, issue=f"is {words} words; the target is 180 to 230.",
            suggestion="Adjust the length while keeping every fact accurate."))
    return found


def month_years(text):
    """All (month, year) pairs in a text, month cut to 3 letters: Aug. 2024 -> ('aug', '2024')."""
    return {(m.lower()[:3], y) for m, y in MONTH_YEAR.findall(text)}


def date_checks(letter: str, resume_text: str, brief_str: str, company: str) -> list[Revision]:
    """A date in a sentence that names the company must come from the company brief.
    Any other date must come from the resume or the brief."""
    resume_dates = month_years(resume_text)
    brief_dates = month_years(brief_str)
    company_low = company.lower().strip()
    found = []
    for i, s in enumerate(split_sentences(letter), 1):
        if "expected to graduate" in s.lower():
            continue  # the education sentence is built from the resume on purpose
        about_company = company_low not in ("", "the company") and company_low in s.lower()
        allowed = brief_dates if about_company else (brief_dates | resume_dates)
        for m, y in MONTH_YEAR.findall(s):
            if (m.lower()[:3], y) not in allowed:
                where = "company brief" if about_company else "resume or the company brief"
                found.append(Revision(
                    line_number=i,
                    issue=f"mentions {m.capitalize()} {y}, a month and year that is not in the {where}.",
                    suggestion="Remove the date, or use a month and year that appears in the company brief."))
                break
    return found


def words_of(text):
    return re.findall(r"[a-z0-9][a-z0-9'\-]*", text.lower())


def copy_checks(letter: str, source_text: str, source_name: str = "resume", run: int = 10) -> list[Revision]:
    """Flag sentences that repeat a run of `run` or more words from a source text."""
    src = words_of(source_text)
    grams = {tuple(src[i:i + run]) for i in range(len(src) - run + 1)}
    found = []
    for i, s in enumerate(split_sentences(letter), 1):
        if "expected to graduate" in s.lower():
            continue  # the education sentence is built from the resume on purpose
        w = words_of(s)
        if any(tuple(w[j:j + run]) in grams for j in range(len(w) - run + 1)):
            found.append(Revision(
                line_number=i, issue=f"repeats a long run of words straight from the {source_name}.",
                suggestion="Say the same thing in your own words, shorter and more specific."))
    return found


EDITOR_SYSTEM = (
    "You are the editor of a cover letter. You are given the candidate's RESUME, the JOB, the COMPANY BRIEF "
    "(the only company facts the letter may use), TODAY'S DATE, and the LETTER with numbered sentences. "
    "Check every numbered sentence and report ONLY these problems, each with its sentence number: "
    "1) A claim about the candidate that is not written in the resume: an employer, project, skill, tool, "
    "outcome, number, or number of years. "
    "2) A date problem: a date that is not in the resume, or a date after today's date described as already done. "
    "3) A company fact that is not in the company brief. "
    "4) A statement that the candidate meets, satisfies or aligns with a job requirement that the resume does "
    "not show, for example the minimum years of experience. A sentence that only says the job asks for "
    "something, or says the candidate is a student, is NOT a claim of meeting it; but a sentence such as "
    "'my background aligns with the requirements' IS a claim. "
    "5) A company fact that has no clear link to the job's required skills or to the candidate's resume work, "
    "for example earnings, finances, an unrelated business unit, or a different country than the job, or that "
    "is mentioned without saying why it matters. Fix: remove it, or tie it to one specific resume item. "
    "6) A sentence that says the candidate's work 'demonstrates', 'shows' or 'includes' a list of skills, where "
    "any listed skill is not written in the resume entry for that work, for example skills copied from the "
    "job description. Fix: keep only the skills that resume entry names. "
    "Do not report style, grammar or wording preferences. Do not report a problem you cannot point to in a "
    "specific sentence. If a sentence is fine, say nothing about it. Approve (approved=true, no revisions) when "
    "none of problems 1 to 6 exist. Give at most 5 revisions, most important first, each with a concrete fix."
)


def years_text(jd: JobDescription):
    return f"{jd.min_years_experience:g}" if jd.min_years_experience else "not stated"


def edit_letter(letter, resume: Resume, jd: JobDescription, brief: CompanyBrief, usage=None) -> EditorVerdict:
    resume_text = _format_resume_context(resume)
    brief_str = brief_text(brief)
    prompt = (
        f"TODAY'S DATE: {date.today():%B %d, %Y}\n\n"
        "RESUME:\n" + resume_text + "\n\n"
        f"JOB:\nTitle: {jd.title}\nCompany: {brief.name}\n"
        f"Required skills: {', '.join(jd.required_skills) or '(not listed)'}\n"
        f"Minimum years of experience: {years_text(jd)}\n\n"
        "COMPANY BRIEF:\n" + brief_str + "\n\n"
        "LETTER (numbered sentences):\n" + number_sentences(letter)
    )
    model_verdict = structured_call(prompt, EDITOR_SYSTEM, EditorVerdict, "edit_letter", usage)

    extra = []
    edu = education_clause(resume)
    if "expected to graduate" in edu and "expected to graduate" not in letter.lower():
        extra.append(Revision(
            line_number=0,
            issue="does not say the degree is expected, so the graduation year is unclear.",
            suggestion=f"Use this sentence word for word in paragraph 3: {edu}"))

    # code rules come first, the model's findings last
    revisions = (
        code_checks(letter)
        + date_checks(letter, resume_text, brief_str, brief.name)
        + copy_checks(letter, resume_text, "resume", 12)
        + copy_checks(letter, brief_str, "company brief", 10)
        + extra
        + list(model_verdict.revisions)
    )[:8]
    return EditorVerdict(approved=not revisions, revisions=revisions)


def main():
    ap = argparse.ArgumentParser(description="Run the Editor on a saved letter")
    ap.add_argument("--resume", required=True, help="resume PDF")
    ap.add_argument("--jd", required=True, help="job description text file, or a URL")
    ap.add_argument("--letter", required=True, help="text file holding the cover letter")
    ap.add_argument("--company", default="the company")
    ap.add_argument("--facts", help="text file: the company facts the letter may use, one per line")
    args = ap.parse_args()

    resume = with_retry(lambda: extract_resume(args.resume))
    jd_text = fetch_url(args.jd) if args.jd.startswith("http") else Path(args.jd).read_text(encoding="utf-8")
    jd = with_retry(lambda: extract_jd(jd_text))
    letter = Path(args.letter).read_text(encoding="utf-8")
    facts = []
    if args.facts:
        facts = [x.strip() for x in Path(args.facts).read_text(encoding="utf-8").splitlines() if x.strip()]
    brief = CompanyBrief(name=args.company, mission="", recent_news=facts)

    usage = Usage()
    verdict = edit_letter(letter, resume, jd, brief, usage)

    print(f"\napproved: {verdict.approved}")
    sentences = split_sentences(letter)
    for r in verdict.revisions:
        where = f"sentence {r.line_number}" if r.line_number else "whole letter"
        quote = f' "{sentences[r.line_number - 1][:70]}..."' if 0 < r.line_number <= len(sentences) else ""
        print(f"- {where}{quote}\n    issue: {r.issue}\n    fix: {r.suggestion}")
    print(f"\neditor model calls: {usage.calls} | tokens: {usage.total_tokens}")


if __name__ == "__main__":
    main()