from llm_toolkit import ask
from scout.schemas import Gap, GapAnalysis, JobDescription, Resume

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def _format_resume_context(resume: Resume) -> str:
    """Format resume data into a readable text summary for evaluation."""
    lines = [f"Candidate Name: {resume.name}"]
    if resume.summary:
        lines.append(f"Summary: {resume.summary}")
    if resume.skills:
        lines.append(f"Skills: {', '.join(resume.skills)}")
    if resume.experience:
        lines.append("Work Experience:")
        for exp in resume.experience:
            lines.append(f"  - {exp.role} at {exp.company} ({exp.duration})")
            for desc in exp.description:
                lines.append(f"    * {desc}")
    if resume.education:
        lines.append("Education:")
        for edu in resume.education:
            year_str = f", {edu.year}" if edu.year else ""
            lines.append(f"  - {edu.degree} from {edu.institution}{year_str}")
    return "\n".join(lines)


def gap_analysis(
    resume: Resume,
    jd: JobDescription,
    provider: str = "gemini",
    model: str | None = None,
) -> list[Gap]:
    """Perform skill gap analysis between a candidate's Resume and JobDescription in ONE call."""
    if not jd.required_skills:
        return []

    resume_context = _format_resume_context(resume)
    skills_list = "\n".join(f"- {s}" for s in jd.required_skills)

    system = (
        "You are an objective technical recruiter evaluating candidate qualifications. "
        "For EVERY skill listed, determine whether the candidate's resume contains "
        "verifiable evidence for it, according to the GapAnalysis schema."
    )
    prompt = (
        f"Role: {jd.title} at {jd.company}\n\n"
        f"Required Skills to Evaluate:\n{skills_list}\n\n"
        f"Candidate Resume Details:\n{resume_context}\n\n"
        f"Instructions:\n"
        f"- Return exactly one Gap entry per required skill listed above, in the same order.\n"
        f"- evidence_in_resume: True only if the resume explicitly mentions or demonstrates that skill.\n"
        f"- notes: concise factual explanation citing resume evidence, or stating none was found."
    )

    response = ask(
        prompt=prompt,
        system=system,
        provider=provider,
        model=model or DEFAULT_MODEL,
        response_model=GapAnalysis,
        operation="gap_analysis_batch",
    )
    return response.data.gaps