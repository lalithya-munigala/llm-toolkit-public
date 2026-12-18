from pathlib import Path
import pymupdf
from llm_toolkit import ask
from scout.schemas import JobDescription, Resume


def _load_resume_text(path: str | Path) -> str:
    """Read text from a PDF or text file using PyMuPDF for PDFs."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    if file_path.suffix.lower() == ".pdf":
        doc = pymupdf.open(file_path)
        pages_text = [page.get_text() for page in doc]
        text = "\n".join(pages_text).strip()
        if not text:
            raise ValueError(f"No extractable text found in PDF: {file_path}")
        return text
    else:
        return file_path.read_text(encoding="utf-8").strip()


def extract_resume(
    path: str | Path,
    provider: str = "gemini",
    model: str | None = None,
) -> Resume:
    """Extract structured Resume data from a resume file (PDF or text)."""
    text = _load_resume_text(path)
    system = (
        "You are an expert resume parser. Extract structured information from "
        "the provided resume text accurately and completely according to the schema."
    )
    prompt = f"Extract the candidate's resume information from the following text:\n\n{text}"
    response = ask(
        prompt=prompt,
        system=system,
        provider=provider,
        model=model or "gemini-3.5-flash-lite",
        response_model=Resume,
        operation="extract_resume",
    )
    return response.data


def extract_jd(
    text: str,
    provider: str = "gemini",
    model: str | None = None,
) -> JobDescription:
    """Extract structured JobDescription data from raw job posting text."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Job description text cannot be empty.")

    # If an existing file path was passed, read it
    file_path = Path(clean_text)
    if file_path.is_file() and file_path.exists():
        if file_path.suffix.lower() == ".pdf":
            doc = pymupdf.open(file_path)
            clean_text = "\n".join(page.get_text() for page in doc).strip()
        else:
            clean_text = file_path.read_text(encoding="utf-8").strip()

    system = (
        "You are an expert technical recruiter and job analyst. Extract structured "
        "job requirements and details from the provided job description accurately according to the schema."
    )
    prompt = f"Extract structured job requirements from the following job description:\n\n{clean_text}"
    response = ask(
        prompt=prompt,
        system=system,
        provider=provider,
        model=model or "gemini-3.5-flash-lite",
        response_model=JobDescription,
        operation="extract_jd",
    )
    return response.data
