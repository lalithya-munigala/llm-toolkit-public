from pydantic import BaseModel, Field

# Resume Schemas

class WorkExperience(BaseModel):
    """A single work experience entry."""

    company: str = Field(description="Name of the company or employer")
    role: str = Field(description="Job title or role held")
    duration: str = Field(
        description="Dates or duration of employment (e.g., '2021 - 2023')"
    )
    description: list[str] = Field(
        default_factory=list,
        description="Key responsibilities and accomplishments",
    )


class Education(BaseModel):
    """An educational qualification entry."""

    institution: str = Field(description="Name of the university, college, or school")
    degree: str = Field(description="Degree or qualification earned")
    year: str | None = Field(
        default=None, description="Graduation year if provided"
    )


class Resume(BaseModel):
    """Extracted candidate resume information."""

    name: str = Field(description="Candidate's full name")
    email: str | None = Field(
        default=None, description="Candidate's email address if present"
    )
    summary: str | None = Field(
        default=None, description="Professional summary or headline"
    )
    skills: list[str] = Field(
        default_factory=list,
        description="List of technical and professional skills",
    )
    experience: list[WorkExperience] = Field(
        default_factory=list,
        description="List of work experience entries",
    )
    education: list[Education] = Field(
        default_factory=list,
        description="List of educational qualifications",
    )

# Job Description Schema

class JobDescription(BaseModel):
    """Extracted job description requirements."""

    title: str = Field(description="Job title")
    company: str = Field(description="Company hiring for the position")
    summary: str = Field(description="Brief overview of the role")
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Key responsibilities and duties",
    )
    required_skills: list[str] = Field(
        default_factory=list,
        description="Must-have skills and qualifications",
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Nice-to-have or preferred skills",
    )
    min_years_experience: float | None = Field(
        default=None,
        description="Minimum years of experience required, if specified",
    )
    education: str | None = Field(
        default=None,
        description="Required or preferred educational qualification, if specified",
    )

# Gap Schema

class Gap(BaseModel):
    """An individual skill gap evaluation against the candidate's resume."""

    skill: str = Field(
        description="The skill or requirement from the job description being evaluated"
    )
    evidence_in_resume: bool = Field(
        description="Whether evidence of this skill is found in the candidate's resume"
    )
    notes: str = Field(
        description="Contextual notes or explanation regarding the evidence (or lack thereof) found in the resume"
    )

    
class GapAnalysis(BaseModel):
    """Wrapper holding the full list of skill gap evaluations for one resume/JD pair."""

    gaps: list[Gap] = Field(
        description="One Gap entry for every required skill listed, in the same order"
    )
