from pydantic import BaseModel, Field, model_validator


class CompanyBrief(BaseModel):
    """What the Researcher learned about a company. Every fact must come from a search result."""

    name: str = Field(description="The company's name")
    mission: str = Field(
        description="One or two sentences on what the company does or stands for, using only "
                    "what the search results say. An empty string if nothing was found."
    )
    recent_news: list[str] = Field(
        default_factory=list,
        description="Up to 3 recent, specific facts (a launch, a project, a funding round), each one a short "
                    "sentence taken from the search results. An empty list if none were found.",
    )
    hiring_signals: list[str] = Field(
        default_factory=list,
        description="Up to 3 facts a cover letter could mention, such as technologies the team uses or "
                    "what the team builds. An empty list if none were found.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Full URLs of the search results used above. Never invent a URL.",
    )


class Revision(BaseModel):
    """One fix the Editor asks the Writer to make."""

    line_number: int = Field(
        description="1-based number of the sentence in the draft that needs fixing, "
                    "or 0 if the issue is about the whole letter."
    )
    issue: str = Field(
        description="What is wrong, in one sentence. For example: claims experience that is not in the "
                    "resume; a generic sentence with no company detail; too long."
    )
    suggestion: str = Field(description="How to fix it, in one sentence.")


class EditorVerdict(BaseModel):
    """The Editor's decision on one draft."""

    approved: bool = Field(description="True only if no revisions are needed.")
    revisions: list[Revision] = Field(
        default_factory=list,
        description="Empty when approved. Otherwise at most 5 fixes, most important first.",
    )

    @model_validator(mode="after")
    def check_consistent(self):
        if self.approved and self.revisions:
            raise ValueError("approved is True but revisions are listed")
        if not self.approved and not self.revisions:
            raise ValueError("approved is False but no revisions are given")
        return self


if __name__ == "__main__":
    print(CompanyBrief(name="Test Co", mission="Builds things."))
    try:
        EditorVerdict(approved=False)
    except Exception as e:
        print("validator works:", type(e).__name__)