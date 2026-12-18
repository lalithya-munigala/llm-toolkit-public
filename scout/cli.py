import argparse
import json

from scout import extract_resume, extract_jd, gap_analysis


def main():
    parser = argparse.ArgumentParser(
        description="Scout - Resume and Job Description Analyzer"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract",
        help="Analyze a resume against a job description"
    )

    extract_parser.add_argument(
        "--resume",
        required=True,
        help="Path to resume PDF"
    )

    extract_parser.add_argument(
        "--jd",
        required=True,
        help="Path to job description text file"
    )

    args = parser.parse_args()

    if args.command == "extract":
        print("\n Extracting resume...")
        resume = extract_resume(args.resume)

        print("✓ Resume extracted")

        print("\n Extracting job description...")
        with open(args.jd, "r", encoding="utf-8") as f:
            jd_text = f.read()

        jd = extract_jd(jd_text)

        print("✓ Job description extracted")

        print("\n Running gap analysis...")
        gaps = gap_analysis(resume, jd)

        print("✓ Gap analysis completed")

        print("\n" + "=" * 60)
        print("RESUME")
        print("=" * 60)
        print(json.dumps(resume.model_dump(), indent=2))

        print("\n" + "=" * 60)
        print("JOB DESCRIPTION")
        print("=" * 60)
        print(json.dumps(jd.model_dump(), indent=2))

        print("\n" + "=" * 60)
        print("SKILL GAP ANALYSIS")
        print("=" * 60)

        for gap in gaps:
            status = "✓ FOUND" if gap.evidence_in_resume else "✗ MISSING"

            print(f"\n{status}: {gap.skill}")
            print(f"Notes: {gap.notes}")


if __name__ == "__main__":
    main()