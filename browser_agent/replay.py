import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telegram_ping import notify_new_listings  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"


def newest_trusted() -> Path | None:
    found = []
    for f in RUNS.glob("*/result.json"):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("trustworthy"):
                found.append(f)
        except (OSError, ValueError):
            pass
    return max(found, key=lambda f: f.stat().st_mtime) if found else None


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_trusted()
    if path is None:
        print("No trusted saved run found in runs/")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("trustworthy"):
        print("Not sent: that saved run was not trusted.")
        return
    print(f"Replaying {path.parent.name}: {len(data['listings'])} listing(s)")
    listings = [{**x, "title": "[replay of saved run] " + x["title"]} for x in data["listings"]]
    notify_new_listings(data["company"], listings, remember=False)


if __name__ == "__main__":
    main()