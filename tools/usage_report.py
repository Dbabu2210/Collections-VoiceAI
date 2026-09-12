"""Print the recorded per-call usage and duration ledger. Reads local files only."""

import argparse
from pathlib import Path

from voice_agent.shared.usage import load_records, render_report


def main() -> None:
    """Render one day of usage, or every recorded day, as a plain table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usage-dir", type=Path, default=Path("output/usage"))
    parser.add_argument("--day", default="", help="YYYY-MM-DD in IST; omit for every day")
    args = parser.parse_args()
    print(render_report(load_records(args.usage_dir, args.day)))


if __name__ == "__main__":
    main()
