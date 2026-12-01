"""Materialize optional build inputs without printing their contents."""

import json
import os
from pathlib import Path


def main():
    raw = os.environ.get("BP_DESKTOP_RELEASE_PROFILE")
    if raw:
        data = json.loads(raw)
        if not data:
            raise ValueError("The official build configuration is empty")
        Path("src/diy_automl/_bp_build_profile.py").write_text(f"DATA = {data!r}\n", encoding="utf-8")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8", newline="\n") as output:
        print(f"configured={str(bool(raw)).lower()}", file=output)


if __name__ == "__main__":
    main()
