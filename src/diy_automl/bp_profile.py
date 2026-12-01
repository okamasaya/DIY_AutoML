"""Optional configuration bundled with the official BP desktop build."""

from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def desktop_profile():
    try:
        from ._bp_build_profile import DATA
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}._bp_build_profile":
            raise
    else:
        return DATA
    profile = Path(__file__).with_name("bp_profile.json")
    if not profile.is_file():
        return {}
    return json.loads(profile.read_text(encoding="utf-8"))
