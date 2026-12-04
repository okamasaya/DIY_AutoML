"""Assemble the local preview of the UC_AutoMaiL introduction."""

from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]
PAGE_FILES = ("index.html", "styles.css", "site.js", "favicon.png")
PDF_FILES = (
    "UC_AutoMaiL_Alpha_Letter.pdf",
    "UC_AutoMaiL_Alpha_Abstract.pdf",
    "UC_AutoMaiL_Alpha_Full_Paper_Draft.pdf",
    "UC_AutoMaiL_Alpha_Tech_Note.pdf",
)


def build():
    source = ROOT / "site"
    pdf_source = ROOT / "output" / "pdf"
    output = ROOT / "dist" / "uc-automail"
    papers = output / "papers"

    inputs = [source / name for name in PAGE_FILES] + [pdf_source / name for name in PDF_FILES]
    missing = [path.relative_to(ROOT).as_posix() for path in inputs if not path.is_file()]
    if missing:
        raise SystemExit("Missing site inputs: " + ", ".join(missing))

    papers.mkdir(parents=True, exist_ok=True)
    for name in PAGE_FILES:
        copy2(source / name, output / name)
    for name in PDF_FILES:
        copy2(pdf_source / name, papers / name)
    (output / ".nojekyll").touch()
    return output


if __name__ == "__main__":
    print(build())
