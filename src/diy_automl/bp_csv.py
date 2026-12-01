"""Encoding detection at the BP desktop CSV boundary."""

from codecs import BOM_UTF8
from pathlib import Path


CSV_ENCODING_ERROR = "CSV の文字コードを読み取れません。UTF-8 または Shift_JIS（CP932）で保存してください。"


def bp_csv_encoding(source):
    """Prefer UTF-8 and validate the whole file, including non-ASCII data below an ASCII header."""
    source = Path(source)
    with source.open("rb") as stream:
        has_bom = stream.read(len(BOM_UTF8)) == BOM_UTF8

    for encoding in ("utf-8-sig",) if has_bom else ("utf-8-sig", "cp932"):
        try:
            with source.open(encoding=encoding, newline="") as stream:
                while stream.read(256 * 1024):
                    pass
        except UnicodeDecodeError:
            continue
        return encoding
    raise ValueError(CSV_ENCODING_ERROR)
