"""Fetch a bounded subset of KITTI raw scans and their timing files."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32


DRIVES = {"02": "2011_10_03_drive_0034", "04": "2011_09_30_drive_0016", "05": "2011_09_30_drive_0018",
          "06": "2011_09_30_drive_0020", "07": "2011_09_30_drive_0027",
          "09": "2011_09_30_drive_0033", "10": "2011_09_30_drive_0034"}
LEFT_FRAMES = tuple(range(10, 300, 15))
MAX_TRANSFER = 90_000_000


class ArchiveRanges(io.RawIOBase):
    """Expose the public ZIP to zipfile without downloading the whole archive."""

    def __init__(self, url):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=20) as response:
            self.length = int(response.headers["Content-Length"])
        self.offset = 0
        self.transferred = 0
        self.cache_start = 0
        self.cache = b""

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.length}[whence]
        position = origin + offset
        if position < 0:
            raise OSError("negative archive offset")
        self.offset = position
        return position

    def read(self, size=-1):
        start = self.offset
        end = self.length if size < 0 else min(start + size, self.length)
        if end <= start:
            return b""
        if not (self.cache_start <= start and end <= self.cache_start + len(self.cache)):
            fetch_end = min(self.length, max(end, start + 32768))
            expected = fetch_end - start
            if self.transferred + expected > MAX_TRANSFER:
                raise OSError("requested ZIP entries exceed the transfer limit")
            headers = {"Range": f"bytes={start}-{fetch_end - 1}"}
            with urlopen(Request(self.url, headers=headers), timeout=25) as response:
                if response.status != 206 or response.headers.get("Content-Range") != (
                    f"bytes {start}-{fetch_end - 1}/{self.length}"
                ):
                    raise OSError("server did not provide the requested ZIP range")
                payload = response.read(expected + 1)
            if len(payload) != expected:
                raise OSError("incomplete ZIP range")
            self.cache_start, self.cache = start, payload
            self.transferred += expected
        self.offset = end
        return self.cache[start - self.cache_start:end - self.cache_start]


def fetch(output, *, sequence="07", window=None):
    output.mkdir(parents=True, exist_ok=True)
    drive = DRIVES[sequence]
    archive_url = f"https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{drive}/{drive}_sync.zip"
    prefix = f"{drive[:10]}/{drive}_sync/"
    if window is None and sequence != "07":
        raise ValueError("a frame range is required outside the default sequence 07 scan-pair experiment")
    if window is not None and not (0 <= window[0] < window[1] and window[1] - window[0] < 42):
        raise ValueError("select between 2 and 42 consecutive frames")
    if window is None:
        frames = [frame for first in LEFT_FRAMES for frame in (first, first + 1)]
    else:
        frames = range(window[0], window[1] + 1)
    members = {f"{frame:010d}.bin": f"velodyne_points/data/{frame:010d}.bin" for frame in frames}
    members.update({"camera-times.txt": "image_00/timestamps.txt",
                    "lidar-start.txt": "velodyne_points/timestamps_start.txt",
                    "lidar-end.txt": "velodyne_points/timestamps_end.txt"})
    with ArchiveRanges(archive_url) as stream, ZipFile(stream) as archive:
        digest = {}
        for filename, member in members.items():
            entry = archive.getinfo(prefix + member)
            existing = output / filename
            payload = existing.read_bytes() if existing.exists() else b""
            if len(payload) != entry.file_size or entry.CRC != crc32(payload):
                # Cache the local header and compressed bytes in a single HTTP request.
                stream.seek(entry.header_offset)
                stream.read(entry.compress_size + 4096)
                payload = archive.read(entry)
                existing.write_bytes(payload)
            digest[filename] = hashlib.sha256(payload).hexdigest()
        manifest = {"archive": archive_url}
        if window is None:
            manifest["left_frames"] = list(LEFT_FRAMES)
        else:
            manifest.update({"sequence": sequence, "window": list(window)})
        manifest["sha256"] = digest
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return stream.transferred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=DRIVES, default="07")
    parser.add_argument("--window", type=int, nargs=2, metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    transferred = fetch(args.output, sequence=args.sequence, window=args.window)
    print(f"Fetched {transferred:,} ZIP bytes for sequence {args.sequence}.")
