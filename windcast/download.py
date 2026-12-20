"""Fetch only Turbine 1's 10-minute SCADA files from the Kelmarsh archives.

The yearly zips hold six turbines (about 1.5 GB for four years). HTTP range requests
let us extract just the member we need. zipfile checks each member's CRC-32 on read.

python -m windcast.download          the four years used for forecasting
python -m windcast.download --all    every year, for the 2027 outlook
"""
import csv
import http.client
import io
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import sys
import time

from windcast.config import ALL_ZIP_NAMES, RAW_DIR, TURBINE, ZIP_NAMES

BASE = "https://zenodo.org/api/records/16807551/files/{}/content"
BLOCK = 4 * 1024 * 1024


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, with one cached block."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.block_start, self.block = 0, b""
        with self._get(0, 0) as r:
            if r.status != 206:
                raise RuntimeError(f"{url} ignored the Range header")
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, start, end):
        req = Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python"})
        return urlopen(req, timeout=120)

    def _read_range(self, start, end, attempts=4):
        for attempt in range(attempts):
            try:
                with self._get(start, end) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
            except (OSError, http.client.HTTPException):
                if attempt == attempts - 1:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError(f"Could not read bytes {start}-{end} of {self.url}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        offset = self.pos - self.block_start
        if not 0 <= offset < len(self.block):
            end = min(self.pos + BLOCK, self.size) - 1
            self.block = self._read_range(self.pos, end)
            self.block_start, offset = self.pos, 0
        chunk = self.block[offset:offset + len(buf)]
        buf[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


KEEP = ("# Date and time", "Wind speed (m/s)", "Wind direction (°)",
        "Nacelle ambient temperature (°C)", "Power (kW)")
MIN_FREE_GB = 2


def slim_copy(src, dst):
    """Copy only the columns the project reads. Newer years hold ~470 columns (about 3 GB a year)."""
    for line in src:
        if line.startswith("# Date and time"):
            break
    else:
        raise RuntimeError("No '# Date and time' header found")
    header = next(csv.reader([line]))
    missing = [c for c in KEEP if c not in header]
    if missing:
        raise RuntimeError(f"Columns not found: {missing}")
    columns = [header.index(c) for c in KEEP]
    writer = csv.writer(dst)
    writer.writerow(KEEP)
    for row in csv.reader(src):
        writer.writerow([row[i] for i in columns])


def fetch(year):
    target = RAW_DIR / f"turbine{TURBINE}_{year}.csv"
    if target.exists():
        return f"{target.name}: already present"
    with zipfile.ZipFile(io.BufferedReader(RangeFile(BASE.format(ALL_ZIP_NAMES[year])))) as z:
        pattern = re.compile(rf"Turbine_Data_Kelmarsh_{TURBINE}_.*\.csv$")
        members = [n for n in z.namelist() if pattern.search(n)]
        if len(members) != 1:
            raise RuntimeError(f"{year}: expected one turbine file, found {members}")
        partial = target.with_suffix(".part")
        with z.open(members[0]) as raw, open(partial, "w", encoding="utf-8", newline="") as dst:
            slim_copy(io.TextIOWrapper(raw, encoding="utf-8"), dst)
        partial.replace(target)
    return f"{target.name}: {target.stat().st_size / 1e6:.0f} MB"


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(RAW_DIR).free / 1e9
    if free < MIN_FREE_GB:
        sys.exit(f"Only {free:.1f} GB free on the data drive; need {MIN_FREE_GB} GB. Free some space first.")
    years = ALL_ZIP_NAMES if "--all" in sys.argv else ZIP_NAMES
    with ThreadPoolExecutor(4) as pool:
        for message in pool.map(fetch, years):
            print(message, flush=True)
