"""Download NHANES 2013-2018 public-use XPT datasets from CDC.

Run: python scripts/download_nhanes.py
"""
from pathlib import Path
from urllib.request import Request, urlopen
import time

COMPONENTS = ("DEMO", "MCQ", "BMX", "BPX", "TCHOL", "DIQ", "SMQ", "HDL")
CYCLES = {2013: "H", 2015: "I", 2017: "J"}
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for year, suffix in CYCLES.items():
        for component in COMPONENTS:
            filename = f"{component}_{suffix}.XPT"
            path = DEST / filename
            if path.exists() and path.stat().st_size > 100:
                print(f"Exists: {filename}")
                continue
            url = f"{BASE}/{year}/DataFiles/{component}_{suffix}.xpt"
            req = Request(url, headers={"User-Agent": "NHANES-research/1.0"})
            for attempt in range(3):
                try:
                    with urlopen(req, timeout=90) as response:
                        data = response.read()
                    if len(data) < 100 or b"HEADER RECORD" not in data[:160]:
                        raise ValueError(f"Unexpected XPT response from {url}")
                    path.write_bytes(data)
                    print(f"Downloaded {filename}: {len(data):,} bytes")
                    break
                except Exception as exc:
                    if attempt == 2:
                        print(f"FAILED {filename}: {exc}")
                        raise
                    time.sleep(2 * (attempt + 1))

if __name__ == "__main__":
    main()
