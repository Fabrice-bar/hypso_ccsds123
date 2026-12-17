#!/usr/bin/env python3
"""Fetch labeled HYPSO-1 captures from DataverseNO (doi:10.18710/ZR0MVS).

By default, find L1A files recursively and fetch their matching binary masks.
Use --include-cubes to fetch missing cubes too. Existing files are never replaced.

    python fetch_scene_data.py --out data
    python fetch_scene_data.py --out data --five --include-cubes
    python fetch_scene_data.py --out data --scenes 5 127 venice --include-cubes
    python fetch_scene_data.py --list
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

API = "https://dataverse.no/api/"
CATALOG = API + "datasets/:persistentId/?persistentId=doi:10.18710/ZR0MVS"
CUBE, MASK = "-l1a.nc", "-slc-labels.bin"
FIVE = (
    "bangladesh_2022-10-26T04-02-56Z",
    "doha_2022-09-12T06-38-31Z",
    "finnmark_2022-07-06T19-40-03Z",
    "lisbon_2022-09-22T10-55-19Z",
    "santarem_2022-09-24T13-52-04Z",
)


def catalog():
    with urlopen(CATALOG, timeout=90) as response:
        version = json.load(response)["data"]["latestVersion"]
    print(f"DataverseNO 10.18710/ZR0MVS v{version['versionNumber']}.{version['versionMinorNumber']}")
    entries = {}
    for row in version["files"]:
        f = row["dataFile"]
        folder = row.get("directoryLabel", "").split("/")[-1]
        number, _, stem = folder.partition("-")
        if row.get("restricted") or not number.isdigit() or not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
            continue
        for suffix in (MASK, CUBE):
            if f["filename"] == stem + suffix:
                item = entries.setdefault(stem, {"id": number})
                if suffix in item or item["id"] != number:
                    raise ValueError(f"Ambiguous catalog entry for {stem}")
                item[suffix] = f
    return {s: entry for s, entry in entries.items() if MASK in entry and CUBE in entry}


def select(entries, keys):
    for key in keys:
        key = Path(key).name.removesuffix(CUBE).removesuffix(MASK)
        hits = [
            s
            for s in entries
            if (entries[s]["id"] == key if key.isdigit() else s.lower().startswith(key.lower()))
        ]
        if len(hits) != 1:
            raise ValueError(f"Expected one labeled capture for {key!r}, found {len(hits)}. Use --list.")
        yield hits[0]


def plan(root, entries, keys, include_cubes):
    # Preserve nested dataset directories and avoid creating duplicate matches.
    local = {}
    for f in root.rglob("*"):
        if f.name.endswith((CUBE, MASK)) and f.is_file():
            local.setdefault(f.name, []).append(f)
    if keys is None:
        keys = [s for s in sorted(entries) if s + CUBE in local]
        for name in sorted(local):
            if name.endswith(CUBE) and name.removesuffix(CUBE) not in entries:
                print(f"Skipping {name}, no matching public label in this dataset.", file=sys.stderr)
        if not keys:
            raise ValueError(
                "No labeled cubes found. Supply --five or --scenes, plus --include-cubes if needed."
            )
    jobs = []
    for stem in dict.fromkeys(select(entries, keys)):
        for ext in (MASK, CUBE):
            if len(local.get(stem + ext, [])) > 1:
                raise ValueError(f"Multiple copies of {stem + ext} in {root}. Narrow --out.")
        folder = next((local[stem + ext][0].parent for ext in (CUBE, MASK) if stem + ext in local), root)
        for ext in (MASK, CUBE) if include_cubes else (MASK,):
            dest = local.get(stem + ext, [folder / (stem + ext)])[0]
            jobs.append((dest, entries[stem][ext]))
    return jobs


def verify(path, record):
    check = record["checksum"]
    digest = hashlib.new(check["type"].lower().replace("-", ""), usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if path.stat().st_size != record["filesize"] or digest.hexdigest() != check["value"].lower():
        raise ValueError(
            f"Size or checksum mismatch for {record['filename']} at {path}. No files replaced."
        )


def fetch(dest, record):
    if dest.exists():
        verify(dest, record)
        print(f"Verified existing {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = API + "access/datafile/" + str(int(record["id"]))
    print(f"Fetching {dest} ({record['filesize']:,} bytes)", flush=True)
    # Stage in the destination filesystem, then atomically link without overwriting.
    with tempfile.TemporaryDirectory(prefix=".hypso-", dir=dest.parent) as scratch:
        partial = Path(scratch) / "download.part"
        with urlopen(url, timeout=120) as response, partial.open("wb") as handle:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                handle.write(chunk)
                if handle.tell() > record["filesize"]:
                    raise ValueError(f"Excess data for {dest.name}")
        verify(partial, record)
        os.link(partial, dest)
    print(f"Verified {dest}")


def retry(func, *args):
    for attempt in range(3):
        try:
            return func(*args)
        except (TimeoutError, ConnectionError, HTTPException, OSError) as exc:
            if attempt == 2 or isinstance(exc, (FileExistsError, PermissionError)):
                raise
            print(f"Transfer failed ({exc}). Retrying.", file=sys.stderr)
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data"), help="input and download root (default data)"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--five", action="store_const", const=FIVE, dest="scenes", help="original five captures"
    )
    group.add_argument("--scenes", nargs="+", help="capture IDs, filenames or unambiguous prefixes")
    group.add_argument("--list", action="store_true", help="show labeled scene IDs and names")
    parser.add_argument(
        "--include-cubes", action="store_true", help="also download or verify matching L1A cubes"
    )
    parser.add_argument("--dry-run", action="store_true", help="show the plan without downloading files")
    args = parser.parse_args()
    entries = retry(catalog)
    if not entries:
        raise ValueError("No labeled scenes in the catalog. Check the dataset version and file layout.")
    if args.list:
        for stem, entry in sorted(entries.items(), key=lambda it: int(it[1]["id"])):
            print(f"{entry['id']:>3}  {stem}")
        return
    jobs = plan(args.out, entries, args.scenes, args.include_cubes)
    for path, record in jobs:
        if args.dry_run:
            action = "Verify" if path.exists() else "Fetch"
            print(f"{action} {path} ({record['filesize']:,} bytes)")
        else:
            retry(fetch, path, record)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, HTTPException) as err:
        raise SystemExit(f"Data retrieval failed. {err}")
