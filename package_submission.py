"""Package reproducible code and an offline report without recursive archives.

The source ZIP contains first image pairs, source, tests, measurements, saved
flow arrays and the static report assets. The course handout and original
multi-frame archives are deliberately excluded. The submission ZIP contains a
webpage folder; the reviewed PDF and code ZIP occur once each in its downloads.
A SHA-256 manifest inside each archive supports integrity verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
OUTPUT = ROOT / "output"
PDF_NAME = "syde671-assignment5-report.pdf"
CODE_NAME = "syde671-assignment5-code.zip"
SUBMISSION_NAME = "syde671-assignment5-submission.zip"
INPUTS = (
    "data/synth/synth_000.pgm", "data/synth/synth_001.pgm",
    "data/sphere/sphere.0.ppm", "data/sphere/sphere.1.ppm", "data/sphere/sphere.1.pcm",
    "data/corridor/bt.000.pgm", "data/corridor/bt.001.pgm",
)
EXCLUDED_DIRS = {"__pycache__", ".git", ".venv", ".DS_Store", ".pytest_cache"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def clean_files(folder):
    return sorted(path for path in folder.rglob("*")
                  if path.is_file() and not any(part in EXCLUDED_DIRS for part in path.parts)
                  and path.suffix not in {".pyc", ".pyo"} and path.name != ".DS_Store") if folder.exists() else []


def code_files():
    paths = sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("requirements*.txt"))
    paths += [ROOT / "README.md"]
    paths += [ROOT / name for name in INPUTS]
    for directory in ("src", "tests", "config"):
        paths += clean_files(ROOT / directory)
    paths += [path for path in clean_files(ROOT / "results")
              if path.suffix.lower() in {".json", ".csv", ".npz", ".png", ".svg", ".jpg", ".jpeg"}]
    # Retain metadata, if present, but never the course handout or source ZIPs.
    paths += [path for path in clean_files(ROOT / "data")
              if path.suffix.lower() in {".json", ".csv"} and "provided" not in path.parts]
    paths += [path for path in clean_files(SITE) if "downloads" not in path.relative_to(SITE).parts]
    required = [ROOT / "README.md", ROOT / "requirements.txt", SITE / "index.html"]
    for path in [*required, *(ROOT / name for name in INPUTS)]:
        if not path.is_file():
            raise FileNotFoundError(f"Required packaging input is missing: {path}")
    return sorted(set(paths))


def write_archive(destination, members, kind):
    """Write stable-order ZIP members and a manifest, then verify the bytes."""
    names = [name for _, name in members]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive paths")
    manifest = {"schema_version": 1, "kind": kind,
                "hash_algorithm": "sha256", "files": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=8) as archive:
        for path, name in sorted(members, key=lambda item: item[1]):
            data = path.read_bytes()
            archive.writestr(name, data)
            manifest["files"][name] = {"bytes": len(data), "sha256": sha256(data)}
        archive.writestr("package-manifest.json", json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    verify_archive(destination)
    return manifest


def verify_archive(path):
    with ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP integrity check failed: {bad}")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Archive contains duplicate paths")
        manifest = json.loads(archive.read("package-manifest.json"))
        if set(archive.namelist()) != set(manifest["files"]) | {"package-manifest.json"}:
            raise ValueError("Archive contents do not match the manifest")
        for name, expected in manifest["files"].items():
            data = archive.read(name)
            if len(data) != expected["bytes"] or sha256(data) != expected["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {name}")
    return manifest


def build_packages():
    pdf = OUTPUT / "pdf" / PDF_NAME
    if not pdf.is_file():
        raise FileNotFoundError("Create and visually inspect the report PDF before packaging: " + str(pdf))
    downloads = SITE / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, downloads / PDF_NAME)
    files = code_files()
    code = OUTPUT / CODE_NAME
    code_manifest = write_archive(code, [(path, path.relative_to(ROOT).as_posix()) for path in files], "reproducible-code")
    shutil.copyfile(code, downloads / CODE_NAME)
    # Do not distribute a previous full submission ZIP inside the offline site.
    site_files = [path for path in clean_files(SITE)
                  if path.name != SUBMISSION_NAME and not path.name.endswith("-submission.zip")]
    members = [(path, "webpage/" + path.relative_to(SITE).as_posix()) for path in site_files]
    submission = OUTPUT / SUBMISSION_NAME
    submission_manifest = write_archive(submission, members, "offline-submission")
    for filename in (PDF_NAME, CODE_NAME):
        matches = [name for name in submission_manifest["files"] if Path(name).name == filename]
        if matches != ["webpage/downloads/"+filename]:
            raise ValueError(f"Submission must contain exactly one copy of {filename}")
    summary = {
        "code": {"path": str(code.relative_to(ROOT)), "files": len(code_manifest["files"]),
                 "bytes": code.stat().st_size, "sha256": sha256(code.read_bytes())},
        "submission": {"path": str(submission.relative_to(ROOT)), "files": len(submission_manifest["files"]),
                       "bytes": submission.stat().st_size, "sha256": sha256(submission.read_bytes())},
        "excluded": ["course handout", "original multi-frame ZIPs", "unused later frames", "virtual environments", "review files"],
        "entry_point": "webpage/index.html",
    }
    (OUTPUT / "package-verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Verify an existing package against its internal SHA-256 manifest")
    args = parser.parse_args()
    if args.verify:
        manifest = verify_archive(args.verify)
        print(f"Verified {len(manifest['files'])} files in {args.verify}")
    else:
        print(json.dumps(build_packages(), indent=2))


if __name__ == "__main__":
    main()
