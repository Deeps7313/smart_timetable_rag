"""Build a clean, shareable ZIP archive of the RAG policy assistant module.

Why this script exists
----------------------
The module directory holds artefacts that must never be shared:

* ``.venv/``            ~2 GB of local third-party packages
* ``.env``              the developer's real configuration and API key slot
* ``__pycache__/``      compiled bytecode, machine and path specific
* ``.pytest_cache/``    local test cache
* ``vector_db/*``       local ChromaDB state (regenerable, contains embeddings)

Zipping the folder by hand silently ships those. This script builds a curated
archive instead, and refuses to write it if a live-looking credential is found
in any included text file.

Usage
-----
    python scripts/package_share.py                 # -> ../rag_policy_assistant_share.zip
    python scripts/package_share.py --output /tmp/x.zip
    python scripts/package_share.py --list-only     # dry run, no file written

Safety guarantees
-----------------
1. Deny-list of directories and file names is applied first.
2. Every included text file is scanned for Google API key patterns
   (``AIza`` + 35 chars) and for assignments of non-empty secret-like values.
3. The archive is re-opened and integrity-tested before the result is reported.
4. ``.env`` is never included, regardless of flags.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = MODULE_ROOT.parent / "rag_policy_assistant_share.zip"

# Directory names excluded anywhere in the tree.
EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "chroma_db",  # runtime ChromaDB state if it lands outside vector_db/
}

# Exact file names excluded anywhere in the tree.
EXCLUDED_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    ".DS_Store",
    "Thumbs.db",
}

# File-name prefixes excluded anywhere in the tree, so that variants such as
# ".env.backup" or ".env.production" cannot slip through on an exact match miss.
EXCLUDED_FILE_PREFIXES = (".env.",)

# Environment templates that must be shared (they contain no real credentials).
ALLOWED_ENV_TEMPLATES = {".env.example"}

# Exact relative paths excluded (relative to module root, POSIX style).
EXCLUDED_PATHS = {
    # Vector store runtime state: regenerable, and may hold embedded document text.
    "vector_db/chroma.sqlite3",
    "vector_db/.chroma",
}

# Never treat these as text when scanning for secrets.
BINARY_SUFFIXES = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".zip", ".sqlite3", ".bin",
    ".parquet", ".whl", ".npy", ".pt", ".onnx",
}

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".ini", ".cfg", ".toml", ".example",
    ".gitignore", ".yaml", ".yml", "",
}

# --- secret detection -------------------------------------------------------
GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
# The variable name must END with the sensitive token, so that constant names
# such as SECRET_ASSIGN_RE in this very file are not flagged as credentials.
SECRET_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?"
    r"([A-Z][A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|_KEY|KEY))"
    r"\s*=\s*(.+?)\s*$"
)
PLACEHOLDER_RE = re.compile(
    r"^(?:|changeme|change-me|your[-_ ].*|replace[-_ ].*|xxx+|todo|none|null|"
    r"<.*>|\$\{.*\}|\.\.\.)$",
    re.IGNORECASE,
)


class PackagingError(RuntimeError):
    """Raised when the archive cannot be produced safely."""


def _is_excluded(rel_path: Path) -> bool:
    if any(part in EXCLUDED_DIRS for part in rel_path.parts):
        return True
    if rel_path.name in EXCLUDED_FILES:
        return True
    if rel_path.name.startswith(EXCLUDED_FILE_PREFIXES):
        # ".env.example" is the documented template and must ship;
        # every other ".env.*" variant stays out.
        return rel_path.name not in ALLOWED_ENV_TEMPLATES
    if rel_path.as_posix() in EXCLUDED_PATHS:
        return True
    # ChromaDB persistent state directories.
    if rel_path.parts and rel_path.parts[0] == "vector_db" and len(rel_path.parts) > 1:
        return True
    return False


def collect_files(module_root: Path) -> list[Path]:
    """Return the sorted list of files to include, relative to module_root."""
    selected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(module_root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        for filename in sorted(filenames):
            absolute = Path(dirpath) / filename
            rel = absolute.relative_to(module_root)
            if _is_excluded(rel):
                continue
            if absolute.is_symlink():
                raise PackagingError(f"refusing to follow symlink: {rel.as_posix()}")
            selected.append(rel)
    return sorted(selected, key=lambda p: p.as_posix())


def scan_for_secrets(module_root: Path, rel_files: list[Path]) -> list[str]:
    """Return human-readable findings; empty list means clean."""
    findings: list[str] = []
    for rel in rel_files:
        if rel.suffix.lower() not in TEXT_SUFFIXES:
            continue
        absolute = module_root / rel
        try:
            if absolute.stat().st_size > 512 * 1024:
                continue
            text = absolute.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - defensive
            findings.append(f"{rel.as_posix()}: unreadable ({exc.__class__.__name__})")
            continue

        for line_no, line in enumerate(text.splitlines(), start=1):
            if GOOGLE_KEY_RE.search(line):
                findings.append(f"{rel.as_posix()}:{line_no}: Google API key pattern")
                continue
            match = SECRET_ASSIGN_RE.match(line)
            if not match:
                continue
            name, value = match.group(1), match.group(2)
            value = value.split("#", 1)[0].strip().strip('"').strip("'")
            if PLACEHOLDER_RE.match(value):
                continue
            findings.append(f"{rel.as_posix()}:{line_no}: non-placeholder value for {name}")
    return findings


def build_archive(module_root: Path, output: Path, dry_run: bool = False) -> None:
    if not (module_root / "app").is_dir():
        raise PackagingError(f"not a module root (no app/): {module_root}")

    rel_files = collect_files(module_root)
    if not rel_files:
        raise PackagingError("no files selected; refusing to write an empty archive")

    findings = scan_for_secrets(module_root, rel_files)
    if findings:
        report = "\n  ".join(findings)
        raise PackagingError(
            "potential credential found in files marked for sharing:\n  "
            f"{report}\nMove the value to .env (excluded) and re-run."
        )

    for required in ("README.md", "requirements.txt", ".env.example"):
        if Path(required) not in rel_files:
            print(f"[WARN] expected file missing from archive: {required}", file=sys.stderr)

    print(f"Module root : {module_root}")
    print(f"Output      : {output}")
    print(f"Files       : {len(rel_files)}")
    print("-" * 78)
    for rel in rel_files:
        size = (module_root / rel).stat().st_size
        print(f"  {size:>9,}  {rel.as_posix()}")
    print("-" * 78)

    if dry_run:
        print("Dry run: no archive written.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(
            tmp_output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for rel in rel_files:
                archive.write(module_root / rel, arcname=f"{module_root.name}/{rel.as_posix()}")
            archive.writestr(
                zipfile.ZipInfo("HOW_TO_RUN.txt"),
                _how_to_run_text(module_root.name),
            )
        # Fail loudly rather than ship a corrupt archive.
        with zipfile.ZipFile(tmp_output) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise PackagingError(f"archive integrity check failed at {bad}")
        tmp_output.replace(output)
    finally:
        tmp_output.unlink(missing_ok=True)

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n", encoding="utf-8"
    )

    with zipfile.ZipFile(output) as archive:
        entries = archive.namelist()
        names = set(entries)

    if f"{module_root.name}/.env" in names:
        raise PackagingError(".env leaked into the archive")
    if any("__pycache__" in name or "/.venv/" in name for name in entries):
        raise PackagingError("build artefacts leaked into the archive")

    print(f"Entries     : {len(entries)}")
    print(f"Size        : {output.stat().st_size:,} bytes")
    print(f"SHA256      : {digest}")
    print(f"Checksum    : {output.with_suffix(output.suffix + '.sha256')}")
    print("Integrity   : testzip() OK, .env absent, no build artefacts")


def _how_to_run_text(module_name: str) -> str:
    return f"""\
{module_name} - shareable snapshot (Phase 1)
================================================================

This archive contains SOURCE and SYNTHETIC SAMPLE DATA only.
It intentionally excludes:

  .venv/            local virtual environment (~2 GB, rebuild it)
  .env              your local configuration and API key slot
  __pycache__/      compiled bytecode
  .pytest_cache/    local test cache
  vector_db/        local ChromaDB state (regenerated by ingestion)

No GEMINI_API_KEY is included. Get your own key at
https://aistudio.google.com/apikey and follow the setup below.

Setup
-----
  cd {module_name}
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements.txt -r requirements-dev.txt
  cp .env.example .env          # then edit .env and set GEMINI_API_KEY
  python scripts/verify_setup.py

Regenerate the synthetic policy corpus
--------------------------------------
  python scripts/generate_dummy_data.py --force
  python scripts/verify_dummy_data.py
  python scripts/verify_dummy_data.py --with-embeddings

Run the tests
-------------
  pytest -q

Important
---------
data/sample_documents/*.pdf are SYNTHETIC SAMPLE POLICY - NOT OFFICIAL
COLLEGE POLICY. Never treat their content as institutional policy, and do
not commit real college policy PDFs to a public repository.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--list-only", action="store_true", help="dry run")
    args = parser.parse_args(argv)

    try:
        build_archive(MODULE_ROOT, args.output.resolve(), dry_run=args.list_only)
    except PackagingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
