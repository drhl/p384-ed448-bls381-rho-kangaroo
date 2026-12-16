#!/usr/bin/env python3
"""Clean-room public GitHub artifact exporter & verifier for `p384-ed448-subwarp-rho`.

Exports a self-contained, double-blind-clean public release directory strictly
outside the source repository using an explicit clean-room allowlist:

  Default (public code + verified artifact bundle; `--include-paper` False):
    - Top-level: LICENSE, .gitignore, .gitattributes, CMakeLists.txt, Dockerfile, README.md
    - Source:    src/ (CUDA/PTX field & walk kernels, Kangaroo solver, C++20 CPU baseline)
    - Tests:     tests/ (Gate 1 & Gate 2 CPU+GPU verification suites)
    - Scripts:   scripts/ (all offline verifiers, harnesses, privacy & provenance tools)
    - Results:   results/ (archived deterministic JSONs + results/SHA256SUMS)
    - Docs:      docs/REPRODUCIBILITY.md, docs/PLAN_PAPER3.md, docs/PHASE1_REPORT.md,
                 docs/PHASE2_REPORT.md, docs/PHASE3_REPORT.md,
                 docs/CPU_BASELINE_REPORT.md, docs/CERTIFICATES_AND_SECURITY_REPORT.md
    (Excludes .git, paper/ LaTeX drafts, internal planning/review notes, __pycache__,
     compiled binaries, local denylists, and editor/OS clutter.)

  Optional (`--include-paper`):
    - Additionally exports clean manuscript sources & publication figures under paper/
      (excluding LaTeX build outputs such as *.aux, *.bbl, *.log, paper/*.pdf).

  Manifest & Verification (`--verify`):
    - Writes deterministic LF-only `RELEASE_MANIFEST.json` inside `--out-dir`
      recording file count, total bytes, exact SHA-256 of every exported file, and
      structured verification verdicts (with zero host-identifying paths).
    - Runs all post-export hygiene checks, `results/SHA256SUMS` verification,
      all zero-GPU offline cryptographic/numerical verifiers under `-O`, and
      `scripts/check_privacy.py --strict-filenames` (plus `--require-denylist`
      when `--denylist` is supplied).

Design invariants (Day-0 rules):
  - ZERO `ast.Assert` statements (100% active under `python` and `python -O`).
  - Strictly LF (`\\n`) outputs across Windows and Linux/WSL.
  - Refuses to write inside the source repository or dangerous system roots.
  - Leaves ZERO `__pycache__` directories in either source or exported stage.

Usage:
    python3 -O scripts/build_public_release.py --out-dir /var/tmp/p384_public_release_stage --verify
    python3 -O scripts/build_public_release.py --out-dir /var/tmp/p384_public_release_stage \\
        --denylist /var/tmp/external_denylist.txt --verify
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SOURCE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FILENAME = "RELEASE_MANIFEST.json"

# ---------------------------------------------------------------------------
# Explicit Clean-Room Allowlists & Hygiene Rules
# ---------------------------------------------------------------------------

TOP_LEVEL_FILES: tuple[str, ...] = (
    ".gitattributes",
    ".gitignore",
    "CMakeLists.txt",
    "Dockerfile",
    "LICENSE",
    "README.md",
)

PUBLIC_DOCS_ALLOWLIST: tuple[str, ...] = (
    "docs/CERTIFICATES_AND_SECURITY_REPORT.md",
    "docs/CPU_BASELINE_REPORT.md",
    "docs/PHASE1_REPORT.md",
    "docs/PHASE2_REPORT.md",
    "docs/PHASE3_REPORT.md",
    "docs/PLAN_PAPER3.md",
    "docs/REPRODUCIBILITY.md",
)

SRC_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".cuh", ".cu", ".hpp", ".cpp", ".h", ".c", ".txt", ".md",
})

TESTS_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".cu", ".cuh", ".cpp", ".hpp", ".h", ".c", ".py", ".txt", ".md",
})

SCRIPTS_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".py", ".sh",
})

RESULTS_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".json", ".csv", ".txt", ".log",
})

PAPER_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".tex", ".bib", ".py", ".md", ".txt", ".cls", ".sty", ".bst", ".json", ".png", ".pdf",
})

PAPER_BUILD_ARTIFACT_EXTS: frozenset[str] = frozenset({
    ".aux", ".bbl", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".toc", ".lof", ".lot",
})

BINARY_ASSET_EXTS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".pdf", ".bin",
})

FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset({
    ".git",
    "__pycache__",
    "build",
    "out",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    ".vscode",
    ".idea",
})

FORBIDDEN_FILE_NAMES: frozenset[str] = frozenset({
    ".privacy_denylist.local",
    ".env",
    ".DS_Store",
    "Thumbs.db",
    ".gitkeep",
    "authorized_keys",
    "known_hosts",
})

COMPILED_OR_JUNK_EXTS: frozenset[str] = frozenset({
    ".o", ".obj", ".a", ".lib", ".so", ".dll", ".dylib", ".exe",
    ".ptx", ".cubin", ".fatbin", ".sass",
    ".ncu-rep", ".nsys-rep", ".sqlite", ".qdrep",
    ".pyc", ".pyo", ".pyd",
    ".pem", ".key", ".ppk", ".p12", ".pfx", ".kdbx", ".ovpn",
    ".bak", ".orig", ".swp", ".swo",
})

MACHO_MAGICS: tuple[bytes, ...] = (
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
)

# ---------------------------------------------------------------------------
# Runtime Check Ledger (ZERO `assert`, 100% immune to `python -O` / `-OO`)
# ---------------------------------------------------------------------------


class ReleaseError(RuntimeError):
    """Raised on invalid arguments, unsafe target paths, or failed checks."""


class CheckLedger:
    """Explicit runtime check accumulator unaffected by Python -O."""

    def __init__(self) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.failures: list[str] = []

    def check(self, condition: bool, name: str, detail: str = "") -> bool:
        if condition:
            self.passed += 1
            return True
        self.failed += 1
        msg = f"{name}: {detail}" if detail else name
        self.failures.append(msg)
        return False

    @property
    def total(self) -> int:
        return self.passed + self.failed

    @property
    def all_passed(self) -> bool:
        return self.failed == 0 and self.passed > 0


# ---------------------------------------------------------------------------
# Path Safety & Hashing Utilities
# ---------------------------------------------------------------------------


def _norm_path_str(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _is_same_or_inside(child: Path, parent: Path) -> bool:
    c_str = _norm_path_str(child)
    p_str = _norm_path_str(parent)
    try:
        return os.path.commonpath([c_str, p_str]) == p_str
    except ValueError:
        return False


def validate_out_dir(out_dir_raw: Path, source_root: Path, force: bool) -> Path:
    """Ensure `--out-dir` is strictly outside the source repo and safe to write."""
    out_dir = out_dir_raw.expanduser().resolve()
    src = source_root.resolve()

    if _is_same_or_inside(out_dir, src):
        raise ReleaseError(
            "Refusing to export inside (or onto) the source repository; "
            "choose an external staging directory such as /var/tmp/p384_public_release_stage."
        )
    if _is_same_or_inside(src, out_dir):
        raise ReleaseError(
            "Refusing to use an ancestor of the source repository as --out-dir."
        )
    if out_dir == out_dir.parent:
        raise ReleaseError("Refusing to use a filesystem root as --out-dir.")

    forbidden_exact: list[Path] = [Path.home().resolve(), Path(tempfile.gettempdir()).resolve()]
    if os.name == "posix":
        for posix_tmp in (Path("/tmp"), Path("/var/tmp")):
            if posix_tmp.exists():
                forbidden_exact.append(posix_tmp.resolve())
    for bad in forbidden_exact:
        if _norm_path_str(out_dir) == _norm_path_str(bad):
            raise ReleaseError(
                "Refusing to write directly into home or system temp root; "
                "specify a dedicated subdirectory."
            )

    if out_dir.exists():
        if not out_dir.is_dir():
            raise ReleaseError(f"--out-dir exists and is not a directory: {out_dir}")
        has_entries = any(out_dir.iterdir())
        if has_entries and not force:
            raise ReleaseError(
                f"--out-dir already exists and is non-empty: {out_dir} "
                "(pass --force to replace it cleanly)."
            )

    return out_dir


def validate_denylists(
    denylists: list[Path],
    source_root: Path,
    out_dir: Path,
) -> list[Path]:
    """Validate optional external denylist paths (must exist outside repo & export)."""
    resolved: list[Path] = []
    for raw in denylists:
        p = raw.expanduser().resolve()
        if not p.is_file():
            raise ReleaseError(f"Denylist file not found (or not a regular file): {p}")
        if _is_same_or_inside(p, source_root):
            raise ReleaseError("Denylist file must reside OUTSIDE the source repository.")
        if _is_same_or_inside(p, out_dir):
            raise ReleaseError("Denylist file must reside OUTSIDE --out-dir.")
        resolved.append(p)
    return resolved


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_compiled_binary_header(data: bytes) -> bool:
    """Detect ELF, Mach-O, or PE/COFF executable headers (catches extensionless binaries)."""
    if len(data) < 4:
        return False
    if data.startswith(b"\x7fELF"):
        return True
    if any(data.startswith(magic) for magic in MACHO_MAGICS):
        return True
    if data.startswith(b"MZ") and len(data) >= 64:
        pe_off = int.from_bytes(data[60:64], "little")
        if 0 <= pe_off <= len(data) - 4 and data[pe_off : pe_off + 4] == b"PE\x00\x00":
            return True
    return False


# ---------------------------------------------------------------------------
# Clean-Room File Collection & Export
# ---------------------------------------------------------------------------


def _should_skip_rel(rel: Path) -> bool:
    if any(part in FORBIDDEN_DIR_NAMES or part.startswith("build-") for part in rel.parts):
        return True
    name = rel.name
    if name in FORBIDDEN_FILE_NAMES or name.startswith(".env.") or name.endswith("~"):
        return True
    if rel.suffix.lower() in COMPILED_OR_JUNK_EXTS:
        return True
    return False


def collect_export_files(source_root: Path, include_paper: bool) -> list[Path]:
    """Return sorted relative Paths of all files allowed in the clean-room export."""
    selected: dict[str, Path] = {}

    def _add_file(rel: Path) -> None:
        full = source_root / rel
        if not full.is_file():
            raise ReleaseError(f"Required allowlisted file missing: {rel.as_posix()}")
        if _should_skip_rel(rel):
            raise ReleaseError(f"Allowlisted file rejected by hygiene filter: {rel.as_posix()}")
        selected[rel.as_posix()] = rel

    # 1. Required top-level files
    for rel_str in TOP_LEVEL_FILES:
        _add_file(Path(rel_str))

    # 2. Required public documentation allowlist (explicitly excludes internal drafts/plans)
    for rel_str in PUBLIC_DOCS_ALLOWLIST:
        _add_file(Path(rel_str))

    # 3. Clean directories with extension allowlists
    dir_specs: list[tuple[str, frozenset[str], frozenset[str]]] = [
        ("src", SRC_ALLOWED_EXTS, frozenset()),
        ("tests", TESTS_ALLOWED_EXTS, frozenset()),
        ("scripts", SCRIPTS_ALLOWED_EXTS, frozenset()),
        ("results", RESULTS_ALLOWED_EXTS, frozenset({"SHA256SUMS"})),
    ]
    for dir_name, allowed_exts, allowed_names in dir_specs:
        base = source_root / dir_name
        if not base.is_dir():
            raise ReleaseError(f"Required source directory missing: {dir_name}/")
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source_root)
            if _should_skip_rel(rel):
                continue
            if path.name in allowed_names or path.suffix.lower() in allowed_exts:
                selected[rel.as_posix()] = rel

    # 4. Optional paper/ manuscript & figure assets (only when --include-paper is set)
    if include_paper:
        paper_dir = source_root / "paper"
        if not paper_dir.is_dir():
            raise ReleaseError("--include-paper set, but paper/ directory is missing.")
        for path in sorted(paper_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source_root)
            if _should_skip_rel(rel):
                continue
            rel_posix = rel.as_posix()
            if rel_posix.endswith(".synctex.gz"):
                continue
            ext = path.suffix.lower()
            if ext in PAPER_BUILD_ARTIFACT_EXTS:
                continue
            # Exclude compiled top-level manuscript PDFs (paper/*.pdf), keep paper/figures/*.pdf
            if ext == ".pdf" and rel.parent == Path("paper"):
                continue
            if path.name == "Makefile" or ext in PAPER_ALLOWED_EXTS:
                selected[rel_posix] = rel

    return [selected[k] for k in sorted(selected.keys())]


def export_files(
    source_root: Path,
    out_dir: Path,
    rel_files: list[Path],
    force: bool,
) -> list[dict[str, Any]]:
    """Copy allowlisted files cleanly into `out_dir` and return deterministic inventory."""
    if out_dir.exists() and force:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inventory: list[dict[str, Any]] = []
    for rel in rel_files:
        src = source_root / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        raw = src.read_bytes()
        dst.write_bytes(raw)

        if os.name == "posix":
            is_script = rel.suffix.lower() == ".sh" or raw.startswith(b"#!")
            mode = 0o755 if is_script else 0o644
            os.chmod(dst, mode)

        inventory.append({
            "path": rel.as_posix(),
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        })

    return inventory


# ---------------------------------------------------------------------------
# Post-Export Clean-Room Verification Suite
# ---------------------------------------------------------------------------


def _run_child(
    cmd: list[str],
    cwd: Path,
    timeout_sec: int = 300,
) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _last_nonempty_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def audit_stage_hygiene(
    out_dir: Path,
    include_paper: bool,
    ledger: CheckLedger,
    allow_manifest: bool = False,
) -> dict[str, Any]:
    """Verify structural, line-ending, binary, exclusion, and zero-assert invariants."""
    git_hits: list[str] = []
    pycache_hits: list[str] = []
    compiled_hits: list[str] = []
    crlf_hits: list[str] = []
    tex_bib_hits: list[str] = []
    paper_dir_hits: list[str] = []
    secret_hits: list[str] = []
    non_allowlisted_docs: list[str] = []
    assert_hits: list[str] = []
    symlink_hits: list[str] = []

    allowed_docs_set = set(PUBLIC_DOCS_ALLOWLIST)
    scanned_files = 0
    scanned_py = 0

    for entry in sorted(out_dir.rglob("*")):
        rel = entry.relative_to(out_dir)
        rel_posix = rel.as_posix()
        parts = rel.parts

        if entry.is_symlink():
            symlink_hits.append(rel_posix)
        if ".git" in parts:
            git_hits.append(rel_posix)
        if "__pycache__" in parts or rel.suffix.lower() in {".pyc", ".pyo", ".pyd"}:
            pycache_hits.append(rel_posix)

        if not entry.is_file():
            continue

        if allow_manifest and rel_posix == MANIFEST_FILENAME:
            raw_m = entry.read_bytes()
            if b"\r\n" in raw_m:
                crlf_hits.append(rel_posix)
            continue

        scanned_files += 1
        ext = rel.suffix.lower()
        name = rel.name

        if name in FORBIDDEN_FILE_NAMES or name.startswith(".env.") or name.endswith("~"):
            secret_hits.append(rel_posix)
        if ext in COMPILED_OR_JUNK_EXTS:
            compiled_hits.append(rel_posix)

        raw = entry.read_bytes()
        if _is_compiled_binary_header(raw):
            compiled_hits.append(f"{rel_posix} (magic)")

        if ext not in BINARY_ASSET_EXTS:
            if b"\r\n" in raw:
                crlf_hits.append(rel_posix)

        if not include_paper:
            if ext in {".tex", ".bib"}:
                tex_bib_hits.append(rel_posix)
            if parts and parts[0] == "paper":
                paper_dir_hits.append(rel_posix)

        if parts and parts[0] == "docs" and rel_posix not in allowed_docs_set:
            non_allowlisted_docs.append(rel_posix)

        if ext == ".py":
            scanned_py += 1
            try:
                tree = ast.parse(raw.decode("utf-8"), filename=rel_posix)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        assert_hits.append(f"{rel_posix}:{node.lineno}")
            except (UnicodeDecodeError, SyntaxError) as exc:
                assert_hits.append(f"{rel_posix}:parse_error:{exc}")

    ledger.check(len(git_hits) == 0, "hygiene:zero_git_leftovers", f"found={git_hits}")
    ledger.check(len(pycache_hits) == 0, "hygiene:zero_pycache", f"found={pycache_hits}")
    ledger.check(len(compiled_hits) == 0, "hygiene:zero_compiled_binaries", f"found={compiled_hits}")
    ledger.check(len(crlf_hits) == 0, "hygiene:zero_crlf_files", f"found={crlf_hits}")
    ledger.check(len(secret_hits) == 0, "hygiene:zero_forbidden_files", f"found={secret_hits}")
    ledger.check(len(symlink_hits) == 0, "hygiene:zero_symlinks", f"found={symlink_hits}")
    ledger.check(len(non_allowlisted_docs) == 0, "hygiene:docs_allowlist_exact", f"extra={non_allowlisted_docs}")
    ledger.check(len(assert_hits) == 0, "hygiene:zero_ast_assert_in_python", f"found={assert_hits}")
    if not include_paper:
        ledger.check(len(tex_bib_hits) == 0, "hygiene:zero_tex_bib_when_paper_excluded", f"found={tex_bib_hits}")
        ledger.check(len(paper_dir_hits) == 0, "hygiene:zero_paper_dir_when_paper_excluded", f"found={paper_dir_hits}")

    return {
        "scanned_files": scanned_files,
        "scanned_python_scripts": scanned_py,
        "git_leftovers": len(git_hits),
        "pycache_entries": len(pycache_hits),
        "compiled_binaries": len(compiled_hits),
        "crlf_files": len(crlf_hits),
        "tex_bib_files": len(tex_bib_hits),
        "paper_dir_files": len(paper_dir_hits),
        "non_allowlisted_docs": len(non_allowlisted_docs),
        "forbidden_secret_files": len(secret_hits),
        "ast_assert_nodes": len(assert_hits),
        "symlinks": len(symlink_hits),
        "verdict": "PASS" if (
            not git_hits and not pycache_hits and not compiled_hits and not crlf_hits
            and not secret_hits and not symlink_hits and not non_allowlisted_docs
            and not assert_hits and (include_paper or (not tex_bib_hits and not paper_dir_hits))
        ) else "FAIL",
    }


def run_privacy_check(
    out_dir: Path,
    denylists: list[Path],
    ledger: CheckLedger,
    check_label: str,
) -> dict[str, Any]:
    """Run exported `scripts/check_privacy.py` against `out_dir`."""
    script = out_dir / "scripts" / "check_privacy.py"
    cmd = [
        sys.executable, "-B", "-O", str(script),
        "--root", str(out_dir),
        "--strict-filenames",
        "--skip-git-history",
        "--verbose",
    ]
    if denylists:
        cmd.extend(["--require-denylist", "--no-local-denylist"])
        for dl in denylists:
            cmd.extend(["--extra-terms-file", str(dl)])

    rc, stdout, stderr = _run_child(cmd, cwd=out_dir)
    last_line = _last_nonempty_line(stdout)
    ok_rc = rc == 0
    ok_zero = "private_refs = 0" in stdout
    ok_scope = (not denylists) or ("full_denylist+structural" in stdout)
    passed = ok_rc and ok_zero and ok_scope

    detail = f"rc={rc}, stdout={last_line!r}"
    if not passed and stderr.strip():
        detail += f", stderr={_last_nonempty_line(stderr)!r}"
    ledger.check(passed, check_label, detail)

    return {
        "returncode": rc,
        "summary": last_line,
        "denylist_enforced": bool(denylists),
        "denylist_files_count": len(denylists),
        "verdict": "PASS" if passed else "FAIL",
    }


def run_post_export_verification(
    out_dir: Path,
    include_paper: bool,
    denylists: list[Path],
    ledger: CheckLedger,
) -> dict[str, Any]:
    """Execute complete clean-room verification suite inside `out_dir`."""
    hygiene = audit_stage_hygiene(out_dir, include_paper=include_paper, ledger=ledger, allow_manifest=False)

    # 1. results/SHA256SUMS verification (under -B -O)
    hash_rc, hash_out, hash_err = _run_child(
        [sys.executable, "-B", "-O", str(out_dir / "scripts" / "hash_results.py"), "--verify"],
        cwd=out_dir,
    )
    hash_summary = _last_nonempty_line(hash_out)
    hash_ok = hash_rc == 0 and "SHA256SUMS VERIFIED:" in hash_out and "PASS" in hash_out
    ledger.check(
        hash_ok,
        "verify:results_sha256sums",
        f"rc={hash_rc}, out={hash_summary!r}, err={_last_nonempty_line(hash_err)!r}",
    )

    # 2. All zero-GPU offline verifiers under -O inside exported stage
    verifier_specs: list[tuple[str, list[str], str]] = [
        ("verify_curves_384_448", ["scripts/verify_curves_384_448.py"], "ALL PHASE-0.1 CHECKS PASSED"),
        ("verify_primality_certs", ["scripts/verify_primality_certs.py"], "ALL PRIMALITY & CM CERTIFICATES VERIFIED"),
        (
            "verify_kangaroo_keys",
            [
                "scripts/verify_kangaroo_keys.py",
                "results/phase2_kangaroo_rtx5090.json",
                "results/phase2_kangaroo_rtx5090_ext56.json",
                "results/phase3_kangaroo_maxq.json",
                "results/phase3_kangaroo_holdout64_maxq.json",
            ],
            "[KANGAROO VERIFIER] COMBINED 345/345 KEYS VERIFIED",
        ),
        (
            "verify_kangaroo_holdout_disjoint",
            [
                "scripts/verify_kangaroo_keys.py",
                "--profile", "holdout64_15",
                "results/phase3_kangaroo_holdout64_maxq.json",
                "--disjoint-from",
                "results/phase2_kangaroo_rtx5090.json",
                "results/phase2_kangaroo_rtx5090_ext56.json",
                "results/phase3_kangaroo_maxq.json",
            ],
            "[KANGAROO VERIFIER] DISJOINTNESS PASS: 0 overlap",
        ),
        (
            "verify_independent_thirdparty",
            ["scripts/verify_independent_thirdparty.py", "--require-holdout"],
            "[INDEPENDENT_THIRDPARTY_VERIFY] PASS:",
        ),
        ("security_bounds_model", ["scripts/security_bounds_model.py"], "SECURITY BOUNDS MODEL PASSED"),
        ("verify_prop1_4cycles", ["scripts/verify_prop1_4cycles.py"], "[VERIFY_PROP1_4CYCLES] PASS:"),
        ("verify_cycle_censoring", ["scripts/verify_cycle_censoring.py"], "[VERIFY_CYCLE_CENSORING] PASS:"),
        ("verify_escape_kick_reentry", ["scripts/verify_escape_kick_reentry.py"], "[VERIFY_ESCAPE_KICK_REENTRY] PASS:"),
        (
            "verify_paper_tables",
            ["scripts/verify_paper_tables.py", "--check-tex"] if include_paper else ["scripts/verify_paper_tables.py"],
            "[VERIFY_PAPER_TABLES] PASS:",
        ),
    ]
    verifiers_report: dict[str, Any] = {}
    for key, rel_cmd, expected_marker in verifier_specs:
        script_path = out_dir / rel_cmd[0]
        cmd = [sys.executable, "-B", "-O", str(script_path), *rel_cmd[1:]]
        rc, out, err = _run_child(cmd, cwd=out_dir)
        summary = _last_nonempty_line(out)
        ok = rc == 0 and expected_marker in out
        ledger.check(
            ok,
            f"verify:{key}",
            f"rc={rc}, out={summary!r}, err={_last_nonempty_line(err)!r}",
        )
        verifiers_report[key] = {
            "returncode": rc,
            "optimize_flag": "-O",
            "summary": summary,
            "verdict": "PASS" if ok else "FAIL",
        }

    # 3. Privacy gate before manifest write
    privacy_pre = run_privacy_check(out_dir, denylists, ledger, "verify:privacy_gate_pre_manifest")

    return {
        "executed": True,
        "python_optimize": True,
        "hygiene": hygiene,
        "results_sha256sums": {
            "returncode": hash_rc,
            "summary": hash_summary,
            "verdict": "PASS" if hash_ok else "FAIL",
        },
        "offline_verifiers": verifiers_report,
        "privacy_gate": privacy_pre,
    }


# ---------------------------------------------------------------------------
# Manifest Emission & Main Entrypoint
# ---------------------------------------------------------------------------


def write_manifest(
    out_dir: Path,
    include_paper: bool,
    inventory: list[dict[str, Any]],
    verification: dict[str, Any],
) -> Path:
    """Write deterministic LF-only `RELEASE_MANIFEST.json` with zero host paths."""
    total_bytes = sum(int(item["bytes"]) for item in inventory)
    manifest: dict[str, Any] = {
        "schema_version": "p384_public_release_manifest_v1",
        "repository": "p384-ed448-subwarp-rho",
        "include_paper": include_paper,
        "file_count": len(inventory),
        "total_bytes": total_bytes,
        "verification": verification,
        "files": inventory,
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    payload = json.dumps(manifest, indent=2) + "\n"
    manifest_path.write_text(payload, encoding="utf-8", newline="\n")
    if os.name == "posix":
        os.chmod(manifest_path, 0o644)
    return manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Clean-room public GitHub release packager & verifier for p384-ed448-subwarp-rho."
        )
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for clean-room export (MUST be outside source repository).",
    )
    ap.add_argument(
        "--include-paper",
        action="store_true",
        default=False,
        help="Also export paper/ LaTeX sources and publication figures (default: False).",
    )
    ap.add_argument(
        "--denylist",
        action="append",
        default=[],
        type=Path,
        help=(
            "Optional external denylist file stored outside repo; forwarded to "
            "scripts/check_privacy.py --require-denylist (repeatable)."
        ),
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Run full post-export hygiene, SHA256SUMS, -O verifier, and privacy suite inside --out-dir.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Replace an existing non-empty --out-dir cleanly before exporting.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    try:
        out_dir = validate_out_dir(args.out_dir, SOURCE_ROOT, force=args.force)
        denylists = validate_denylists(args.denylist, SOURCE_ROOT, out_dir)
        rel_files = collect_export_files(SOURCE_ROOT, include_paper=args.include_paper)
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    inventory = export_files(SOURCE_ROOT, out_dir, rel_files, force=args.force)
    total_bytes = sum(int(item["bytes"]) for item in inventory)
    print(
        f"[EXPORT] Exported {len(inventory)} files ({total_bytes:,} bytes, "
        f"include_paper={args.include_paper}) -> {out_dir}"
    )

    if not args.verify:
        verification: dict[str, Any] = {
            "executed": False,
            "verdict": "NOT_RUN",
            "denylist_enforced": bool(denylists),
        }
        manifest_path = write_manifest(out_dir, args.include_paper, inventory, verification)
        print(f"[MANIFEST] Wrote {manifest_path.name} (verification not requested; pass --verify).")
        return 0

    ledger = CheckLedger()
    verification = run_post_export_verification(
        out_dir=out_dir,
        include_paper=args.include_paper,
        denylists=denylists,
        ledger=ledger,
    )
    verification["checks_passed"] = ledger.passed
    verification["checks_failed"] = ledger.failed
    verification["checks_total"] = ledger.total
    verification["verdict"] = "PASS" if ledger.all_passed else "FAIL"

    manifest_path = write_manifest(out_dir, args.include_paper, inventory, verification)

    # Final post-manifest checks: ensure RELEASE_MANIFEST.json itself is LF-only,
    # zero __pycache__ leaked during subprocess runs, and privacy scan still passes!
    post_ledger = CheckLedger()
    raw_manifest = manifest_path.read_bytes()
    post_ledger.check(b"\r\n" not in raw_manifest, "post_manifest:lf_only", "CRLF found in RELEASE_MANIFEST.json")
    try:
        parsed_manifest = json.loads(raw_manifest.decode("utf-8"))
        post_ledger.check(
            isinstance(parsed_manifest, dict) and parsed_manifest.get("file_count") == len(inventory),
            "post_manifest:json_valid",
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        post_ledger.check(False, "post_manifest:json_valid", str(exc))

    pycache_after = [
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if "__pycache__" in p.relative_to(out_dir).parts or p.suffix.lower() in {".pyc", ".pyo"}
    ]
    post_ledger.check(len(pycache_after) == 0, "post_manifest:zero_pycache", f"found={pycache_after}")
    post_privacy = run_privacy_check(out_dir, denylists, post_ledger, "post_manifest:privacy_gate_including_manifest")

    all_ok = ledger.all_passed and post_ledger.all_passed
    all_failures = ledger.failures + post_ledger.failures

    for fail in all_failures:
        print(f"FAIL: {fail}", file=sys.stderr)

    status = "PASS" if all_ok else "FAIL"
    print(
        f"[VERIFY] {status}: pre_manifest={ledger.passed}/{ledger.total}, "
        f"post_manifest={post_ledger.passed}/{post_ledger.total}, "
        f"privacy={post_privacy['summary']!r}, optimize={sys.flags.optimize}"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
