#!/usr/bin/env python3
"""Zero-leak double-blind privacy scanner for `p384-ed448-subwarp-rho`.

Scans the entire working tree (including this script itself — zero self-exclusion),
repository paths/filenames, and git history for privacy or double-blind leaks.

Design principles:
  1. ZERO hardcoded private literals (no usernames, hostnames, LAN IPs, local paths,
     or unpublished project identifiers).
  2. Default scan enforces structural regex rules:
       - RFC 1918 private IPv4 ranges (10/8, 172.16/12, 192.168/16)
       - Absolute Windows user profile paths and secondary local drive prefixes
       - Absolute Linux / macOS user home paths
       - Private SSH key filenames, SSH config directories, and non-anonymized
         SSH / SCP / rsync user-at-host or identity-flag commands
       - Private internal domains (.lan, .localdomain, .home.arpa, .internal, etc.)
       - Suspicious private-key / credential filenames (and strict hygiene under
         `--strict-filenames`)
  3. Author-supplied private denylist terms can be provided externally via:
       - CLI:  --extra-terms-file <path>  (repeatable)
       - Env:  P384_PRIVACY_DENYLIST      (path to file OR comma/newline list)
       - File: .privacy_denylist.local    (optional, gitignored, never tracked)

Exits 0 if `private_refs == 0`, otherwise exits 1.

Usage:
    python scripts/check_privacy.py
    python scripts/check_privacy.py --strict-filenames
    python scripts/check_privacy.py --strict-filenames --deep-git
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DENYLIST_FILENAME = ".privacy_denylist.local"
ENV_DENYLIST_VAR = "P384_PRIVACY_DENYLIST"

# Generic structural rules written so scanning this script produces 0 hits.
GLOBAL_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    (
        "rfc1918_private_ip",
        re.compile(
            r"(?<![\d.])(?:"
            r"10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|192\.168\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r")(?![\d.])"
        ),
    ),
    (
        "windows_users_bs",
        re.compile(r"(?<![A-Za-z])[A-Za-z]:\\{1,2}Users\\{1,2}[^\\\s\"'`<>|]+", re.IGNORECASE),
    ),
    (
        "windows_users_fs",
        re.compile(r"(?<![A-Za-z])[A-Za-z]:/Users/[^/\s\"'`<>|]+", re.IGNORECASE),
    ),
    (
        "linux_home_user",
        re.compile(r"(?<![A-Za-z0-9._-])/home/[a-z_][a-z0-9_-]*(?:/|\b)"),
    ),
    (
        "macos_users_home",
        re.compile(r"(?<![A-Za-z0-9._-])/Users/[A-Za-z0-9._-]+(?:/|\b)"),
    ),
    (
        "local_drive_bs",
        re.compile(r"(?<![A-Za-z])[d-zD-Z]:\\(?![$(])"),
    ),
    (
        "local_drive_fs",
        re.compile(r"(?<![A-Za-z])[d-zD-Z]:/[A-Za-z0-9_.-]+"),
    ),
    (
        "ssh_default_key",
        re.compile(r"\b[i]d_(?:rsa|dsa|ecdsa|ed25519)(?:\.pub)?\b", re.IGNORECASE),
    ),
    (
        "ssh_named_key",
        re.compile(
            r"\b(?:[A-Za-z0-9._-]+[_](?:ed25519|[i]d_rsa)[A-Za-z0-9._-]*|ed25519[_][A-Za-z0-9._-]+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ssh_config_dir",
        re.compile(
            r"(?:~|\$HOME|%USERPROFILE%|[/\\]root|[/\\]home[/\\][^/\s]+|[/\\]Users[/\\][^/\\\s]+)"
            r"[/\\][.]ssh(?:[/\\]|\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "ssh_identity_cmd",
        re.compile(r"\b[s]sh\s+(?:-[A-Za-z0-9]+(?:\s+[^-\s]\S*)?\s+)*-i\s+\S+", re.IGNORECASE),
    ),
    (
        "ssh_user_host_cmd",
        re.compile(r"\b[s]sh\s+(?:-[A-Za-z0-9]+(?:\s+[^-\s@]\S*)?\s+)*[A-Za-z0-9._-]+@[A-Za-z0-9._-]+"),
    ),
    (
        "scp_cmd",
        re.compile(
            r"\b[s]cp\s+(?:-[A-Za-z0-9]+(?:\s+[^-\s@]\S*)?\s+)*"
            r"(?:-i\s+\S+|(?:[^\s@]+\s+){0,4}[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:)"
        ),
    ),
    (
        "rsync_user_host_cmd",
        re.compile(
            r"\b[r]sync\s+(?:-[A-Za-z0-9-]+(?:=\S+|\s+[^-\s@]\S*)?\s+)*"
            r"(?:[^\s@]+\s+){0,3}[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:"
        ),
    ),
]

_INTERNAL_DOMAIN_REGEX = (
    r"(?<!\.)\b[a-z0-9][a-z0-9_-]*\.(?:lan|localdomain|home\.arpa|internal|intranet|corp)\b"
)

FORBIDDEN_FILENAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "filename_private_key_ext",
        re.compile(r"(?:^|/)(?:[^/]+\.(?:pem|key|ppk|p12|pfx|kdbx|ovpn)|authorized_keys|known_hosts)$", re.IGNORECASE),
    ),
    (
        "filename_env_secret",
        re.compile(r"(?:^|/)\.env(?:\.[^/]+)?$", re.IGNORECASE),
    ),
]

STRICT_FILENAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "strict_filename_suspicious_token",
        re.compile(
            r"(?:^|[/_.-])(?:secret|secrets|passwd|password|credential|credentials|"
            r"private_key|ssh|vpn|intranet|personal|desktop|internal)(?:$|[/_.-])",
            re.IGNORECASE,
        ),
    ),
    (
        "strict_filename_backup_artifact",
        re.compile(r"(?:\.(?:bak|orig|swp|swo)|~)$", re.IGNORECASE),
    ),
    (
        "strict_filename_unusual_chars",
        re.compile(r"[\s@]|[^\x20-\x7E]"),
    ),
]

_RUNNER_SCRIPT_RE = re.compile(r"(?:^|/)run_([a-z0-9-]+)_", re.IGNORECASE)
_GENERIC_RUNNER_TARGETS = {
    "gpu", "cpu", "all", "ncu", "nsys", "bench", "test", "tests", "solver",
    "phase0", "phase1", "phase2", "phase3", "phase4", "phase5",
    "gate1", "gate2", "power", "repro", "audit", "burnin", "sweep",
    "verify", "ci", "docker", "workstation", "laptop", "blackwell",
    "ada", "ampere", "cuda", "local", "p384", "ed448", "bls12",
}

TEXT_SKIP_DIRS = {".git", "__pycache__", "build", "out", ".pytest_cache", ".venv", "venv"}


def _compile_denylist_entry(raw_entry: str, idx: int) -> tuple[str, re.Pattern[str]] | None:
    entry = raw_entry.strip()
    if not entry or entry.startswith("#"):
        return None
    if entry.startswith("regex:"):
        expr = entry[len("regex:"):].strip()
        return (f"denylist_regex#{idx}", re.compile(expr, re.IGNORECASE)) if expr else None
    if entry.startswith("word:"):
        term = entry[len("word:"):].strip()
        if not term:
            return None
        return (
            f"denylist_word#{idx}",
            re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE),
        )
    term = entry[len("substr:"):].strip() if entry.startswith("substr:") else entry
    return (f"denylist_term#{idx}", re.compile(re.escape(term), re.IGNORECASE)) if term else None


_PATHLIKE_EXTS = {
    ".txt", ".list", ".lst", ".cfg", ".conf", ".local", ".deny", ".denylist", ".env", ".json", ".yaml", ".yml",
}


def _looks_like_path(raw: str) -> bool:
    """Return True if an unprefixed env value is plausibly a filesystem path rather than inline terms."""
    if any(sep in raw for sep in (",", ";", "\n", "\r")):
        return False
    if raw.startswith(("~", "./", "../", ".\\", "..\\", "/", "\\")):
        return True
    if "/" in raw or "\\" in raw:
        return True
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        return True
    suffix = Path(raw).suffix.lower()
    if suffix in _PATHLIKE_EXTS:
        return True
    return False


def load_extra_patterns(
    root: Path,
    extra_terms_files: Iterable[Path] = (),
    env_value: str | None = None,
    load_local_file: bool = True,
) -> tuple[list[tuple[str, re.Pattern[str]]], list[str]]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    sources: list[str] = []
    seen_raw: set[str] = set()
    idx = 0

    def _ingest_lines(lines: Iterable[str], source_label: str) -> None:
        nonlocal idx
        added = 0
        for raw in lines:
            cleaned = raw.strip()
            if not cleaned or cleaned.startswith("#") or cleaned in seen_raw:
                continue
            seen_raw.add(cleaned)
            idx += 1
            compiled = _compile_denylist_entry(cleaned, idx)
            if compiled is not None:
                patterns.append(compiled)
                added += 1
        if added > 0:
            sources.append(f"{source_label} ({added} term(s))")

    for p in extra_terms_files:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Extra terms file not found: {path}")
        _ingest_lines(path.read_text(encoding="utf-8").splitlines(), f"cli:{path.name}")

    env_raw = (os.environ.get(ENV_DENYLIST_VAR, "") if env_value is None else env_value).strip()
    if env_raw:
        if env_raw.startswith("file:"):
            env_path = Path(env_raw[len("file:"):].strip()).expanduser()
            if not env_path.is_file():
                raise FileNotFoundError(f"{ENV_DENYLIST_VAR} file not found: {env_path}")
            _ingest_lines(env_path.read_text(encoding="utf-8").splitlines(), f"env-file:{env_path.name}")
        elif env_raw.startswith("terms:"):
            inline_raw = env_raw[len("terms:"):].strip()
            _ingest_lines(re.split(r"[,;\r\n]+", inline_raw), f"env:{ENV_DENYLIST_VAR}")
        else:
            env_path = Path(env_raw).expanduser()
            if env_path.is_file():
                _ingest_lines(env_path.read_text(encoding="utf-8").splitlines(), f"env-file:{env_path.name}")
            elif env_path.is_dir():
                raise FileNotFoundError(f"{ENV_DENYLIST_VAR} points to a directory, not a file: {env_path}")
            elif _looks_like_path(env_raw):
                raise FileNotFoundError(
                    f"{ENV_DENYLIST_VAR} looks like a file path that does not exist: {env_raw} "
                    f"(prefix with 'terms:' if you intentionally meant a literal token)"
                )
            else:
                _ingest_lines(re.split(r"[,;\r\n]+", env_raw), f"env:{ENV_DENYLIST_VAR}")

    if load_local_file:
        local_path = root / LOCAL_DENYLIST_FILENAME
        if local_path.is_file():
            _ingest_lines(local_path.read_text(encoding="utf-8").splitlines(), f"local:{LOCAL_DENYLIST_FILENAME}")

    return patterns, sources


def _build_hostname_pattern(extra_patterns: list[tuple[str, re.Pattern[str]]]) -> re.Pattern[str]:
    parts = [_INTERNAL_DOMAIN_REGEX] + [f"(?:{pat.pattern})" for _, pat in extra_patterns]
    return re.compile("|".join(parts), re.IGNORECASE)


try:
    _IMPORT_EXTRA_PATTERNS, _ = load_extra_patterns(ROOT)
except FileNotFoundError:
    _IMPORT_EXTRA_PATTERNS = []
HOSTNAME_PATTERN: re.Pattern[str] = _build_hostname_pattern(_IMPORT_EXTRA_PATTERNS)


def check_filename(
    rel_posix: str,
    content_patterns: list[tuple[str, re.Pattern[str]]],
    strict_filenames: bool = False,
) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if rel_posix == LOCAL_DENYLIST_FILENAME:
        return hits

    for label, pat in FORBIDDEN_FILENAME_PATTERNS:
        if pat.search(rel_posix):
            hits.append((rel_posix, label))

    for label, pat in content_patterns:
        if pat.search(rel_posix):
            hits.append((rel_posix, f"filename:{label}"))

    if strict_filenames:
        for label, pat in STRICT_FILENAME_PATTERNS:
            if pat.search(rel_posix):
                hits.append((rel_posix, label))
        m_runner = _RUNNER_SCRIPT_RE.search(rel_posix)
        if m_runner and m_runner.group(1).lower() not in _GENERIC_RUNNER_TARGETS:
            hits.append((rel_posix, "strict_filename_runner_target"))

    return hits


def scan_working_tree(
    root: Path = ROOT,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    strict_filenames: bool = False,
) -> tuple[list[tuple[str, int, str, str]], int, bool]:
    extra = extra_patterns or []
    all_patterns = list(GLOBAL_FORBIDDEN) + list(extra)
    internal_domain_pat = re.compile(_INTERNAL_DOMAIN_REGEX, re.IGNORECASE)

    hits: list[tuple[str, int, str, str]] = []
    scanned_files = 0
    self_scanned = False
    self_resolved = Path(__file__).resolve()

    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in TEXT_SKIP_DIRS for part in rel_parts):
            continue
        rel = path.relative_to(root).as_posix()
        if rel == LOCAL_DENYLIST_FILENAME:
            continue

        for f_rel, f_label in check_filename(rel, all_patterns, strict_filenames=strict_filenames):
            hits.append((f_rel, 0, f_label, f"<path:{f_rel}>"))

        if not path.is_file():
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        scanned_files += 1
        if path.resolve() == self_resolved:
            self_scanned = True

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in all_patterns:
                if pat.search(line):
                    hits.append((rel, lineno, label, line.strip()[:120]))
            if internal_domain_pat.search(line):
                hits.append((rel, lineno, "internal_domain", line.strip()[:120]))

    return hits, scanned_files, self_scanned


def _has_git_commits(root: Path) -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def scan_git_history(
    root: Path = ROOT,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    strict_filenames: bool = False,
    scan_blobs: bool = False,
) -> list[tuple[str, str]]:
    if not (root / ".git").exists():
        return []

    extra = extra_patterns or []
    all_patterns = list(GLOBAL_FORBIDDEN) + list(extra)
    internal_domain_pat = re.compile(_INTERNAL_DOMAIN_REGEX, re.IGNORECASE)
    hits: list[tuple[str, str]] = []

    try:
        tracked_local = subprocess.check_output(
            ["git", "ls-files", "--", LOCAL_DENYLIST_FILENAME],
            cwd=root,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        if tracked_local:
            hits.append((LOCAL_DENYLIST_FILENAME, "git_tracked_denylist"))

        if not _has_git_commits(root):
            return hits

        log_out = subprocess.check_output(
            ["git", "log", "--all", "--format=%H %an %ae %cn %ce %s %b"],
            cwd=root,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for label, pat in all_patterns:
            if pat.search(log_out):
                hits.append(("git-commit-log", label))
        if internal_domain_pat.search(log_out):
            hits.append(("git-commit-log", "internal_domain"))

        files_out = subprocess.check_output(
            ["git", "log", "--all", "--name-only", "--pretty=format:"],
            cwd=root,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        seen_hist_paths: set[str] = set()
        for raw_path in files_out.splitlines():
            rel = raw_path.strip().replace("\\", "/")
            if not rel or rel in seen_hist_paths:
                continue
            seen_hist_paths.add(rel)
            if rel == LOCAL_DENYLIST_FILENAME:
                hits.append((f"git-history-path:{rel}", "git_historical_denylist"))
                continue
            for f_rel, f_label in check_filename(rel, all_patterns, strict_filenames=strict_filenames):
                hits.append((f"git-history-path:{f_rel}", f_label))

        if scan_blobs:
            rev_out = subprocess.check_output(
                ["git", "rev-list", "--objects", "--all"],
                cwd=root,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            oid_to_path: dict[str, str] = {}
            for row in rev_out.splitlines():
                parts = row.split(" ", 1)
                if len(parts) == 2 and parts[1].strip() and parts[0] not in oid_to_path:
                    oid_to_path[parts[0]] = parts[1].strip()

            if oid_to_path:
                batch_input = ("\n".join(oid_to_path.keys()) + "\n").encode("ascii")
                proc = subprocess.run(
                    ["git", "cat-file", "--batch"],
                    cwd=root,
                    input=batch_input,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                buf = proc.stdout
                pos = 0
                buf_len = len(buf)
                while pos < buf_len:
                    nl = buf.find(b"\n", pos)
                    if nl == -1:
                        break
                    header = buf[pos:nl].decode("ascii", errors="replace").split()
                    pos = nl + 1
                    if len(header) < 3 or header[1] == "missing":
                        continue
                    oid, obj_type, size = header[0], header[1], int(header[2])
                    raw_obj = buf[pos : pos + size]
                    pos += size + 1
                    if obj_type != "blob":
                        continue
                    try:
                        blob_text = raw_obj.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    obj_path = oid_to_path.get(oid, "<unknown>")
                    for label, pat in all_patterns:
                        if pat.search(blob_text):
                            hits.append((f"git-blob:{oid[:8]}:{obj_path}", label))
                    if internal_domain_pat.search(blob_text):
                        hits.append((f"git-blob:{oid[:8]}:{obj_path}", "internal_domain"))
    except Exception as exc:
        hits.append(("git-history-error", f"git_scan_failed:{type(exc).__name__}"))

    return hits


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-leak double-blind privacy scanner for working tree, filenames, and git history."
    )
    ap.add_argument("--root", type=Path, default=ROOT, help="Directory to scan (default: repo root).")
    ap.add_argument(
        "--extra-terms-file",
        action="append",
        default=[],
        type=Path,
        help="External plain-text denylist file (repeatable; store outside repo).",
    )
    ap.add_argument("--skip-git-history", action="store_true", help="Skip git commit/path/blob checks.")
    ap.add_argument(
        "--strict-filenames",
        action="store_true",
        help="Enable strict double-blind filename hygiene checks.",
    )
    ap.add_argument(
        "--deep-git",
        "--scan-git-blobs",
        dest="scan_git_blobs",
        action="store_true",
        help="Scan every unique text blob across reachable git history.",
    )
    ap.add_argument(
        "--no-local-denylist",
        action="store_true",
        help=f"Do not auto-load {LOCAL_DENYLIST_FILENAME} if present.",
    )
    ap.add_argument(
        "--require-denylist",
        action="store_true",
        help=(
            "Fail closed (exit 2) if no external private denylist terms were loaded "
            "(mandatory for final double-blind / public release sign-off)."
        ),
    )
    ap.add_argument("--verbose", action="store_true", help="Print scan coverage summary to stderr.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    target_root = args.root.resolve()

    try:
        extra_patterns, denylist_sources = load_extra_patterns(
            root=target_root,
            extra_terms_files=args.extra_terms_file,
            load_local_file=not args.no_local_denylist,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.require_denylist and len(extra_patterns) == 0:
        print(
            f"ERROR: --require-denylist set, but 0 external denylist terms were loaded "
            f"(provide --extra-terms-file, {ENV_DENYLIST_VAR}, or {LOCAL_DENYLIST_FILENAME}).",
            file=sys.stderr,
        )
        return 2

    wt_hits, scanned_files, self_scanned = scan_working_tree(
        root=target_root,
        extra_patterns=extra_patterns,
        strict_filenames=args.strict_filenames,
    )
    git_hits: list[tuple[str, str]] = []
    if not args.skip_git_history:
        git_hits = scan_git_history(
            root=target_root,
            extra_patterns=extra_patterns,
            strict_filenames=args.strict_filenames,
            scan_blobs=args.scan_git_blobs,
        )

    total = len(wt_hits) + len(git_hits)
    for rel, lineno, label, snippet in wt_hits:
        loc = f"{rel}:{lineno}" if lineno > 0 else rel
        print(f"PRIVATE_REF [{label}] {loc}: {snippet}", file=sys.stderr)
    for loc, label in git_hits:
        print(f"PRIVATE_REF [{label}] {loc}", file=sys.stderr)

    denylist_loaded = len(extra_patterns) > 0
    if args.verbose:
        src_desc = ", ".join(denylist_sources) if denylist_sources else "none (structural rules only)"
        print(
            f"[check_privacy] root={target_root} scanned_files={scanned_files} "
            f"self_scanned={self_scanned} structural_rules={len(GLOBAL_FORBIDDEN)} "
            f"extra_terms={len(extra_patterns)} denylist_loaded={denylist_loaded} sources={src_desc} "
            f"strict_filenames={args.strict_filenames} git_history={not args.skip_git_history} "
            f"deep_git={args.scan_git_blobs}",
            file=sys.stderr,
        )

    scope_label = "full_denylist+structural" if denylist_loaded else "structural_only (extra_terms=0)"
    print(f"private_refs = {total}  [scope: {scope_label}]")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
