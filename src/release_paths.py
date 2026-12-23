"""Static path resolution and release-aware integrity verification helpers.

This module provides configurable path resolution for the public
Staged-RGB-Adaptation release layout without altering any scientific logic
in ``src/core/`` or weakening historical SHA-256 provenance assertions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def get_repo_root(start: str | Path | None = None) -> Path:
    """Resolve the repository root via STAGED_RGB_REPO_ROOT or directory walk."""
    env_root = os.environ.get("STAGED_RGB_REPO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    cur = Path(start).resolve() if start else Path(__file__).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "src" / "core" / "modules.py").is_file():
            return candidate
    return Path.cwd().resolve()


def _load_paths_config(repo_root: Path) -> dict[str, Any]:
    cfg_env = os.environ.get("STAGED_RGB_PATHS_CONFIG")
    cfg_path = Path(cfg_env) if cfg_env else (repo_root / "configs" / "paths.json")
    if not cfg_path.is_file():
        cfg_path = repo_root / "configs" / "paths.example.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def _resolve_rel(repo_root: Path, raw: str | Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (repo_root / p).resolve()


def get_src_root(repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    src = Path(os.environ.get("STAGED_RGB_SRC_ROOT", root / "src")).resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src


def get_core_dir(repo_root: Path | None = None) -> Path:
    return get_src_root(repo_root) / "core"


def get_output_root(subdir: str | None = None, repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    cfg = _load_paths_config(root)
    raw = os.environ.get("STAGED_RGB_OUTPUT_ROOT", cfg.get("output_root", "outputs"))
    out = _resolve_rel(root, raw)
    return out / subdir if subdir else out


def get_exdark_root(repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    cfg = _load_paths_config(root)
    raw = os.environ.get(
        "STAGED_RGB_EXDARK_ROOT",
        cfg.get("datasets", {}).get("exdark_root", "data/exdark"),
    )
    return _resolve_rel(root, raw)


def get_bdd100k_root(repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    cfg = _load_paths_config(root)
    raw = os.environ.get(
        "STAGED_RGB_BDD100K_ROOT",
        cfg.get("datasets", {}).get("bdd100k_root", "data/bdd100k"),
    )
    return _resolve_rel(root, raw)


def get_pretrained_weight(name: str, repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    cfg = _load_paths_config(root)
    stem = Path(name).stem
    env_key = f"STAGED_RGB_WEIGHT_{stem.upper()}"
    if env_key in os.environ:
        return _resolve_rel(root, os.environ[env_key])
    weights_dir = os.environ.get("STAGED_RGB_WEIGHTS_DIR")
    if weights_dir:
        return _resolve_rel(root, weights_dir) / name
    configured = cfg.get("pretrained_weights", {}).get(stem)
    if configured:
        return _resolve_rel(root, configured)
    return (root / "weights" / name).resolve()


def resolve_checkpoint(run_id: str, filename: str = "best.pt", repo_root: Path | None = None) -> Path:
    """Resolve staged lightweight checkpoints or external parent checkpoints."""
    root = repo_root or get_repo_root()
    staged = root / "checkpoints" / "module_only" / f"{run_id}_{filename}"
    if staged.is_file():
        return staged
    cfg = _load_paths_config(root)
    ext_raw = os.environ.get(
        "STAGED_RGB_EXTERNAL_CHECKPOINTS_ROOT",
        cfg.get("external_checkpoints_root", "external_artifacts/checkpoints"),
    )
    ext_root = _resolve_rel(root, ext_raw)
    for candidate in (
        ext_root / run_id / filename,
        ext_root / f"{run_id}_{filename}",
    ):
        if candidate.is_file():
            return candidate
    return ext_root / run_id / filename


def resolve_bdd100k_manifest_dir(repo_root: Path | None = None) -> Path:
    root = repo_root or get_repo_root()
    env_dir = os.environ.get("STAGED_RGB_BDD100K_MANIFEST_DIR")
    if env_dir:
        return _resolve_rel(root, env_dir)
    return (root / "manifests" / "T15_BDD100K_Night_Manifest_S42_R001").resolve()


def find_run_folders(run_id: str, repo_root: Path | None = None) -> list[Path]:
    """Locate run directories across both results/ and manifests/."""
    root = repo_root or get_repo_root()
    matches: list[Path] = []
    for base_name in ("results", "manifests"):
        base = root / base_name
        if not base.is_dir():
            continue
        for p in base.rglob(run_id):
            if p.is_dir() and p not in matches:
                matches.append(p)
    return matches


def resolve_run_file(run_id: str, filename: str, repo_root: Path | None = None) -> Path:
    """Resolve a run artifact across results/ and manifests/ preserving run IDs."""
    root = repo_root or get_repo_root()
    candidates = [folder / filename for folder in find_run_folders(run_id, root) if (folder / filename).is_file()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Prefer results/ over manifests/ if identical filename appears in both
        in_results = [c for c in candidates if "results" in c.parts]
        if len(in_results) == 1:
            return in_results[0]
        raise RuntimeError(f"Ambiguous artifact {run_id}/{filename}: {candidates}")
    raise FileNotFoundError(f"Run artifact not found across results/ or manifests/: {run_id}/{filename}")


def load_release_provenance(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    root = repo_root or get_repo_root()
    prov_file = root / "docs" / "RELEASE_PROVENANCE.json"
    if not prov_file.is_file():
        raise FileNotFoundError(f"Missing release provenance index: {prov_file}")
    return json.loads(prov_file.read_text(encoding="utf-8"))


def verify_release_artifact(
    key: str,
    run_id: str,
    name: str,
    file_path: Path,
    data: bytes,
    expected_original: dict[str, dict[str, str]],
    provenance: dict[str, dict[str, Any]] | None = None,
    repo_root: Path | None = None,
) -> str:
    """Release-aware integrity check preserving original EXPECTED provenance.

    1. Verifies file size against artifact_manifest.json for unmodified artifacts,
       or validates Step 3.1 authorized sanitization via docs/RELEASE_PROVENANCE.json.
    2. Never weakens scientific assertions or auto-accepts unrecorded hashes.
    """
    root = repo_root or get_repo_root()
    actual = hashlib.sha256(data).hexdigest()

    # Locate artifact_manifest.json for the run
    manifest_path = resolve_run_file(run_id, "artifact_manifest.json", root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    assert name in manifest, (key, name, "missing from artifact_manifest.json")

    rel_posix = file_path.resolve().relative_to(root.resolve()).as_posix()
    prov_map = provenance if provenance is not None else load_release_provenance(root)
    prov_entry = prov_map.get(rel_posix)

    expected_orig = expected_original.get(key, {}).get(name)

    # Case A: Unmodified artifact — must match BOTH artifact_manifest.json and EXPECTED
    if not prov_entry or not prov_entry.get("modified_in_sanitization"):
        assert actual == manifest[name]["sha256"] and len(data) == manifest[name]["bytes"], (
            key,
            name,
            "artifact manifest mismatch",
        )
        if expected_orig is not None:
            assert actual == expected_orig, (key, name, "original archive fingerprint mismatch")
        return actual

    # Case B: Authorized Step 3.1 sanitized metadata/config artifact
    # 1) Validate original-to-release mapping against historical EXPECTED and manifest
    if expected_orig is not None:
        assert prov_entry["original_sha256"] == expected_orig, (
            key,
            name,
            "provenance original_sha256 does not match historical EXPECTED",
        )
    assert prov_entry["original_sha256"] == manifest[name]["sha256"], (
        key,
        name,
        "provenance original_sha256 does not match artifact_manifest.json",
    )
    # 2) Verify current file against independently recorded sanitized release SHA-256
    assert actual == prov_entry["sanitized_sha256"], (
        key,
        name,
        "sanitized release SHA-256 mismatch",
    )
    return actual
