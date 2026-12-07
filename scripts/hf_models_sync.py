"""Hugging Face Hub sync helper for large production weights in `models/`.

Lightweight JSON weights (`l5_macro_vocab.json`, `l4a_polar_reranker.json`,
`l4c_pathway_reranker.json`, `l4c_dual_track_reranker.json`) and `manifest_hf.json`
are tracked directly in Git, while >40 MB binary checkpoints/ONNX graphs are
managed via Hugging Face Hub.

Usage:
  python scripts/hf_models_sync.py manifest
  python scripts/hf_models_sync.py upload --repo-id <owner/orgchem-mech-weights> [--private]
  python scripts/hf_models_sync.py download --repo-id <owner/orgchem-mech-weights>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest_hf.json"

LARGE_PRODUCTION_MODELS = [
    "l5_macro_transformer_149m.pt",
    "l4b_v4_explicit_h.onnx",
    "l4b_v6_graph_transformer.onnx",
    "l4b_bond_flow_gnn.onnx",
    "l6_chem_jev_lite.pt",
]

LARGE_PRODUCTION_DIRS = [
    "qwen3_4b_cond_lora",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _iter_target_relpaths(include_extra: list[str]) -> list[str]:
    relpaths: list[str] = []
    seen: set[str] = set()

    def _add(rel: str) -> None:
        norm = rel.replace("\\", "/")
        if norm and norm not in seen:
            seen.add(norm)
            relpaths.append(norm)

    for fname in LARGE_PRODUCTION_MODELS:
        _add(fname)
    for dname in LARGE_PRODUCTION_DIRS:
        dpath = MODELS_DIR / dname
        if dpath.is_dir():
            for child in sorted(dpath.rglob("*")):
                if child.is_file():
                    _add(child.relative_to(MODELS_DIR).as_posix())
    for name in include_extra:
        p = MODELS_DIR / name
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    _add(child.relative_to(MODELS_DIR).as_posix())
        else:
            _add(name)
    return relpaths


def cmd_manifest(include_extra: list[str]) -> None:
    targets = _iter_target_relpaths(include_extra)

    entries: list[dict[str, Any]] = []
    for fname in targets:
        p = MODELS_DIR / fname
        if not p.exists():
            print(f"[SKIP] Missing weight file: {p}")
            continue
        sz = p.stat().st_size
        digest = _sha256_file(p)
        entries.append(
            {
                "filename": fname,
                "size_bytes": sz,
                "size_mb": round(sz / (1024.0 * 1024.0), 2),
                "sha256": digest,
            }
        )
        print(f"  {fname}: {sz / (1024.0 * 1024.0):.2f} MB | sha256={digest[:16]}...")

    payload = {
        "schema": "orgchem_mech.hf_manifest.v1",
        "generated_at_unix": int(time.time()),
        "files": entries,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote manifest ({len(entries)} files) -> {MANIFEST_PATH}")


def _require_hf_hub():
    try:
        import huggingface_hub  # type: ignore[import-not-found]

        return huggingface_hub
    except ImportError:
        print(
            "ERROR: `huggingface_hub` is not installed in the active environment.\n"
            "Install it first:\n"
            "  uv pip install huggingface_hub\n"
            "Then export your Hugging Face write token:\n"
            "  $env:HF_TOKEN = 'hf_...'\n"
            "And re-run this script.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def cmd_upload(repo_id: str, *, private: bool, revision: str) -> None:
    hf = _require_hf_hub()
    if not MANIFEST_PATH.exists():
        cmd_manifest([])
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN") or None
    api = hf.HfApi(token=token)
    try:
        who = api.whoami()
        print(f"Authenticated to Hugging Face as: {who.get('name', '<unknown>')}")
    except Exception as exc:
        print(
            f"ERROR: Not authenticated to Hugging Face ({exc}).\n"
            "Set $env:HF_TOKEN = 'hf_...' or run `hf auth login` before uploading.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    for item in manifest.get("files", []):
        fname = item["filename"]
        src = MODELS_DIR / fname
        if not src.exists():
            print(f"[WARN] Missing local file {src}, skipping upload.")
            continue
        print(f"Uploading {fname} ({item.get('size_mb')} MB) -> {repo_id}@{revision} ...")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
        )
    print(f"Uploading manifest_hf.json -> {repo_id}@{revision} ...")
    api.upload_file(
        path_or_fileobj=str(MANIFEST_PATH),
        path_in_repo="manifest_hf.json",
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
    )
    print("Upload complete.")


def cmd_download(repo_id: str, *, revision: str) -> None:
    hf = _require_hf_hub()
    if not MANIFEST_PATH.exists():
        print(f"Manifest not found locally, downloading manifest_hf.json from {repo_id}...")
        dl = hf.hf_hub_download(
            repo_id=repo_id,
            filename="manifest_hf.json",
            repo_type="model",
            revision=revision,
        )
        MANIFEST_PATH.write_bytes(Path(dl).read_bytes())

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN") or None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for item in manifest.get("files", []):
        fname = item["filename"]
        expected_sha = item["sha256"]
        dst = MODELS_DIR / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and _sha256_file(dst) == expected_sha:
            print(f"[OK] {fname} already up-to-date (sha256 match).")
            continue
        print(f"Downloading {fname} ({item.get('size_mb')} MB) from {repo_id}@{revision} ...")
        cached = hf.hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            revision=revision,
            token=token,
        )
        dst.write_bytes(Path(cached).read_bytes())
        actual_sha = _sha256_file(dst)
        if actual_sha != expected_sha:
            raise SystemExit(
                f"SHA256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        print(f"[VERIFIED] {fname} -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync large orgchem-mech model weights with Hugging Face Hub.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("manifest", help="Generate models/manifest_hf.json from local production weights.")
    p_man.add_argument("--include-extra", nargs="*", default=[], help="Extra filenames inside models/ to track.")

    p_up = sub.add_parser("upload", help="Upload large weights in manifest_hf.json to Hugging Face Hub.")
    p_up.add_argument("--repo-id", required=True, help="Target HF model repo id, e.g. username/orgchem-mech-weights")
    p_up.add_argument("--private", action="store_true", help="Create repo as private if it does not yet exist.")
    p_up.add_argument("--revision", default="main")

    p_dn = sub.add_parser("download", help="Download large weights from Hugging Face Hub and verify SHA256.")
    p_dn.add_argument("--repo-id", required=True, help="Source HF model repo id")
    p_dn.add_argument("--revision", default="main")

    args = ap.parse_args()
    if args.cmd == "manifest":
        cmd_manifest(args.include_extra)
    elif args.cmd == "upload":
        cmd_upload(args.repo_id, private=args.private, revision=args.revision)
    elif args.cmd == "download":
        cmd_download(args.repo_id, revision=args.revision)


if __name__ == "__main__":
    main()
