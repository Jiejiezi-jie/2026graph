"""Export a Medical runtime bundle from a local Git ref, without checkout or API calls."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tarfile


# Current layout (post 2026-09 restructure) first, pre-restructure paths second,
# so bundles can still be exported from historical commits.
INDEX_PREFIXES = ("result/api/indexes/", "results_api/indexes/")
ROUTER_PATH_CANDIDATES = (
    "result/api/p1/analysis/router.joblib",
    "results_api/p1/analysis/router.joblib",
)
ADAPTER_SOURCES = (
    "src/backend/common/base.py",
    "src/backend/common/model_client.py",
    "src/backend/vector/vector_backend.py",
    "src/backend/lightRAG/lightrag_backend.py",
    "src/backend/pathRAG/pathrag_backend.py",
)
LEGACY_ADAPTER_PREFIX = "src/official_backends/"


def export_bundle(repo: Path, ref: str, output: Path):
    repo, output = repo.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing Medical bundle: {output}")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    commit = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    names = git("ls-tree", "-r", "--name-only", commit).decode().splitlines()
    selected = {}
    for name in names:
        index_prefix = next((p for p in INDEX_PREFIXES if name.startswith(p)), None)
        if index_prefix:
            selected[name] = "indexes/" + name.removeprefix(index_prefix)
        elif name in ADAPTER_SOURCES and name.endswith(".py"):
            selected[name] = "vendor/official_backends/" + name.rsplit("/", 1)[-1]
        elif name.startswith(LEGACY_ADAPTER_PREFIX) and name.endswith(".py"):
            selected[name] = "vendor/official_backends/" + name.rsplit("/", 1)[-1]
        elif name in ROUTER_PATH_CANDIDATES:
            selected[name] = "router.joblib"
        elif name.upper() in {"LICENSE", "LICENSE.MD", "LICENSE.TXT", "NOTICE"}:
            selected[name] = "vendor/" + name
    if not any(n.startswith("indexes/") for n in selected.values()) or "router.joblib" not in selected.values():
        raise ValueError("This revision does not include Medical indexes and the trained router.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Build in a sibling temp directory. A failed export never leaves a launchable partial bundle.
    with tempfile.TemporaryDirectory(prefix="medical-import-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        archive = Path(temporary) / "snapshot.tar"
        subprocess.run(["git", "-C", str(repo), "archive", "-o", str(archive), commit, *selected], check=True)
        files = {}
        with tarfile.open(archive) as source:
            for member in source:
                if member.name not in selected:
                    continue
                relative = selected[member.name]
                target = staging / relative
                if not member.isfile() or not target.resolve().is_relative_to(staging.resolve()):
                    raise ValueError("Unexpected archive entry")
                payload = source.extractfile(member).read()
                if payload.startswith(b"version https://git-lfs.github.com/spec/"):
                    raise ValueError(f"Git LFS pointer instead of actual asset: {member.name}")
                if member.name in ADAPTER_SOURCES:
                    # The runtime bundle keeps a flat package, unlike the repository layout.
                    # Hash the emitted bytes below; historical adapters remain untouched.
                    payload = re.sub(
                        rb"(?m)^from \.\.common\.(base|model_client)([ \t]+import[ \t])",
                        rb"from .\1\2", payload,
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                files[relative] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        initializer = "vendor/official_backends/__init__.py"
        if initializer not in files:
            payload = b'"""Exported Medical runtime adapters."""\n'
            target = staging / initializer
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            files[initializer] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        manifest = {
            "schema_version": 1, "source_commit": commit,
            "source_repository": "https://github.com/Jiejiezi-jie/2026graph",
            "source_ref": ref, "corpus_name": "Medical", "embedding_max_length": 2048,
            "files": files,
        }
        (staging / "bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--legacy-router", action="store_true", help="保留旧 TF-IDF 选择头，仅用于旧提交")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/medical")
    args = parser.parse_args()
    manifest = export_bundle(args.repo, args.ref, args.output)
    if not args.legacy_router:
        from install_medical_router import install_router
        install_router(args.repo, args.ref, args.output)
    print(f"Exported {len(manifest['files'])} files at commit {manifest['source_commit']}")
    print(f"Medical bundle: {args.output.resolve()}")
    print("Next: run src/backend/scripts/serve_web.py --medical-bundle PATH --check")


if __name__ == "__main__":
    main()
