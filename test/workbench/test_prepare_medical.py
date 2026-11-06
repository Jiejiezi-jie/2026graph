import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "src/backend/scripts/prepare_medical.py"

CURRENT_FILES = [
    "src/backend/__init__.py",
    "src/backend/common/base.py",
    "src/backend/common/model_client.py",
    "src/backend/vector/vector_backend.py",
    "result/api/indexes/vector/index.json",
    "result/api/p1/analysis/router.joblib",
    "configs/official_api.json",
]
# Pre-restructure names, so bundles can still be exported from historical commits.
LEGACY_FILES = [
    "src/official_backends/__init__.py",
    "src/official_backends/model_client.py",
    "results_api/indexes/vector/index.json",
    "results_api/p1/analysis/router.joblib",
    "configs/official_api.json",
]


def load_exporter():
    assert SCRIPT.exists(), "Medical exporter has not been implemented"
    spec = importlib.util.spec_from_file_location("prepare_medical", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commit_fixture(repo, names, marker='{"test": "committed"}'):
    repo.mkdir()
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    git("init")
    git("config", "core.autocrlf", "false")
    for name in names:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(names[name] if isinstance(names, dict) else marker, encoding="utf-8")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-m", "fixture")
    return git


def test_export_uses_committed_revision_not_working_files(tmp_path):
    module = load_exporter()
    repo = tmp_path / "repo"
    commit_fixture(repo, CURRENT_FILES)
    (repo / "result/api/indexes/vector/index.json").write_text('{"test": "uncommitted"}')
    output = tmp_path / "bundle"
    module.export_bundle(repo, "HEAD", output)
    assert json.loads((output / "indexes/vector/index.json").read_text()) == {"test": "committed"}
    assert not (output / "configs").exists()
    manifest = json.loads((output / "bundle.json").read_text())
    assert len(manifest["source_commit"]) == 40
    assert manifest["files"]["indexes/vector/index.json"]["sha256"]
    with pytest.raises(FileExistsError):
        module.export_bundle(repo, "HEAD", output)


def test_export_still_reads_pre_restructure_revisions(tmp_path):
    module = load_exporter()
    repo = tmp_path / "repo"
    commit_fixture(repo, LEGACY_FILES)
    output = tmp_path / "bundle"
    module.export_bundle(repo, "HEAD", output)
    assert (output / "indexes/vector/index.json").exists()
    assert (output / "router.joblib").exists()
    assert (output / "vendor/official_backends/model_client.py").exists()


def test_current_export_is_an_importable_flat_package_with_verified_files(tmp_path):
    module = load_exporter()
    adapter_source = (
        "from ..common.base import Backend\n"
        "from ..common.model_client import VALUE\n"
        "RESULT = (Backend.name, VALUE)\n"
    )
    sources = {
        "src/backend/__init__.py": '"""Repository package, not the runtime package."""\n',
        "src/backend/common/base.py": "class Backend:\n    name = 'fixture'\n",
        "src/backend/common/model_client.py": "VALUE = 42\n",
        "src/backend/vector/vector_backend.py": adapter_source,
        "src/backend/lightRAG/lightrag_backend.py": adapter_source,
        "src/backend/pathRAG/pathrag_backend.py": adapter_source,
        "result/api/indexes/vector/index.json": "{}",
        "result/api/p1/analysis/router.joblib": "fixture",
    }
    repo = tmp_path / "repo"
    commit_fixture(repo, sources)
    output = tmp_path / "bundle"
    manifest = module.export_bundle(repo, "HEAD", output)
    package_dir = output / "vendor/official_backends"
    assert (package_dir / "__init__.py").is_file()
    for path in package_dir.glob("*.py"):
        entry = manifest["files"][path.relative_to(output).as_posix()]
        assert entry["bytes"] == len(path.read_bytes())
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    package_name = "_medical_export_fixture"
    spec = importlib.util.spec_from_file_location(
        package_name, package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    try:
        spec.loader.exec_module(package)
        for name in ("vector_backend", "lightrag_backend", "pathrag_backend"):
            adapter = importlib.import_module(package_name + "." + name)
            assert adapter.RESULT == ("fixture", 42)
    finally:
        for name in list(sys.modules):
            if name == package_name or name.startswith(package_name + "."):
                del sys.modules[name]
    # Repeated exports produce the same initializer, rather than embedding timestamps.
    second = tmp_path / "second-bundle"
    second_manifest = module.export_bundle(repo, "HEAD", second)
    key = "vendor/official_backends/__init__.py"
    assert manifest["files"][key] == second_manifest["files"][key]


def test_legacy_export_preserves_adapter_bytes_and_initializer(tmp_path):
    module = load_exporter()
    sources = {
        "src/official_backends/__init__.py": '"""Legacy package."""\nFLAG = 1\n',
        "src/official_backends/base.py": "VALUE = 7\n",
        "src/official_backends/model_client.py": (
            "from .base import VALUE\n"
            "# from ..common.base import is only a comment in this old source.\n"
        ),
        "results_api/indexes/vector/index.json": "{}",
        "results_api/p1/analysis/router.joblib": "fixture",
    }
    repo = tmp_path / "repo"
    commit_fixture(repo, sources)
    output = tmp_path / "bundle"
    manifest = module.export_bundle(repo, "HEAD", output)
    for source in sources:
        if not source.startswith("src/official_backends/"):
            continue
        relative = "vendor/official_backends/" + source.rsplit("/", 1)[-1]
        expected = subprocess.check_output(["git", "-C", str(repo), "show", "HEAD:" + source])
        assert (output / relative).read_bytes() == expected, (
            source, (output / relative).read_bytes(), expected
        )
        assert manifest["files"][relative]["sha256"] == hashlib.sha256(expected).hexdigest()
