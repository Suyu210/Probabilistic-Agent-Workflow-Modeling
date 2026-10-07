"""Reject changed baseline contents even when the committed snapshot is intact."""

import hashlib
import importlib.util
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location(
    "research_delivery_audit", Path(__file__).resolve().parents[1] / "experiments/audit_research_delivery.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def protected_file(tmp_path):
    # This isolated repository needs no commit, index update, or remote.
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / ".gitattributes").write_text("*.md text eol=lf\n", encoding="utf-8")
    (tmp_path / "protected.md").write_bytes(b"# Original\r\n\r\nResult unchanged.\r\n")
    expected = audit.git(tmp_path, "hash-object", "--stdin",
                         input_bytes=b"# Original\n\nResult unchanged.\n").decode().strip()
    entries = [dict(path="protected.md", mode="100644", blob=expected)]
    return tmp_path, entries


def test_git_normalized_working_file_matches_protected_blob(protected_file):
    root, entries = protected_file
    assert audit.verify_entries(root, entries, entries) == 1


def test_working_content_mutation_fails_even_when_head_blob_matches(protected_file):
    root, entries = protected_file
    (root / "protected.md").write_text("# Changed result\n", encoding="utf-8")
    with pytest.raises(ValueError, match="working content changed"):
        audit.verify_entries(root, entries, entries)


def test_missing_file_and_changed_committed_blob_are_rejected(protected_file):
    root, entries = protected_file
    with pytest.raises(ValueError, match="committed file"):
        audit.verify_entries(root, entries, [{**entries[0], "blob": "0" * 40}])
    (root / "protected.md").unlink()
    with pytest.raises(ValueError, match="working file is missing"):
        audit.verify_entries(root, entries, entries)


def test_legacy_raw_hash_accepts_only_line_ending_equivalence(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"value = 3\n")
    legacy = hashlib.sha256(b"value = 3\r\n").hexdigest()
    assert audit.source_digest_match(path, legacy, normalized=False) == "reconstructed_crlf"
    path.write_bytes(b"value = 4\n")
    with pytest.raises(ValueError, match="source hash differs"):
        audit.source_digest_match(path, legacy, normalized=False)
