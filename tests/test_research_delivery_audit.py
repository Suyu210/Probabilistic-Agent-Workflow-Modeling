"""Reject changed baseline contents even when the committed snapshot is intact."""

import hashlib
import importlib.util
import copy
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


@pytest.fixture
def translated_reports(protected_file):
    root, baseline = protected_file
    source_entries, records = [], []
    for index, name in enumerate(audit.TRANSLATED_REPORTS):
        source_blob = audit.git(root, "hash-object", "--stdin",
                               input_bytes=f"Original report {index}\n".encode()).decode().strip()
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# English report {index}\n", encoding="utf-8")
        english_blob = audit.working_hashes(root, [name])[name]
        source_entries.append(dict(path=name, mode="100644", blob=source_blob))
        records.append(dict(path=name, mode="100644", original_blob=source_blob,
                            english_blob=english_blob))
    manifest = dict(baseline_files=baseline, research_snapshot_files=baseline + source_entries)
    translations = dict(schema_version=1, research_snapshot=audit.RESEARCH_SNAPSHOT,
                        language="English", files=records)
    return root, manifest, translations, baseline + source_entries


@pytest.mark.parametrize("committed", [False, True])
def test_exact_authorized_translations_report_their_commit_state(translated_reports, committed):
    root, manifest, translations, head = translated_reports
    if committed:
        targets = {item["path"]: item["english_blob"] for item in translations["files"]}
        head = [{**item, "blob": targets.get(item["path"], item["blob"])} for item in head]
    unchanged, results = audit.verify_research_snapshot(
        root, manifest, translations, head, allow_pending=not committed)
    assert unchanged == 1
    assert len(results) == 6
    assert {item["commit_state"] for item in results} == {"committed" if committed else "pending"}
    assert audit.verify_entries(root, manifest["baseline_files"], head) == 1


def test_pending_translation_requires_explicit_review_option(translated_reports):
    root, manifest, translations, head = translated_reports
    with pytest.raises(ValueError, match="explicit review option"):
        audit.verify_research_snapshot(root, manifest, translations, head)


def test_changed_translation_working_content_is_rejected(translated_reports):
    root, manifest, translations, head = translated_reports
    (root / audit.TRANSLATED_REPORTS[0]).write_text("An unauthorized revision\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Sealed English working content changed"):
        audit.verify_research_snapshot(root, manifest, translations, head, allow_pending=True)


def test_changed_translation_committed_blob_is_rejected(translated_reports):
    root, manifest, translations, head = translated_reports
    head[-1] = {**head[-1], "blob": "0" * 40}
    with pytest.raises(ValueError, match="neither original nor sealed English"):
        audit.verify_research_snapshot(root, manifest, translations, head, allow_pending=True)


def test_original_translation_provenance_cannot_be_rewritten(translated_reports):
    root, manifest, translations, head = translated_reports
    translations["files"][0]["original_blob"] = "0" * 40
    with pytest.raises(ValueError, match="original provenance differs"):
        audit.verify_research_snapshot(root, manifest, translations, head, allow_pending=True)


def test_baseline_file_cannot_be_a_translation_exception(translated_reports):
    root, manifest, translations, head = translated_reports
    manifest["baseline_files"].append(copy.deepcopy(manifest["research_snapshot_files"][1]))
    with pytest.raises(ValueError, match="baseline file cannot be a translation exception"):
        audit.verify_research_snapshot(root, manifest, translations, head, allow_pending=True)


@pytest.mark.parametrize("change", ["remove", "duplicate", "extra"])
def test_translation_scope_is_exact(translated_reports, change):
    root, manifest, translations, head = translated_reports
    if change == "remove":
        translations["files"].pop()
    elif change == "duplicate":
        translations["files"][-1] = copy.deepcopy(translations["files"][0])
    else:
        translations["files"].append({**translations["files"][0], "path": "unapproved.md"})
    with pytest.raises(ValueError, match="exactly the six authorized reports"):
        audit.verify_research_snapshot(root, manifest, translations, head, allow_pending=True)
