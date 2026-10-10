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


@pytest.fixture
def release_files(protected_file):
    root, protected = protected_file
    original_readme = b"# Original release\n\nAll original results.\n"
    original_package = b'[project]\nname = "pawm"\nversion = "0.1.0"\ndependencies = []\n'
    # Only the temporary fixture's object store is written; no index or commit is needed.
    original_package_blob = audit.git(root, "hash-object", "-w", "--stdin",
                                      input_bytes=original_package).decode().strip()
    original_readme_blob = audit.git(root, "hash-object", "--stdin",
                                     input_bytes=original_readme).decode().strip()
    baseline = protected + [dict(path="README.md", mode="100644", blob=original_readme_blob),
                            dict(path="pyproject.toml", mode="100644", blob=original_package_blob)]
    (root / audit.BASELINE_README_ARCHIVE).write_bytes(original_readme)
    (root / "README.md").write_bytes(b"# Incremental release\n\nOriginal and new research.\n")
    (root / "pyproject.toml").write_bytes(original_package.replace(b'"0.1.0"', b'"1.1.0"'))
    actual = audit.working_hashes(root, ["README.md", "pyproject.toml", audit.BASELINE_README_ARCHIVE])
    head = protected + [dict(path=name, mode="100644", blob=blob) for name, blob in actual.items()]
    return root, dict(baseline_files=baseline, research_snapshot_files=list(baseline)), head


def test_release_preserves_original_readme_and_changes_only_package_version(release_files):
    root, manifest, head = release_files
    unchanged, changes = audit.verify_release_baseline(root, manifest, head)
    assert unchanged == 1
    assert {item["path"] for item in changes} == {"README.md", "pyproject.toml"}
    assert changes[0]["archive_blob"] == changes[0]["original_blob"]
    assert changes[1]["original_version"] == "0.1.0"
    assert changes[1]["release_version"] == "1.1.0"


@pytest.mark.parametrize("path", ["README.md", "README.v1.0.md", "pyproject.toml", "protected.md"])
def test_release_rejects_uncommitted_content_changes(release_files, path):
    root, manifest, head = release_files
    with (root / path).open("ab") as handle:
        handle.write(b"Unauthorized change\n")
    with pytest.raises(ValueError, match="working content changed"):
        audit.verify_release_baseline(root, manifest, head)


@pytest.mark.parametrize("path", ["README.v1.0.md", "pyproject.toml", "protected.md"])
def test_release_rejects_changed_protected_committed_blobs(release_files, path):
    root, manifest, head = release_files
    head = [{**item, "blob": "0" * 40} if item["path"] == path else item for item in head]
    with pytest.raises(ValueError, match="committed file changed"):
        audit.verify_release_baseline(root, manifest, head)


@pytest.mark.parametrize("change", ["different_version", "dependency_change"])
def test_committed_package_edit_must_be_exactly_the_authorized_version_bump(release_files, change):
    root, manifest, head = release_files
    path = root / "pyproject.toml"
    data = path.read_bytes()
    data = (data.replace(b'"1.1.0"', b'"1.2.0"') if change == "different_version"
            else data.replace(b"dependencies = []", b'dependencies = ["extra"]'))
    path.write_bytes(data)
    changed_blob = audit.working_hashes(root, ["pyproject.toml"])["pyproject.toml"]
    head = [{**item, "blob": changed_blob} if item["path"] == "pyproject.toml" else item for item in head]
    with pytest.raises(ValueError, match="committed file changed"):
        audit.verify_release_baseline(root, manifest, head)


@pytest.mark.parametrize("change", ["original_homepage", "homepage_mode"])
def test_homepage_must_be_promoted_with_its_original_file_mode(release_files, change):
    root, manifest, head = release_files
    if change == "original_homepage":
        original = next(item for item in manifest["baseline_files"] if item["path"] == "README.md")
        head = [original if item["path"] == "README.md" else item for item in head]
        (root / "README.md").write_bytes((root / audit.BASELINE_README_ARCHIVE).read_bytes())
    else:
        head = [{**item, "mode": "100755"} if item["path"] == "README.md" else item for item in head]
    with pytest.raises(ValueError, match="new committed README with its original mode"):
        audit.verify_release_baseline(root, manifest, head)


def test_research_snapshot_counts_release_updates_separately(translated_reports, release_files):
    root, old_manifest, translations, old_head = translated_reports
    _, manifest, head = release_files
    reports = [item for item in old_manifest["research_snapshot_files"]
               if item["path"] in audit.TRANSLATED_REPORTS]
    manifest["research_snapshot_files"] += reports
    head += [item for item in old_head if item["path"] in audit.TRANSLATED_REPORTS]
    unchanged, changes = audit.verify_release_baseline(root, manifest, head)
    research_count, records = audit.verify_research_snapshot(
        root, manifest, translations, head, allow_pending=True)
    assert unchanged == research_count == 1
    assert len(changes) == 2
    assert len(records) == 6


def test_render_transform_changes_only_known_math_syntax():
    original = r"""Prose <tag> and \operatorname remain; [link](https://example.org/a).
Inline $x<1$, $x\|y$, $(N-U)-\#\text{wrong}$, and $`x>0`$.
Code `$\operatorname{Var}(x)>0$` and ``a ` $x<1$`` stay literal; escaped \$ stays.
$$
\operatorname{Var}(x)>0,\qquad x\|y
$$
```math
x<y
```
~~~text
$$
\operatorname{Literal}(x)<0
$$
~~~
"""
    expected = r"""Prose <tag> and \operatorname remain; [link](https://example.org/a).
Inline $x\lt 1$, $x\Vert y$, $`(N-U)-\#\text{wrong}`$, and $`x\gt 0`$.
Code `$\operatorname{Var}(x)>0$` and ``a ` $x<1$`` stay literal; escaped \$ stays.
```math
\mathrm{Var}(x)\gt 0,\qquad x\|y
```
```math
x\lt y
```
~~~text
$$
\operatorname{Literal}(x)<0
$$
~~~
"""
    result = audit.render_safe_markdown(original.replace("\n", "\r\n").encode())
    assert result == expected.encode()
    assert audit.render_safe_markdown(result) == result


@pytest.mark.parametrize("source", [b"$$\nx<1\n", b"```math\nx<1\n"])
def test_render_transform_rejects_unclosed_math(source):
    with pytest.raises(ValueError, match="Unclosed mathematical block"):
        audit.render_safe_markdown(source)


@pytest.fixture
def syntax_repair(protected_file):
    root, _ = protected_file
    path = audit.MATH_REPAIR_PATHS[0]
    original = b"# Original claim\n\nResult 17; [source](source.md).\n\n$$\nx<2\n$$\n"
    original_blob = audit.git(root, "hash-object", "-w", "--stdin",
                             input_bytes=original).decode().strip()
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(audit.render_safe_markdown(original))
    source = dict(path=path, mode="100644", blob=original_blob)
    repaired = {**source, "blob": audit.working_hashes(root, [path])[path]}
    return root, source, repaired


@pytest.mark.parametrize("committed", [False, True])
def test_exact_math_transform_reports_pending_or_committed(syntax_repair, committed):
    root, source, repaired = syntax_repair
    records = audit.verify_math_repairs(root, [source], [repaired if committed else source],
                                        allow_pending=not committed)
    assert records == [dict(path=source["path"], original_blob=source["blob"],
                            rendered_blob=repaired["blob"], commit_state="committed" if committed else "pending")]


def test_math_repair_requires_explicit_pending_review(syntax_repair):
    root, source, _ = syntax_repair
    with pytest.raises(ValueError, match="explicit review option"):
        audit.verify_math_repairs(root, [source], [source])


@pytest.mark.parametrize("old,new", [(b"Original claim", b"Revised claim"), (b"17", b"18"),
                                    (b"x\\lt 2", b"x\\leq 2"), (b"source.md", b"other.md")])
def test_math_repair_rejects_prose_numbers_formulas_and_link_changes_even_if_committed(syntax_repair, old, new):
    root, source, repaired = syntax_repair
    path = root / source["path"]
    path.write_bytes(path.read_bytes().replace(old, new))
    altered_head = {**repaired, "blob": audit.working_hashes(root, [source["path"]])[source["path"]]}
    with pytest.raises(ValueError, match="Working document differs from the frozen syntax-only transform"):
        audit.verify_math_repairs(root, [source], [altered_head], allow_pending=True)


@pytest.mark.parametrize("field,value", [("blob", "0" * 40), ("mode", "100755")])
def test_math_repair_rejects_other_committed_versions_or_file_modes(syntax_repair, field, value):
    root, source, repaired = syntax_repair
    with pytest.raises(ValueError, match="Committed document differs"):
        audit.verify_math_repairs(root, [source], [{**repaired, field: value}], allow_pending=True)


@pytest.mark.parametrize("change", ["unapproved", "duplicate"])
def test_math_repair_scope_cannot_expand(syntax_repair, change):
    root, source, repaired = syntax_repair
    sources = [{**source, "path": "src/pawm/model.py"}] if change == "unapproved" else [source, source]
    with pytest.raises(ValueError, match="unauthorized or duplicate path"):
        audit.verify_math_repairs(root, sources, [repaired])


@pytest.mark.parametrize("changed_manifest", [None, 0, 1])
def test_historical_manifests_are_pinned_independently_of_their_mutable_contents(
        protected_file, monkeypatch, changed_manifest):
    root, _ = protected_file
    entries = []
    for path in audit.FROZEN_MANIFEST_PATHS:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text('{"files": []}\n', encoding="utf-8")
        entries.append(dict(path=path, mode="100644", blob=audit.working_hashes(root, [path])[path]))
    monkeypatch.setattr(audit, "tree_entries", lambda root, ref: entries)
    head = copy.deepcopy(entries)
    if changed_manifest is None:
        assert audit.verify_frozen_manifests(root, head) == 2
    else:
        entry = entries[changed_manifest]
        (root / entry["path"]).write_text('{"files": ["newly approved"]}\n', encoding="utf-8")
        head[changed_manifest]["blob"] = audit.working_hashes(root, [entry["path"]])[entry["path"]]
        with pytest.raises(ValueError, match="Protected committed file changed"):
            audit.verify_frozen_manifests(root, head)
