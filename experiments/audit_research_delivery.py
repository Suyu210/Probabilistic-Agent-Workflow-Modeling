"""Check preserved baselines, study provenance, and a separate 1.0 reproduction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "38560bdbfdc5c635421f4c607dc09e77ecc1d4be"
RESEARCH_SNAPSHOT = "a439c80bd393fbc0e15aa7804f48df4ed1724b93"
NAVIGATION_EXCEPTION = "research/state_regularization/README.md"
RELEASE_UPDATED_PATHS = ("README.md", "pyproject.toml")
BASELINE_README_ARCHIVE = "README.v1.0.md"
RELEASE_VERSION = "1.1.0"
RELEASE_COMMIT = "cbb65062450afd38c714ff98ceb8935168aeb346"
MATH_REPAIR_PATHS = tuple(f"docs/{name}.md" for name in (
    "02_formulation", "03_methods", "04_evaluation", "06_decision_sufficiency", "08_future_work"
)) + tuple(f"research/state_regularization/{name}.md" for name in (
    "theory", "selection_theory", "expansion_theory", "robustness_theory",
    "confidence_theory", "tradeoff_theory", "tradeoff_mechanism"))
TRANSLATED_REPORTS = tuple(f"research/state_regularization/{name}_results.md" for name in (
    "pilot", "validation", "expansion", "multidimensional", "confidence", "tradeoff"))
VERIFICATION = ROOT / "research/state_regularization/synthesis/verification"
FROZEN_MANIFEST_PATHS = tuple(f"research/state_regularization/synthesis/verification/{name}.json"
                            for name in ("baseline_manifest", "translation_manifest"))
STUDIES = {
    "pilot": None,
    "validation_study": "validation_protocol.json",
    "expansion_study": "expansion_protocol.json",
    "expansion_runtime": "expansion_protocol.json",
    "robustness_study": "robustness_protocol.json",
    "confidence_study": "confidence_protocol.json",
    "confidence_runtime": "confidence_protocol.json",
    "tradeoff_study": "tradeoff_protocol.json",
    "tradeoff_runtime": "tradeoff_protocol.json",
    "mechanism_study": "mechanism_protocol.json",
}


def render_safe_markdown(data):
    """Apply the fixed mathematical syntax repair, leaving prose and code intact."""
    text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    fence_pattern = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*?)(?:\n)?$")
    inline_pattern = re.compile(
        r"(?P<code>`+)(?P<literal>.*?)(?P=code)"
        r"|(?<!\\)\$(?!\$)(?P<wrap>`?)(?P<formula>(?:\\.|[^$])*?)(?P=wrap)\$")

    def math_syntax(formula, inline=False):
        formula = formula.replace(r"\operatorname", r"\mathrm")
        formula = formula.replace("<", r"\lt ").replace(">", r"\gt ")
        return formula.replace(r"\|", r"\Vert ") if inline else formula

    def inline_syntax(match):
        if match.group("code"):
            return match.group()
        formula = math_syntax(match.group("formula"), inline=True)
        wrapper = "`" if match.group("wrap") or r"\#" in formula else ""
        return "$" + wrapper + formula + wrapper + "$"

    result, fence, math_fence, dollar_block = [], None, False, False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        marker = fence_pattern.match(line)
        if dollar_block:
            if stripped == "$$":
                result.append(line.replace("$$", "```", 1))
                dollar_block = False
            else:
                result.append(math_syntax(line))
        elif fence is not None:
            if (marker and marker.group(1)[0] == fence[0]
                    and len(marker.group(1)) >= len(fence) and not marker.group(2).strip()):
                result.append(line)
                fence, math_fence = None, False
            else:
                result.append(math_syntax(line) if math_fence else line)
        elif marker:
            fence, math_fence = marker.group(1), marker.group(2).strip() == "math"
            result.append(line)
        elif stripped == "$$":
            result.append(line.replace("$$", "```math", 1))
            dollar_block = True
        else:
            result.append(inline_pattern.sub(inline_syntax, line))
    if dollar_block or math_fence:
        raise ValueError("Unclosed mathematical block in frozen source")
    return "".join(result).encode("utf-8")


def git(root, *arguments, input_bytes=None):
    result = subprocess.run(["git", "-C", str(root), *arguments], input=input_bytes,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise ValueError(f"Git read failed: {arguments[0]}")
    return result.stdout


def tree_entries(root, ref):
    entries = []
    for record in git(root, "ls-tree", "-rz", ref).split(b"\0"):
        if not record:
            continue
        header, filename = record.split(b"\t", 1)
        mode, kind, blob = header.decode("ascii").split()
        if kind != "blob":
            raise ValueError("The protected snapshot must contain ordinary tracked files")
        entries.append(dict(path=filename.decode("utf-8"), mode=mode, blob=blob))
    return sorted(entries, key=lambda entry: entry["path"])


def working_hashes(root, paths):
    """Apply Git's path-sensitive clean filters; do not write Git objects."""
    for name in paths:
        if not (root / name).is_file():
            raise ValueError(f"Protected working file is missing: {name}")
    # Git's quoted stdin-path format handles spaces and other special characters.
    encoded = "".join(json.dumps(name, ensure_ascii=False) + "\n" for name in paths).encode()
    hashes = git(root, "hash-object", "--stdin-paths", input_bytes=encoded).decode().splitlines()
    if len(hashes) != len(paths):
        raise ValueError("Working-file hash count differs from the protected inventory")
    return dict(zip(paths, hashes))


def verify_entries(root, entries, head_entries):
    """Check both committed blobs and actual normalized working contents."""
    head = {item["path"]: item for item in head_entries}
    for item in entries:
        if head.get(item["path"]) != item:
            raise ValueError(f"Protected committed file changed or was deleted: {item['path']}")
    actual = working_hashes(root, [item["path"] for item in entries])
    for item in entries:
        if actual[item["path"]] != item["blob"]:
            raise ValueError(f"Protected working content changed: {item['path']}")
    return len(entries)


def blob_hash(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_math_repairs(root, sources, head_entries, allow_pending=False):
    """Reconstruct each approved rendering change from its frozen original blob."""
    paths = [entry["path"] for entry in sources]
    if len(set(paths)) != len(paths) or not set(paths).issubset(MATH_REPAIR_PATHS):
        raise ValueError("Mathematical syntax repair includes an unauthorized or duplicate path")
    head = {entry["path"]: entry for entry in head_entries}
    actual = working_hashes(root, paths)
    results = []
    for original in sources:
        path = original["path"]
        expected_blob = blob_hash(render_safe_markdown(git(root, "cat-file", "blob", original["blob"])))
        if expected_blob == original["blob"]:
            raise ValueError(f"Frozen source requires no approved syntax repair: {path}")
        if actual[path] != expected_blob:
            raise ValueError(f"Working document differs from the frozen syntax-only transform: {path}")
        expected_entry = {**original, "blob": expected_blob}
        if head.get(path) == expected_entry:
            state = "committed"
        elif head.get(path) == original and allow_pending:
            state = "pending"
        elif head.get(path) == original:
            raise ValueError(f"Syntax repair is not committed; use the explicit review option: {path}")
        else:
            raise ValueError(f"Committed document differs from the frozen syntax-only transform: {path}")
        results.append(dict(path=path, original_blob=original["blob"],
                            rendered_blob=expected_blob, commit_state=state))
    return results


def verify_frozen_manifests(root, head_entries):
    pinned = {entry["path"]: entry for entry in tree_entries(root, RELEASE_COMMIT)}
    return verify_entries(root, [pinned[path] for path in FROZEN_MANIFEST_PATHS], head_entries)


def make_manifest(root):
    tag_commit = git(root, "rev-parse", "v1.0.0^{commit}").decode().strip()
    if tag_commit != BASELINE_COMMIT:
        raise ValueError("v1.0.0 does not resolve to the reviewed baseline commit")
    if git(root, "rev-parse", "v1.1.0^{commit}").decode().strip() != RELEASE_COMMIT:
        raise ValueError("v1.1.0 does not resolve to the reviewed release commit")
    return dict(schema_version=1, baseline_tag="v1.0.0", baseline_commit=BASELINE_COMMIT,
        research_snapshot=RESEARCH_SNAPSHOT, navigation_exception=NAVIGATION_EXCEPTION,
        comparison="Committed mode/blob plus actual working-file blob after Git clean filters",
        baseline_files=tree_entries(root, BASELINE_COMMIT),
        research_snapshot_files=[entry for entry in tree_entries(root, RESEARCH_SNAPSHOT)
                                 if entry["path"] != NAVIGATION_EXCEPTION])


def verify_release_baseline(root, manifest, head_entries):
    """Allow only a committed homepage and an exact version-only package update."""
    baseline = {entry["path"]: entry for entry in manifest["baseline_files"]}
    head = {entry["path"]: entry for entry in head_entries}
    unchanged = [entry for entry in baseline.values()
                 if entry["path"] not in RELEASE_UPDATED_PATHS and entry["path"] not in MATH_REPAIR_PATHS]
    unchanged_count = verify_entries(root, unchanged, head_entries)
    old_readme = baseline["README.md"]
    archive = {**old_readme, "path": BASELINE_README_ARCHIVE}
    verify_entries(root, [archive], head_entries)
    homepage = head.get("README.md")
    if (homepage is None or homepage["mode"] != old_readme["mode"]
            or homepage["blob"] == old_readme["blob"]):
        raise ValueError("The release homepage must be a new committed README with its original mode")
    verify_entries(root, [homepage], head_entries)
    old_package = baseline["pyproject.toml"]
    original = git(root, "cat-file", "blob", old_package["blob"])
    old_version = b'version = "0.1.0"'
    if original.count(old_version) != 1:
        raise ValueError("The pinned package file does not contain exactly one original version")
    expected = original.replace(old_version, f'version = "{RELEASE_VERSION}"'.encode(), 1)
    expected_blob = blob_hash(expected)
    package = {**old_package, "blob": expected_blob}
    verify_entries(root, [package], head_entries)
    return unchanged_count, [
        dict(path="README.md", change="Release homepage", original_blob=old_readme["blob"],
             release_blob=homepage["blob"], original_archive=BASELINE_README_ARCHIVE,
             archive_blob=archive["blob"]),
        dict(path="pyproject.toml", change="Version-only replacement", original_blob=old_package["blob"],
             release_blob=expected_blob, original_version="0.1.0", release_version=RELEASE_VERSION),
    ]


def verify_research_snapshot(root, manifest, translations, head_entries, allow_pending=False):
    """Check research provenance; the two root release updates are checked separately."""
    records = translations["files"]
    paths = [record["path"] for record in records]
    baseline_paths = {entry["path"] for entry in manifest["baseline_files"]}
    if baseline_paths.intersection(paths):
        raise ValueError("A release baseline file cannot be a translation exception")
    if len(paths) != len(TRANSLATED_REPORTS) or set(paths) != set(TRANSLATED_REPORTS):
        raise ValueError("Translation scope must contain exactly the six authorized reports")
    if (translations["schema_version"] != 1
            or translations["research_snapshot"] != RESEARCH_SNAPSHOT
            or translations["language"] != "English"):
        raise ValueError("Translation manifest has an unsupported version, source, or language")
    original = {entry["path"]: entry for entry in manifest["research_snapshot_files"]}
    head = {entry["path"]: entry for entry in head_entries}
    for record in records:
        source = original[record["path"]]
        if record["original_blob"] != source["blob"] or record["mode"] != source["mode"]:
            raise ValueError(f"Translation original provenance differs: {record['path']}")
        target = record["english_blob"]
        if (len(target) != 40 or any(char not in "0123456789abcdef" for char in target)
                or target == record["original_blob"]):
            raise ValueError(f"Invalid or untranslated English blob: {record['path']}")
    unchanged = [entry for entry in original.values()
                 if entry["path"] not in paths and entry["path"] not in RELEASE_UPDATED_PATHS
                 and entry["path"] not in MATH_REPAIR_PATHS]
    unchanged_count = verify_entries(root, unchanged, head_entries)
    actual = working_hashes(root, paths)
    results = []
    for record in records:
        path = record["path"]
        if actual[path] != record["english_blob"]:
            raise ValueError(f"Sealed English working content changed: {path}")
        target_entry = dict(path=path, mode=record["mode"], blob=record["english_blob"])
        if head.get(path) == target_entry:
            state = "committed"
        elif head.get(path) == original[path] and allow_pending:
            state = "pending"
        elif head.get(path) == original[path]:
            raise ValueError(f"Translation is not committed; use the explicit review option: {path}")
        else:
            raise ValueError(f"Translation committed file is neither original nor sealed English: {path}")
        results.append(dict(path=path, original_blob=record["original_blob"],
                            english_blob=record["english_blob"], commit_state=state))
    return unchanged_count, results


def source_digest_match(path, expected, normalized):
    data = path.read_bytes()
    text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    candidates = {"normalized_lf": text.encode()}
    if not normalized:
        # Early records hashed raw bytes. A portable checkout may change only
        # line endings; reconstruct both textual representations explicitly.
        candidates.update(recorded_bytes=data, reconstructed_crlf=text.replace("\n", "\r\n").encode())
    for rule, candidate in candidates.items():
        if hashlib.sha256(candidate).hexdigest() == expected:
            return rule
    raise ValueError(f"Study source hash differs: {path.name}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) is None:
            raise ValueError(f"CSV lacks a header: {path.name}")
        return sum(1 for _ in reader)


def audit_studies(root, manifest):
    research = root / "research/state_regularization"
    protected = [entry["path"] for entry in manifest["research_snapshot_files"]]
    results = []
    for name, protocol_name in STUDIES.items():
        folder = research / name
        protocol = read_json(folder / "protocol.json")
        if protocol_name and protocol != read_json(research / protocol_name):
            raise ValueError(f"Saved protocol differs from its frozen source: {name}")
        provenance = protocol if name == "pilot" else read_json(folder / "metadata.json")
        normalization = provenance.get("source_hash_normalization", provenance.get("source_hash_rule", ""))
        normalized = bool(normalization)
        hash_rules = {}
        for source, expected in provenance["source_sha256"].items():
            hash_rules[source] = source_digest_match(root / source, expected, normalized)
        prefix = f"research/state_regularization/{name}/"
        expected_csv = {path[len(prefix):] for path in protected
                        if path.startswith(prefix) and "/" not in path[len(prefix):] and path.endswith(".csv")}
        actual_csv = {path.name for path in folder.glob("*.csv")}
        if actual_csv != expected_csv:
            raise ValueError(f"Study CSV inventory differs from the reviewed snapshot: {name}")
        rows = {filename: count_csv(folder / filename) for filename in sorted(actual_csv)}
        if "metrics.csv" in rows:
            expected = provenance.get("metrics_row_count")
            if expected is None:
                expected = provenance["condition_count"] * len(protocol["methods"])
            if rows["metrics.csv"] != expected:
                raise ValueError(f"Study metrics count differs: {name}")
        if "runtime_raw.csv" in rows and rows["runtime_raw.csv"] != provenance["measured_run_count"]:
            raise ValueError(f"Runtime record count differs: {name}")
        if "mixture_metrics.csv" in rows and rows["mixture_metrics.csv"] != provenance["mixture_metrics_row_count"]:
            raise ValueError(f"Mixture record count differs: {name}")
        results.append(dict(study=name, protocol_match=True, source_hashes=len(hash_rules),
                            source_hash_rules=hash_rules, csv_rows=rows,
                            png_figures=len(list((folder / "figures").glob("*.png"))),
                            pdf_figures=len(list((folder / "figures").glob("*.pdf")))))
    return results


def reproduction_receipt(root, output_dir):
    spec = importlib.util.spec_from_file_location("reference_verification", root / "experiments/verify_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tables, figures, reports = module.verify_run(output_dir, root / "reports")
    reference = read_json(root / "reports/reference_run.json")
    contract = reference["artifacts"]
    numerical_files = [*contract["csv_tables"], contract["prediction_json"]]
    byte_matches = sum((root / "reports" / name).read_bytes() == (output_dir / name).read_bytes()
                       for name in numerical_files)
    predictions = read_json(output_dir / contract["prediction_json"])
    return dict(status="passed", csv_tables=tables, prediction_models=len(predictions),
        prediction_records_per_model=reference["test_examples"],
        prediction_records_total=sum(len(values) for values in predictions.values()),
        png_figures=figures, generated_reports=reports,
        numeric_artifacts=len(numerical_files), numeric_artifacts_byte_identical=byte_matches,
        numerical_tolerance=dict(relative=1e-10, absolute=1e-12),
        figure_check="Exact inventory and PNG verification/decoding; pixel identity is not required",
        report_check="Exact inventory and nonempty required sections")


def test_receipt(xml_path):
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = {field: sum(int(suite.attrib.get(field, 0)) for suite in suites)
              for field in ("tests", "failures", "errors", "skipped")}
    if counts["failures"] or counts["errors"] or counts["tests"] == 0:
        raise ValueError("The supplied test receipt is empty or contains failures")
    return dict(status="passed", **counts,
                seconds=sum(float(suite.attrib.get("time", 0)) for suite in suites))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=VERIFICATION / "baseline_manifest.json")
    parser.add_argument("--receipt", type=Path, default=VERIFICATION / "release_check_receipt.json")
    parser.add_argument("--translations", type=Path, default=VERIFICATION / "translation_manifest.json")
    parser.add_argument("--allow-pending-translations", action="store_true",
                        help="Review sealed working translations before their local commit")
    parser.add_argument("--allow-pending-math-repairs", action="store_true",
                        help="Review exact syntax transforms before their local commit")
    parser.add_argument("--initialize-manifest", action="store_true")
    parser.add_argument("--baseline-output", type=Path)
    parser.add_argument("--test-xml", type=Path)
    args = parser.parse_args()
    expected_manifest = make_manifest(ROOT)
    if args.manifest.exists():
        if read_json(args.manifest) != expected_manifest:
            raise ValueError("Saved manifest differs from the pinned Git snapshots")
    elif not args.initialize_manifest:
        raise ValueError("Manifest missing; initialize it once from the pinned snapshots")
    head = tree_entries(ROOT, "HEAD")
    manifest_count = verify_frozen_manifests(ROOT, head)
    frozen_translations = json.loads(git(ROOT, "show", f"{RELEASE_COMMIT}:{FROZEN_MANIFEST_PATHS[1]}"))
    if read_json(args.translations) != frozen_translations:
        raise ValueError("Translation manifest differs from its frozen release contents")
    originals = {entry["path"]: entry for entry in expected_manifest["research_snapshot_files"]}
    math_repairs = verify_math_repairs(ROOT, [originals[path] for path in MATH_REPAIR_PATHS],
                                       head, args.allow_pending_math_repairs)
    baseline_count, release_changes = verify_release_baseline(ROOT, expected_manifest, head)
    snapshot_count, translations = verify_research_snapshot(
        ROOT, expected_manifest, read_json(args.translations), head, args.allow_pending_translations)
    studies = audit_studies(ROOT, expected_manifest)
    receipt = dict(schema_version=1, status="passed", baseline_commit=BASELINE_COMMIT,
        research_snapshot=RESEARCH_SNAPSHOT, inspected_head=git(ROOT, "rev-parse", "HEAD").decode().strip(),
        frozen_release_commit=RELEASE_COMMIT, frozen_manifests_unchanged=manifest_count,
        baseline_files_unchanged=baseline_count, research_snapshot_files_unchanged=snapshot_count,
        baseline_files_math_repaired=sum(entry["path"] in MATH_REPAIR_PATHS
                                        for entry in expected_manifest["baseline_files"]),
        research_snapshot_files_math_repaired=len(math_repairs), math_repairs=math_repairs,
        release_version=RELEASE_VERSION, baseline_files_updated=len(release_changes),
        research_snapshot_files_release_updated=len(release_changes), release_changes=release_changes,
        research_snapshot_files_translated=len(translations), translations=translations,
        navigation_exception=NAVIGATION_EXCEPTION, stages=studies,
        reproduction=reproduction_receipt(ROOT, args.baseline_output) if args.baseline_output else None,
        tests=test_receipt(args.test_xml) if args.test_xml else None)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if not args.manifest.exists():
        args.manifest.write_text(json.dumps(expected_manifest, indent=2) + "\n", encoding="utf-8")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {baseline_count} unchanged baseline files, {len(release_changes)} verified release updates, "
          f"{snapshot_count} unchanged research-snapshot files, "
          f"{len(math_repairs)} exact syntax repairs, {len(translations)} sealed English translations, "
          f"{len(studies)} archived studies/runtimes")
    if receipt["reproduction"]:
        print("PASS: baseline reproduction and artifact contract")
    if receipt["tests"]:
        print(f"PASS: {receipt['tests']['tests']} tests")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
