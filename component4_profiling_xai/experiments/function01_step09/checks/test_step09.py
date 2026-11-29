"""Focused protocol, data separation, statistics, and production tests."""
import json
import subprocess

import pandas as pd
import pytest
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step09 import evaluate as e
from component4_profiling_xai.experiments.function01_step09.checks import verify_evidence as verifier
from ui import emotional_evidence


@pytest.fixture(scope="module", autouse=True)
def threads():
    with threadpool_limits(limits=1):
        yield


def test_frozen_lock_and_metadata():
    lock = verifier.verify_committed()
    assert lock["config"]["children"] == 480
    assert len(lock["source_sha256"]) >= 20


def test_fresh_cohort_disjoint_and_deterministic():
    lock = verifier.verify_committed()
    fresh, reference = e.data.generate("step09", 10, e.CFG["seed"], lock["generator"])
    repeat, ref_repeat = e.data.generate("step09", 10, e.CFG["seed"], lock["generator"])
    past, ref_past = e.data.generate("past", 10, 202612072, lock["generator"])
    pd.testing.assert_frame_equal(fresh,repeat)
    pd.testing.assert_frame_equal(reference,ref_repeat)
    assert set(reference.child_id).isdisjoint(ref_past.child_id)
    assert e.history_hashes(fresh).isdisjoint(e.history_hashes(past))
    assert set(e.data.model_input(fresh))==set(e.f1.REQUIRED_COLUMNS)


def test_chronology_requires_event_and_arrival_before_cutoff():
    cutoff=e.data.START+pd.Timedelta(days=56)
    earlier=cutoff-pd.Timedelta(days=1)
    later=cutoff+pd.Timedelta(days=1)
    input_rows=pd.DataFrame({"timestamp":[earlier,earlier,cutoff,later],
                             "arrival":[earlier,cutoff,cutoff,later]})
    assert e.data.available(input_rows,cutoff).index.tolist()==[0]


def test_production_replay_rubric_and_reconstruction():
    lock=verifier.verify_committed()
    rows=dict(e.runtime.workloads(8401))["specific"]
    report,view,scope,_=emotional_evidence.parent_report(rows,e.runtime.CHILD)
    snapshot=e.independent_snapshot(report,e.f1.clean_sessions(rows),pd.Timestamp("2026-01-06",tz="UTC"))
    reference=e.old.reference_judgment(snapshot,e.f1.load_artifacts())
    assert view==e.prior.view(snapshot,"E3-M",e.old.Rule(**lock["E3"]))
    assert scope==snapshot["scope"]
    assert reference["fidelity"] and reference["model_parity"] and reference["strong_evidence"]
    assessed=e.old.audit(snapshot,view,reference)
    assert assessed["supported_explanation"] and not assessed["unsupported"]
    zero=e.old.audit(snapshot,e.old.validate(snapshot,e.old.Rule("E1")),reference)
    assert zero["supported_available"] and not zero["supported_explanation"]


def test_zero_event_uncertainty_uses_children():
    alpha=e.CFG["familywise_alpha"]/e.CFG["primary_comparisons"]
    assert 1-alpha**(1/480)==pytest.approx(beta.ppf(1-alpha,1,480),abs=1e-14)
    assert 1-alpha**(1/480) > 1-alpha**(1/1440)


@pytest.fixture
def recorded_study(tmp_path, monkeypatch):
    root = tmp_path
    research = root / "research"
    output = research / "generated"
    output.mkdir(parents=True)
    monkeypatch.setattr(verifier, "ROOT", root)
    monkeypatch.setattr(verifier, "HERE", research)
    monkeypatch.setattr(verifier, "OUT", output)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode().strip()

    def commit(message):
        git("add", "--all")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.", "commit", "-qm", message)
        return git("rev-parse", "HEAD")

    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    git("init", "-q", "-b", "research")
    (root / ".gitignore").write_bytes(b"/research/generated/\n")
    source = root / "protected.py"
    source.write_bytes(b"original\n")
    historical = commit("Historical inputs")
    config = research / "protocol.json"
    write(config, {"children": 480})
    result = output / "reporting.json"
    write(result, {"reports": 1440})
    objects = output / "historical_objects.json"
    write(objects, {"scanned": 10})
    initial = output / "initial_integrity.json"
    selection = research / "selection_lock.json"
    final = output / "final_manifest.json"

    def seal(anchor=historical):
        digest = e.audit.digest
        write(initial, {"head": anchor, "branch": "research",
                        "protected": {"protected.py": digest(source)}})
        write(selection, {"head": anchor, "config": {"children": 480},
                          "source_sha256": {"research/protocol.json": digest(config)},
                          "initial_audit_sha256": digest(initial),
                          "historical_object_search_sha256": digest(objects)})
        write(final, {"head": anchor, "lock_sha256": digest(selection), "generated_sha256": {
            path.name: digest(path) for path in (initial, result, objects)}})
        monkeypatch.setattr(verifier, "FINAL_MANIFEST_SHA256", digest(final))

    seal()
    adopted = commit("Commit completed study")
    monkeypatch.setattr(verifier, "EVIDENCE_COMMIT", adopted)
    return root, research, output, historical, git, commit, seal


def test_historical_verification_retains_exact_head(recorded_study, monkeypatch):
    root, _, output, historical, git, _, _ = recorded_study
    monkeypatch.setattr(e.audit, "ROOT", root)
    monkeypatch.setattr(e.audit, "OUT", output)
    with pytest.raises(AssertionError):
        e.audit.verify()
    git("switch", "-q", "-C", "research", historical)
    assert e.audit.verify()["head"] == historical


def test_committed_evidence_survives_verification_only_commit(recorded_study):
    _, research, _, historical, _, commit, _ = recorded_study
    assert verifier.verify_committed()["head"] == historical
    checks = research / "checks"
    checks.mkdir()
    for name in ("verify_evidence.py", "test_step09.py"):
        (checks / name).write_bytes((e.HERE / "checks" / name).read_bytes())
    commit("Commit verification-only correction")
    assert verifier.verify_committed()["head"] == historical


@pytest.mark.parametrize(("path", "action", "reason"), [
    ("protected.py", "replace", "Fingerprint mismatch"),
    ("research/generated/reporting.json", "replace", "Fingerprint mismatch"),
    ("research/generated/reporting.json", "remove", "Required evidence is missing"),
    ("research/protocol.json", "replace", "research source mismatch"),
    ("research/selection_lock.json", "replace", "Fingerprint mismatch"),
    ("research/generated/final_manifest.json", "replace", "Fingerprint mismatch"),
])
def test_tampered_or_missing_evidence_is_rejected(recorded_study, path, action, reason):
    root, *_ = recorded_study
    target = root / path
    if action == "remove":
        target.unlink()
    else:
        target.write_bytes(b'{"tampered": true}')
    with pytest.raises(verifier.IntegrityError, match=reason):
        verifier.verify_committed()


def test_malformed_manifest_is_rejected_even_with_matching_digest(recorded_study, monkeypatch):
    _, _, output, *_ = recorded_study
    final = output / "final_manifest.json"
    final.write_bytes(b"{ broken JSON")
    monkeypatch.setattr(verifier, "FINAL_MANIFEST_SHA256", e.audit.digest(final))
    with pytest.raises(verifier.IntegrityError, match="Invalid or inaccessible"):
        verifier.verify_committed()


def test_missing_locked_commit_is_rejected(recorded_study):
    *_, seal = recorded_study
    seal("1" * 40)
    with pytest.raises(verifier.IntegrityError, match="rev-parse"):
        verifier.verify_committed()


def test_non_ancestor_locked_commit_is_rejected(recorded_study):
    _, research, _, historical, git, commit, seal = recorded_study
    git("switch", "-qc", "unrelated", historical)
    (research / "protocol.json").write_bytes(b'{"unrelated": true}')
    unrelated = commit("Different lineage")
    git("switch", "-q", "research")
    seal(unrelated)
    with pytest.raises(verifier.IntegrityError, match="merge-base"):
        verifier.verify_committed()


@pytest.mark.parametrize("path", ["protected.py", "research/protocol.json"])
def test_descendant_commit_is_checked_even_if_working_copy_matches(recorded_study, path):
    root, _, _, _, _, commit, _ = recorded_study
    source = root / path
    original = source.read_bytes()
    source.write_bytes(b"unauthorized\n")
    commit("Unauthorized protected change")
    source.write_bytes(original)
    with pytest.raises(verifier.IntegrityError, match="Committed protected changes"):
        verifier.verify_committed()


def test_git_failure_is_closed(recorded_study, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("Git unavailable")

    monkeypatch.setattr(verifier.subprocess, "check_output", unavailable)
    with pytest.raises(verifier.IntegrityError, match="Git provenance check failed"):
        verifier.verify_committed()


def test_untracked_research_source_is_rejected(recorded_study):
    _, research, *_ = recorded_study
    (research / "unexpected.py").write_bytes(b"# Unrecorded source\n")
    with pytest.raises(verifier.IntegrityError, match="Unexpected research files"):
        verifier.verify_committed()
