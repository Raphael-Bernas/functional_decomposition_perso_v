import csv
import hashlib
import io
import json
import tarfile

import pytest

from deletion_export import BUDGETS, CORE, MODELS, PUBLICATION, STUDY, build, collect, verify


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def saved_run(work):
    folder = work / STUDY / "qwen2b"
    case = "arc_challenge-example"
    model = MODELS["qwen2b"]
    manifest = {"cases": [{"id":case}]}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    write_json(folder/"manifest.json", manifest | {"sha256":digest})
    metadata = dict(model=model, revision="test-revision", manifest_sha256=digest)
    write_json(folder/"protocol.json", metadata)
    write_json(folder/"execution.json", metadata)
    write_json(folder/"clock.json", dict(status="complete", seconds=120, active=False))
    write_json(folder/"progress.json", dict(stage="complete"))
    write_json(folder/"proxyshap/progress.json", dict(stage="complete", eligible=1, fits=8))
    write_json(folder/"report/counts.json", dict(metadata, exclusions={}, planned_passages=1, scored_passages=1, fits=48))
    for f in PUBLICATION:
        (folder/"report"/f).write_text("report")
    for p in (folder/"cases"/case/"output_coordinates.json", folder/"cases"/case/"deletion/condition.json",
              folder/"cases"/case/"deletion/intervention.json"):
        write_json(p, {})
    for f in ("order_replays.csv", "lattice_checkpoints.csv"):
        (folder/"cases"/case/"deletion"/f).write_text("timing")
    for name, methods in (("report/fits.csv", CORE), ("proxyshap/fits.csv", {"proxyshap"}),
                          ("report/publication_reconstruction.csv", CORE | {"proxyshap"})):
        rows = [dict(case=case, method=m, budget=b) for m in sorted(methods) for b in sorted(BUDGETS)]
        write_csv(folder/name, rows)
    (folder/"cases"/case/"deletion/truth.npz").write_bytes(b"model outputs")
    return folder


def test_results_only_verified_transfer(tmp_path):
    saved_run(tmp_path)
    data, summary = build(tmp_path, "qwen2b")
    path = tmp_path/"sample.tar.gz"
    path.write_bytes(data)
    assert verify(path) == summary
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        assert not any(n.endswith(".npz") for n in archive.getnames())
        assert str(STUDY / "qwen2b/report/fits.csv") in archive.getnames()
        assert str(STUDY / "qwen2b/proxyshap/fits.csv") in archive.getnames()
    path.write_bytes(data[:-4])
    with pytest.raises((OSError, EOFError)):
        verify(path)


def test_dont_publish_a_failed_or_incomplete_run(tmp_path):
    folder = saved_run(tmp_path)
    write_json(folder/"clock.json", dict(status="failed", active=False))
    with pytest.raises(ValueError, match="clock reports"):
        collect(tmp_path, "qwen2b")
    write_json(folder/"clock.json", dict(status="complete", active=False, seconds=100))
    content = (folder/"proxyshap/fits.csv").read_text().splitlines()
    (folder/"proxyshap/fits.csv").write_text("\n".join(content[:-1]))
    with pytest.raises(ValueError, match="coverage"):
        collect(tmp_path, "qwen2b")
