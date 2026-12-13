"""Write a verified, results-only deletion-tradeoff-v1 tar.gz to standard output."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile


STUDY = PurePosixPath("runs/deletion-tradeoff-v1")
MODELS = {"qwen2b": "Qwen/Qwen3.5-2B", "llama": "meta-llama/Llama-3.2-1B-Instruct",
          "gemma-base": "google/gemma-4-E2B"}
CORE = {"centered", "original", "kernel", "faithful", "sobol", "svarm"}
BUDGETS = {64, 96, 128, 160, 192, 224, 240, 256}
PUBLICATION = ("publication_reconstruction.md", "publication_resources.md", "publication_reconstruction.csv",
               "publication_resources.csv", "publication_paired_cost_to_90.csv", "publication_paired_r2_intervals.csv")
RECEIPT = "results-export.json"


def coverage(rows, expected, columns):
    observed = [tuple(row[k] for k in columns) for row in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(f"Incomplete or duplicated table coverage for {', '.join(columns)}")


def collect(work, model):
    root = work / STUDY / model
    if not (root/"clock.json").is_file():
        raise ValueError(f"No recorded run at {root}. Check the SSH host and result directory.")

    def data(name):
        return json.loads((root/name).read_text())

    clock = data("clock.json")
    if clock.get("status") != "complete" or clock.get("active"):
        raise ValueError(f"Run clock reports {clock.get('status')!r}. Check launch_deletion.py {model} --status.")
    progress = data("progress.json")
    proxy = data("proxyshap/progress.json")
    if progress.get("stage") != "complete" or proxy.get("stage") != "complete":
        raise ValueError("Both the main comparison and the requested ProxySHAP supplement must be complete.")
    manifest, protocol, counts = (data(file) for file in ("manifest.json", "protocol.json", "report/counts.json"))
    digest = manifest["sha256"]
    payload = {k:v for k,v in manifest.items() if k != "sha256"}
    if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError("The saved passage manifest failed its checksum.")
    if (digest != protocol["manifest_sha256"] or digest != counts["manifest_sha256"]
            or counts["model"] != MODELS[model] or protocol["model"] != counts["model"]
            or protocol["revision"] != counts["revision"]):
        raise ValueError("The model, revision or panel differs between protocol and results.")
    cases = [c["id"] for c in manifest["cases"]]
    if len(set(cases)) != len(cases) or any(Path(c).name != c or c in ("", ".", "..") for c in cases):
        raise ValueError("Invalid case IDs in manifest.")
    eligible = set(cases) - set(counts["exclusions"])
    if (len(cases) != counts["planned_passages"] or len(eligible) != counts["scored_passages"]
            or not set(counts["exclusions"]) <= set(cases) or len(eligible) != proxy["eligible"]
            or counts["fits"] != len(eligible)*len(CORE)*len(BUDGETS)
            or proxy["fits"] != len(eligible)*len(BUDGETS)):
        raise ValueError("The planned and reported fit counts disagree.")

    def rows(name):
        with (root/name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    for name, methods in (("report/fits.csv", CORE), ("proxyshap/fits.csv", {"proxyshap"})):
        expected = {(c,m,str(b)) for c in eligible for m in methods for b in BUDGETS}
        coverage(rows(name), expected, ("case", "method", "budget"))
    coverage(rows("report/publication_reconstruction.csv"),
             {(m,str(b)) for m in CORE | {"proxyshap"} for b in BUDGETS}, ("method", "budget"))
    files = [root/name for name in ("clock.json", "progress.json", "execution.json", "manifest.json",
                                    "protocol.json", "proxyshap/progress.json", "proxyshap/fits.csv")]
    files += [root/"report"/name for name in PUBLICATION]
    files += [p for p in (root/"report").iterdir() if p.suffix in {".csv", ".md", ".json"}]
    for case in cases:
        folder = root/"cases"/case
        files.append(folder/"output_coordinates.json")
        for name in ("condition.json", "intervention.json"):
            files.append(folder/"deletion"/name)
        if case in eligible:
            for name in ("order_replays.csv", "lattice_checkpoints.csv"):
                files.append(folder/"deletion"/name)
        else:
            files.append(folder/"deletion/excluded.json")
    blobs = {p.relative_to(work).as_posix():p.read_bytes() for p in sorted(set(files))}
    summary = {"model":counts["model"], "revision":counts["revision"], "panel":digest, "planned":len(cases),
               "scored":len(eligible), "primary_fits":counts["fits"], "proxy_fits":proxy["fits"],
               "active_seconds":clock["seconds"]}
    return blobs, summary


def build(work, model):
    files, summary = collect(work, model)
    checksums = {name: hashlib.sha256(b).hexdigest() for name,b in files.items()}
    files[RECEIPT] = json.dumps(dict(summary=summary, sha256=checksums), indent=2).encode()
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz", compresslevel=6) as archive:
        for name, b in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(b)
            archive.addfile(entry, io.BytesIO(b))
    return output.getvalue(), summary


def verify(path):
    # Reading gzip through its footer detects interrupted scp/ssh transfers as well as payload changes.
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(path.read_bytes())), mode="r:") as archive:
        members = archive.getmembers()
        names = {m.name for m in members}
        if len(names) != len(members) or RECEIPT not in names:
            raise ValueError("Invalid or missing export receipt")
        for member in members:
            p = PurePosixPath(member.name)
            if not member.isfile() or p.is_absolute() or ".." in p.parts:
                raise ValueError("Invalid archive entry")
        receipt = json.load(archive.extractfile(RECEIPT))
        if names != set(receipt["sha256"]) | {RECEIPT}:
            raise ValueError("The archive contents differ from the export receipt.")
        for name, digest in receipt["sha256"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
    return receipt["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=tuple(MODELS))
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent.parent/"token_decomposition_study_results")
    parser.add_argument("--verify", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    if bool(args.verify) == bool(args.model):
        parser.error("Choose a model to export, or --verify ARCHIVE.")
    try:
        if args.verify:
            result = verify(args.verify)
            print(json.dumps(dict(**result, archive_bytes=args.verify.stat().st_size), indent=2))
        else:
            if sys.stdout.isatty():
                parser.error("Redirect stdout to a .tar.gz file.")
            archive, summary = build(args.work_dir.resolve(), args.model)
            print(json.dumps(dict(**summary, archive_bytes=len(archive))), file=sys.stderr)
            sys.stdout.buffer.write(archive)
    except (OSError, EOFError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"Results export failed: {exc}\n")


if __name__ == "__main__":
    main()
