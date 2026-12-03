"""Portable study inputs for matched full-vocabulary reference runs."""

import argparse
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np


ROOT_FILES = {'plan.json', 'device.json', 'progress.json'}
BANK_PHASES = ('anchors', 'holdout', 'calibration')
COMPONENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def _component(value):
    if not isinstance(value, str) or not COMPONENT.fullmatch(value):
        raise ValueError(f'Invalid reference path component {value!r}')
    return value


def _layout(plan):
    if plan.get('schema') not in (1, 2):
        raise ValueError('Unsupported study reference schema')
    names = ROOT_FILES.copy()
    cases = {}
    for case in plan['cases']:
        case_id = _component(case['id'])
        if case_id in cases or not case['conditions']:
            raise ValueError(f'Duplicate or empty reference case {case_id}')
        cases[case_id] = case
        prefix = f'cases/{case_id}'
        names.update((f'{prefix}/native.json', f'{prefix}/complete.json'))
        for condition in case['conditions']:
            profile, law, grouping = (_component(condition[key]) for key in ('profile', 'law', 'grouping'))
            if profile not in plan['config']['profiles']:
                raise ValueError(f'Unknown reference profile {profile}')
            bank = f'{prefix}/banks/{profile}-{law}'
            names.update((f'{bank}.json', f'{bank}.npz', f'{prefix}/partitions/{profile}-{law}-{grouping}.json'))
    if not cases:
        raise ValueError('Reference plan contains no cases')
    return cases, names


def _file_bytes(directory, name):
    file = (directory / name).resolve()
    if not file.is_relative_to(directory) or not file.is_file():
        raise ValueError(f'Missing or unsafe reference file {name}')
    return file.read_bytes()


def _archive_files(path):
    files = {}
    total = 0
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name
            relative = PurePosixPath(name)
            if (not member.isfile() or not relative.parts or relative.is_absolute()
                    or '..' in relative.parts or relative.as_posix() != name):
                raise ValueError(f'Unsafe archive member {name!r}')
            if name in files or (name not in ROOT_FILES and relative.parts[0] != 'cases'):
                raise ValueError(f'Unexpected or duplicate archive member {name!r}')
            total += member.size
            if not 0 <= member.size <= 64 * 2**20 or total > 512 * 2**20:
                raise ValueError('Reference archive exceeds metadata size limits')
            with archive.extractfile(member) as stream:
                files[name] = stream.read()
    return files


def _decode_bank(payload, profile, width):
    arrays = {}
    with ZipFile(BytesIO(payload)) as archive:
        entries = archive.infolist()
        if len(entries) != len(BANK_PHASES) or {e.filename for e in entries} != {f'{key}.npy' for key in BANK_PHASES}:
            raise ValueError('Invalid reference bank members')
        for entry in entries:
            phase = entry.filename.removesuffix('.npy')
            shape = (profile[phase], width)
            if entry.file_size > 10_000 + 8 * shape[0] * shape[1]:
                raise ValueError(f'Oversized reference bank phase {phase}')
            with BytesIO(archive.read(entry)) as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                if header is None:
                    raise ValueError(f'Unsupported reference array format {version}')
                actual_shape, _, dtype = header(stream)
                if actual_shape != shape or dtype.kind not in 'iu' or dtype.itemsize > 8:
                    raise ValueError(f'Invalid reference bank phase shape or dtype for {phase}')
                stream.seek(0)
                arrays[phase] = np.load(stream, allow_pickle=False)
    return arrays


class FullReference:
    def __init__(self, files, plan, cases):
        self.plan = plan
        self.device = json.loads(files['device.json'])
        self.cases = cases
        self._files = files
        self._profiles = plan['config']['profiles']
        progress = json.loads(files['progress.json'])
        jobs = sum(len(case['conditions']) for case in cases.values())
        if progress.get('status') != 'complete' or any(progress.get(key) != value for key, value in (
                ('jobs_completed', jobs), ('jobs_total', jobs), ('cases_completed', len(cases)),
                ('cases_total', len(cases)))):
            raise ValueError('Study reference requires a completed baseline')
        model = plan['model']
        if self.device.get('model', model['model']) != model['model'] or self.device.get('vocabulary', 0) <= 1:
            raise ValueError('Reference device and model metadata disagree')
        for case_id, case in cases.items():
            done = json.loads(files[f'cases/{case_id}/complete.json'])
            if done['jobs'] != len(case['conditions']) or sum(done['statuses'].values()) != done['jobs']:
                raise ValueError(f'Invalid completion receipt for {case_id}')
            native = self.case_data(case_id)
            if native['formatted']['stable_id'] != case_id or not native['input_ids']:
                raise ValueError(f'Native reference does not match {case_id}')

        digest = sha256()
        for name, payload in sorted(files.items()):
            if name != 'progress.json' and not name.endswith('/complete.json'):
                encoded = name.encode('utf-8')
                digest.update(len(encoded).to_bytes(4, 'big'))
                digest.update(encoded)
                digest.update(len(payload).to_bytes(8, 'big'))
                digest.update(payload)
        self.fingerprint = digest.hexdigest()

    def case_data(self, case_id):
        if case_id not in self.cases:
            raise KeyError(case_id)
        return json.loads(self._files[f'cases/{case_id}/native.json'])

    def bank(self, case_id, profile, law):
        name = f'cases/{case_id}/banks/{profile}-{law}'
        native = np.asarray(self.case_data(case_id)['input_ids'])
        rows = _decode_bank(self._files[f'{name}.npz'], self._profiles[profile], len(native))
        audit = json.loads(self._files[f'{name}.json'])
        active = audit['active']
        if (audit['donor_law'] != law or len(active) != len(set(active))
                or any(type(i) is not int or not 0 <= i < len(native) for i in active)):
            raise ValueError(f'Invalid bank metadata for {name}')
        fixed = np.ones(len(native), dtype=bool)
        fixed[active] = False
        if not np.array_equal(rows['anchors'][0], native) or any(
                np.any(bank[:, fixed] != native[fixed]) or bank.min() < 0 or bank.max() >= self.device['vocabulary']
                for bank in rows.values()):
            raise ValueError(f'Bank rows do not match native input for {name}')
        return rows, audit

    def partition(self, case_id, profile, law, grouping):
        name = f'cases/{case_id}/partitions/{profile}-{law}-{grouping}.json'
        partition = json.loads(self._files[name])
        groups = tuple(tuple(group) for group in partition['groups'])
        active = set(json.loads(self._files[f'cases/{case_id}/banks/{profile}-{law}.json'])['active'])
        members = [i for group in groups for i in group]
        if not all(groups) or len(members) != len(set(members)) or not set(members) <= active:
            raise ValueError(f'Invalid reference partition for {name}')
        return groups, partition['audit']


def open_reference(path):
    """Open and verify a completed study directory or compact reference archive."""
    path = Path(path).resolve()
    if path.is_dir():
        plan = json.loads(_file_bytes(path, 'plan.json'))
        cases, names = _layout(plan)
        files = {name: _file_bytes(path, name) for name in names}
    else:
        files = _archive_files(path)
        if 'plan.json' not in files:
            raise ValueError('Missing plan.json in reference archive')
        plan = json.loads(files['plan.json'])
        cases, names = _layout(plan)
        if files.keys() != names:
            raise ValueError('Reference archive contents do not match the study plan')
    return FullReference(files, plan, cases)


def export_reference(source, destination):
    """Atomically write a portable input bundle without model-query arrays or logs."""
    reference = open_reference(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        scratch = Path(handle.name)
        try:
            with GzipFile(filename='', fileobj=handle, mode='wb', mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w|') as archive:
                    for name, payload in sorted(reference._files.items()):
                        member = tarfile.TarInfo(name)
                        member.size = len(payload)
                        archive.addfile(member, BytesIO(payload))
            handle.close()
            scratch.replace(destination)
        finally:
            scratch.unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(export_reference(args.source, args.destination))
