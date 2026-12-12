"""Fetch pinned checkpoints, benchmarks and external donor resources."""

from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import shutil
import tempfile
from urllib.request import urlopen
from urllib.error import URLError

from dataset import DATASETS, fetch_datasets, source_manifest
from models import MODEL_NAMES, get_model


REQUIRED = ('config.json', 'tokenizer.json', 'tokenizer_config.json')
CHECKPOINT_METADATA = (*REQUIRED, 'generation_config.json', 'special_tokens_map.json',
                       'model.safetensors.index.json', 'vocab.json', 'merges.txt',
                       'processor_config.json', 'preprocessor_config.json',
                       'video_preprocessor_config.json', 'chat_template.jinja')
WIKITEXT_SHA = 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'
WIKITEXT_URL = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'
               'train-00000-of-00001.parquet')
WORDNET_SHA = 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
WORDNET_URLS = (
    'https://www.nltk.org/nltk_data/packages/corpora/wordnet.zip',
    'https://nltk.github.io/nltk_data/packages/corpora/wordnet.zip',
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_file(url, path, sha):
    if path.exists() and digest(path) == sha:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
        try:
            with urlopen(url, timeout=120) as remote:
                shutil.copyfileobj(remote, handle)
            handle.close()
            if digest(scratch) != sha:
                raise ValueError(f'Checksum failed for {path.name}')
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def checkpoint_info(model_dir, requested=None, *, verify_weights=True):
    """Check a local snapshot against the registry and return its provenance."""
    manifest = model_dir / 'revision.json'
    if not manifest.is_file():
        raise ValueError(f'{model_dir} has no revision manifest. Prepare the checkpoint with assets.py.')
    recorded = json.loads(manifest.read_text())
    spec = get_model(requested or recorded.get('model'))
    if any(recorded.get(name) != value for name, value in spec.manifest().items()):
        raise ValueError(f'Local checkpoint does not match the pinned {spec.hub_id} revision')
    if not all((model_dir / name).is_file() for name in (*REQUIRED, *spec.weights)):
        raise ValueError(f'Checkpoint files are incomplete in {model_dir}')
    files = {name: digest(model_dir / name) for name in CHECKPOINT_METADATA
             if (model_dir / name).is_file()}
    if 'files' in recorded and recorded['files'] != files:
        raise ValueError(f'Checkpoint configuration or tokenizer files changed in {model_dir}')
    if verify_weights:
        for name, sha in spec.weights.items():
            if digest(model_dir / name) != sha:
                raise ValueError(f'Checksum failed for {model_dir / name}')
    return spec, spec.manifest() | {'files': files}


def checkpoint_path(work_dir, model_key, *, download=False):
    """Find a prepared, pinned checkpoint, including previously named local folders."""
    spec = get_model(model_key)
    directory = Path(work_dir) / 'models'
    canonical = directory / spec.slug
    for folder in dict.fromkeys([canonical, *sorted(directory.glob('*'))]):
        manifest = folder / 'revision.json'
        if manifest.is_file():
            try:
                saved = json.loads(manifest.read_text())
            except json.JSONDecodeError:
                if folder == canonical:
                    raise ValueError(f'Invalid checkpoint manifest: {manifest}') from None
                continue
            if not isinstance(saved, dict):
                if folder == canonical:
                    raise ValueError(f'Invalid checkpoint manifest: {manifest}')
                continue
            if (saved.get('model'), saved.get('revision')) == (spec.hub_id, spec.revision):
                return folder
    if download:
        prepare_model(canonical, spec)
        return canonical
    raise FileNotFoundError(f'No prepared {spec.hub_id} at {spec.revision} in {directory}')


def prepare_model(model_dir, spec):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    manifest = model_dir / 'revision.json'
    if manifest.is_file():
        checkpoint_info(model_dir, spec.slug, verify_weights=False)
        return
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.is_file():
            checkpoint_info(model_dir, spec.slug, verify_weights=False)
            return
        try:
            snapshot_download(
                spec.hub_id, revision=spec.revision, local_dir=model_dir,
                allow_patterns=[*CHECKPOINT_METADATA, *spec.weights, 'LICENSE*', 'USE_POLICY.md'],
            )
        except GatedRepoError as error:
            raise RuntimeError(
                f'Access to {spec.hub_id} is gated. Request access at '
                f'https://huggingface.co/{spec.hub_id} and run hf auth login '
                'or provide HF_TOKEN in the environment.'
            ) from error
        if not all((model_dir / name).is_file() for name in REQUIRED):
            raise ValueError(f'Downloaded checkpoint is missing tokenizer or configuration files in {model_dir}')
        for name, expected in spec.weights.items():
            if digest(model_dir / name) != expected:
                raise ValueError(f'Checksum failed for {model_dir / name}')
        files = {name: digest(model_dir / name) for name in CHECKPOINT_METADATA
                 if (model_dir / name).is_file()}
        with tempfile.NamedTemporaryFile(mode='w', dir=model_dir, delete=False) as handle:
            scratch = Path(handle.name)
            try:
                json.dump(spec.manifest() | {'files': files}, handle, indent=2)
                handle.write('\n')
                handle.close()
                scratch.replace(manifest)
            finally:
                scratch.unlink(missing_ok=True)


def prepare_data(data_dir, lexicon_dir):
    wordnet = lexicon_dir / 'corpora/wordnet.zip'
    wikitext = data_dir / 'wikitext_train.parquet'
    benchmarks_ready = all((data_dir / spec.filename).is_file() for spec in DATASETS.values())
    if not (benchmarks_ready and wikitext.is_file() and digest(wikitext) == WIKITEXT_SHA
            and all(spec['matches_pinned_source'] for spec in source_manifest(data_dir).values())):
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / '.prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fetch_datasets(data_dir)
            fetch_file(WIKITEXT_URL, wikitext, WIKITEXT_SHA)
    if wordnet.is_file() and digest(wordnet) == WORDNET_SHA:
        return
    lexicon_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    wordnet.parent.mkdir(mode=0o700, exist_ok=True)
    failures = []
    for url in WORDNET_URLS:
        try:
            fetch_file(url, wordnet, WORDNET_SHA)
            return
        except (URLError, ValueError) as error:
            failures.append(f'{url} ({error})')
    raise RuntimeError('Could not fetch the pinned WordNet archive: ' + ', '.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_NAMES, default='qwen')
    for name in ('data-dir', 'model-dir', 'lexicon-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    prepare_model(args.model_dir, get_model(args.model))
    prepare_data(args.data_dir, args.lexicon_dir)


if __name__ == '__main__':
    main()
