"""Connect token interventions and independent grouping calibration to the runner."""

from pathlib import Path
import os
import numpy as np
import torch

from interventions import DonorSampler, WordNet, agreed_partition, calibrate_pairs, corpus_frequencies


CALIBRATED = {'agreed', 'agreed_potential', 'agreed_adjacent', 'agreed_semantic', 'random_matched'}


def wordnet_path():
    for directory in os.environ.get('NLTK_DATA', '').split(os.pathsep):
        path = Path(directory) / 'corpora' / 'wordnet.zip'
        if directory and path.is_file():
            return path
    raise FileNotFoundError('Set NLTK_DATA to the external lexicon directory created by assets.py')


class ExperimentInterventions:
    def __init__(self, model, data_dir):
        import spacy

        self.nlp = spacy.load('en_core_web_sm')
        self.embeddings = model.model.get_input_embeddings().weight.detach()
        tokenizer, vocab = model.tokenizer, model.vocab
        self.sampler = DonorSampler(
            tokenizer, corpus_frequencies(tokenizer, data_dir / 'wikitext_train.parquet', vocab_size=vocab),
            context_alternatives=WordNet(wordnet_path()),
        )

    def prepare(self, formatted, profile, seed):
        return self.sampler.prepare(
            formatted.text, editable_span=formatted.mutable_span,
            max_positions=profile['max_positions'], nlp=self.nlp,
        )

    def bank(self, prepared, law, profile, seed):
        rows, audit = self.sampler.banks(
            prepared, law, seed=seed, anchors=profile['anchors'],
            holdout=profile['holdout'], calibration=profile['calibration'], fraction=profile['fraction'],
        )
        return rows, audit | {'seed': seed, 'eligible': prepared.eligible, 'active': prepared.active}

    def groups(self, prepared, calibration_rows, grouping, evaluate, seed, guard, batch_size, calibrated=None):
        extra = {}
        if grouping in CALIBRATED and calibrated is None and len(prepared.active) > 1:
            calibrated = calibrate_pairs(calibration_rows, prepared.active, evaluate, batch_size=batch_size,
                                         guard=guard)
        if grouping in CALIBRATED and calibrated is None:
            groups = tuple((index,) for index in prepared.active)
        elif grouping == 'agreed_semantic':
            active_ids = prepared.ids[list(prepared.active)]
            indices = torch.as_tensor(active_ids, device=self.embeddings.device)
            vectors = self.embeddings.index_select(0, indices).float().cpu().numpy()
            normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            similarity = normalized @ normalized.T
            scores = np.asarray(calibrated['strength']) * (.25 + .75 * similarity.clip(0, 1))
            groups = agreed_partition(prepared.active, calibrated | {'strength': scores}, seed=seed)
            extra['embedding_cosine'] = similarity
        else:
            groups = self.sampler.partition(prepared, grouping, calibrated=calibrated, seed=seed)
        return groups, dict(method=grouping, calibration=calibrated, seed=seed, **extra)
