"""Pinned checkpoints used by the token decomposition study."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    hub_id: str
    revision: str
    model_type: str
    weights: dict[str, str]

    def manifest(self):
        return dict(model=self.hub_id, revision=self.revision, weights=self.weights)


MODELS = {
    'qwen': ModelSpec(
        'qwen', 'Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17', 'qwen3_5',
        {'model.safetensors-00001-of-00001.safetensors':
         '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'},
    ),
    'gemma': ModelSpec(
        'gemma', 'google/gemma-4-E2B-it', '4adf15748de9e1a0097b6274cee9c15836c41c37', 'gemma4',
        {'model.safetensors': '2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550'},
    ),
    'llama': ModelSpec(
        'llama', 'meta-llama/Llama-3.2-1B-Instruct', '9213176726f574b556790deb65791e0c5aa438b6', 'llama',
        {'model.safetensors': '1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f'},
    ),
}
# The original three-model design iterates MODELS when reading historical results.
# Keep that panel fixed, and resolve additional checkpoints only when requested.
PAPER_MODELS = ('qwen2b', 'llama', 'gemma-base')
CHECKPOINTS = {
    **MODELS,
    'qwen2b': ModelSpec(
        'qwen2b', 'Qwen/Qwen3.5-2B', '15852e8c16360a2fea060d615a32b45270f8a8fc', 'qwen3_5',
        {'model.safetensors-00001-of-00001.safetensors':
         'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'},
    ),
    'gemma-base': ModelSpec(
        'gemma-base', 'google/gemma-4-E2B', '433813a669639fd7eaa83155828e9000ed357d53', 'gemma4',
        {'model.safetensors': '76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57'},
    ),
}
MODEL_NAMES = (*CHECKPOINTS, *(spec.hub_id for spec in CHECKPOINTS.values()))


def get_model(name):
    if name in CHECKPOINTS:
        return CHECKPOINTS[name]
    for spec in CHECKPOINTS.values():
        if name == spec.hub_id:
            return spec
    raise ValueError(f'Unsupported study model {name!r}. Choose from {", ".join(CHECKPOINTS)}.')
