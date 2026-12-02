from types import SimpleNamespace

import numpy as np

from interventions import DonorSampler


def test_donors_exclude_backend_special_ids_without_named_aliases():
    class Tokenizer:
        all_special_ids = [0]
        added_tokens_decoder = {
            1: SimpleNamespace(special=True),
            5: SimpleNamespace(special=False),
        }

        def get_vocab(self):
            return dict(bos=0, reserved=1, space=2, dot=3, question=4, added_word=5,
                        **{'<unused10>': 6, '<glitch_pruned_249788>': 7})

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {' ': [2], ' .': [3], ' ?': [4], ' _': [1]}.get(text, [1, 2])

    sampler = DonorSampler(Tokenizer(), np.ones(8))

    assert sampler.valid == {2, 3, 4, 5}
    assert sampler.mask_ids.tolist() == [2, 3, 4]
    assert sampler.ids.tolist() == sampler.zipf_ids.tolist() == [2, 3, 4, 5]
