import json
import pandas as pd
import pytest
from frontier_store import save
from merge_deletion_tables import merge
from models import PAPER_MODELS, get_model


def test_merge_keeps_models_separate_and_rejects_mismatched_panels(tmp_path):
    base = tmp_path / 'runs/deletion-tradeoff-v1'
    for name in PAPER_MODELS:
        root = base/name
        spec = get_model(name)
        save(root/'clock.json', {'status':'complete'})
        save(root/'report/counts.json', {'model':spec.hub_id,'revision':spec.revision,'manifest_sha256':'test-panel'})
        pd.DataFrame({'method':['centered','proxyshap'], 'budget':[128,128]}).to_csv(
            root/'report/publication_reconstruction.csv', index=False)
    out = merge(tmp_path)
    assert len(pd.read_csv(out/'publication_reconstruction.csv').model.unique()) == 3
    path = base/'llama/report/counts.json'
    save(path, json.loads(path.read_text()) | {'manifest_sha256':'other-panel'})
    with pytest.raises(ValueError, match='panels differ'):
        merge(tmp_path)
