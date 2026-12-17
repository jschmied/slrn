import torch

from data.manifests import training_samples
from eval.state_memory import cache_bytes
from slrn.model import ToyModel


@torch.no_grad()
def test_cache_bytes_on_cpu():
    torch.manual_seed(0)
    model = ToyModel("D1", "A-K", "P1").eval()
    samples = list(training_samples("A-K", seed=0, count=2))
    inputs = {k: torch.stack([s.public()[k] for s in samples]) for k in ("kind", "key", "value", "lag")}
    _, cache = model(**inputs)
    state, kv = cache_bytes(cache, 2)
    assert state == [1024, 1024]
    assert all(b > 0 for b in kv)
    _, cache = ToyModel("T1", "A-K", "P1").eval()(**inputs)
    assert cache_bytes(cache, 2)[0] == [0, 0]
