import math

import numpy as np
import pytest
import torch

from sample_efficiency import metrics as M
from sample_efficiency.data import TokenStream, val_batches
from sample_efficiency.evaluate import compare, evaluate, eval_steps, format_report
from sample_efficiency.baseline import make_baseline
from sample_efficiency.examples.bigram import make_bigram


def test_tokens_to_target_log_interp():
    t = [0, 100, 10_000]
    l = [8.0, 4.0, 2.0]
    assert M.tokens_to_target(t, l, 4.0) == 100
    assert M.tokens_to_target(t, l, 3.0) == pytest.approx(1000, rel=1e-6)
    assert M.tokens_to_target(t, l, 1.0) is None
    assert M.tokens_to_target(t, l, 6.0) == pytest.approx(50)


def test_power_law_recovers_params():
    t = np.geomspace(1e3, 1e7, 20)
    l = 1.2 + 30 * t ** -0.3
    fit = M.fit_power_law(t, l)
    assert fit["alpha"] == pytest.approx(0.3, rel=0.05)
    assert fit["E"] == pytest.approx(1.2, abs=0.02)


def test_data_multiplier_for_shifted_curve():
    t = np.geomspace(1e3, 1e7, 30)
    base = {"tokens": t, "bpb": 1.0 + 30 * t ** -0.3}
    model = {"tokens": t, "bpb": 1.0 + 30 * (4 * t) ** -0.3}  # 4x more data-efficient
    mult = M.data_multipliers(model, base, [2.0, 1.5])
    for v in mult.values():
        assert v == pytest.approx(4.0, rel=0.05)


def test_stream_unique_then_repeats():
    data = np.random.default_rng(0).integers(0, 256, 1000).astype(np.uint8)
    s = TokenStream(data, batch_size=4, seq_len=10, seed=0)
    seen = set()
    while s.epoch == 0 and s.tokens_seen < s.n_windows * 10 - 40:
        x, y = s.next_batch()
        assert x.shape == (4, 10)
        assert torch.equal(x[:, 1:], y[:, :-1])
        for row in x:
            key = tuple(row.tolist())
            assert key not in seen
            seen.add(key)
    limited = TokenStream(data, 4, 10, 0, unique_limit=80)
    for _ in range(10):
        limited.next_batch()
    assert limited.unique_tokens == 80 and limited.tokens_seen == 400


def test_eval_steps_end_at_budget():
    s = eval_steps(100, 8)
    assert s[0] == 0 and s[-1] == 100 and s == sorted(set(s))


@pytest.fixture
def corpus(tmp_path):
    rng = np.random.default_rng(0)
    words = [b"the ", b"cat ", b"sat ", b"on ", b"a ", b"mat. ", b"dog ", b"ran\n"]
    text = b"".join(words[i] for i in rng.integers(0, len(words), 40_000))
    p = tmp_path / "toy.txt"
    p.write_bytes(text)
    return str(p)


def test_end_to_end(corpus, tmp_path):
    kw = dict(corpus=corpus, budget_tokens=40_000, seeds=[0, 1], batch_size=8, seq_len=32,
              n_evals=6, val_windows=32, device="cpu", verbose=False)
    big = evaluate(make_bigram, name="bigram", **kw)
    gpt = evaluate(lambda c: make_baseline(c, d_model=32, n_layer=1, n_head=2, lr=3e-3),
                   name="gpt", out_path=str(tmp_path / "gpt.json"), **kw)
    assert big["mean_curve"]["bpb"][0] == pytest.approx(math.log2(256), abs=0.01)
    assert big["summary"]["final_bpb"] < 3.0
    assert gpt["summary"]["final_bpb"] < gpt["mean_curve"]["bpb"][0]
    c = compare(gpt, big)
    assert "data_multiplier_geomean" in c
    print(format_report(gpt, c))
