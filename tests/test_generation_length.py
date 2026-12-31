import pytest
import torch
from mdramp.batched_sample import draw
from mdramp.release_cli import parser
from src.generation.policy import EOS


class ForcedTokens(torch.nn.Module):
    def __init__(self, prefer_stop):
        super().__init__()
        self.prefer_stop = prefer_stop

    def forward(self, tokens):
        logits = torch.zeros((*tokens.shape, 24))
        logits[..., 0] = 100
        logits[..., EOS] = 200 if self.prefer_stop else -100
        return logits


@pytest.mark.parametrize("prefer_stop", [True, False])
@pytest.mark.parametrize("args,expected", [
    ([], (13, 13)),
    (["--min-length", "10", "--max-length", "50"], (10, 50)),
    (["--min-length", "17", "--max-length", "17"], (17, 17)),
])
def test_length_at_both_decoding_boundaries(args, expected, prefer_stop):
    cfg = parser().parse_args(["generate", "--model", "fixture.json", *args])
    peptides = draw(ForcedTokens(prefer_stop), 3, "cpu", 2, .9, 1.,
                    min_length=cfg.min_length, max_length=cfg.max_length)
    assert [len(s) for s in peptides] == [expected[0 if prefer_stop else 1]] * 3


@pytest.mark.parametrize("bounds", [(9, 13), (14, 13), (13, 51)])
def test_invalid_interval_rejected_before_model_access(bounds):
    with pytest.raises(ValueError, match="min-length"):
        draw(None, 1, "cpu", 1, 1., 1., min_length=bounds[0], max_length=bounds[1])
