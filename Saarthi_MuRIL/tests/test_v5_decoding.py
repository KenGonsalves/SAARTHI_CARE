"""Constrained decoding must preserve source spans and reject unsafe paths."""
import pytest
import torch

from v5_decoding import decode_spans, viterbi_tags

LABELS = ("O", "B-MEDICINE", "I-MEDICINE", "B-TIME", "I-TIME")


def test_initial_inside_tag_and_cross_label_inside_are_forbidden():
    logits = torch.tensor([[0., 4., 20., -40., -4.], [0., 0., 6., -4., 20.]])
    result = viterbi_tags(logits, [(0, 4), (5, 7)], [0, 1], LABELS)
    assert result == [1, 2]


def test_wordpiece_continuation_cannot_change_label_or_start_midword():
    logits = torch.tensor([[0., 9., -4., 0., 0.], [0., 0., 8., 10., 10.]])
    assert viterbi_tags(logits, [(0, 3), (3, 6)], [0, 0], LABELS) == [1, 2]
    logits = torch.tensor([[9., 0., 0., 0., 0.], [0., 10., 0., 0., 0.]])
    assert viterbi_tags(logits, [(0, 3), (3, 6)], [0, 0], LABELS) == [0, 0]


def test_subwords_reconstruct_unicode_without_rewriting_text():
    text = "गोळी 500mg,"
    offsets = [(0, 0), (0, 4), (5, 8), (8, 10), (10, 11), (0, 0)]
    logits = torch.full((6, len(LABELS)), -8.)
    logits[:, 0] = 0.
    logits[1, 1] = 8.
    logits[2:4, 2] = 8.
    spans = decode_spans(text, offsets, [None, 0, 1, 1, 2, None], logits, LABELS)
    assert len(spans) == 1
    assert spans[0]["text"] == "गोळी 500mg"
    assert text[spans[0]["start"]:spans[0]["end"]] == spans[0]["text"]
    assert 0.99 < spans[0]["confidence"] <= 1.


def test_confidence_can_use_unmasked_emissions():
    raw = torch.tensor([[0., 2., 0., 3., 0.]])
    masked = raw.clone(); masked[:, 3:] = -torch.inf
    span = decode_spans("pill", [(0, 4)], [0], masked, LABELS, confidence_logits=raw)[0]
    assert span["confidence"] == pytest.approx(float(raw.softmax(-1)[0, 1]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_emissions_are_rejected(bad):
    with pytest.raises(ValueError, match="finite|NaN"):
        viterbi_tags(torch.full((1, 5), bad), [(0, 4)], [0], LABELS)


def test_impossible_path_and_invalid_offsets_fail_closed():
    with pytest.raises(ValueError, match="legal"):
        viterbi_tags(torch.full((1, 5), -torch.inf), [(0, 4)], [0], LABELS)
    with pytest.raises(ValueError, match="offset"):
        decode_spans("a", [(0, 4)], [0], torch.zeros(1, 5), LABELS)


def test_only_special_tokens_return_no_spans():
    assert viterbi_tags(torch.zeros(2, 5), [(0, 0)] * 2, [None] * 2, LABELS) == [-100, -100]
    assert decode_spans("", [(0, 0)], [None], torch.zeros(1, 5), LABELS) == []
