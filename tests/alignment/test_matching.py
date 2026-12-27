"""Keep source word identities through line assignment and forced decoding."""

from unittest.mock import MagicMock

from ocr_toolkit.alignment.matching import assign_lines, word_boxes


def test_assign_lines_uses_folded_matching_and_only_fills_internal_gaps():
    words = "¿ Está … AQUÍ ! el año ?".split()
    assert assign_lines(words, ["esta aqui", "", "el ANO"]) == [[1, 2, 3], [], [5, 6]]
    assert assign_lines(words, ["", "..."]) == [[], []]
    assert assign_lines(words, []) == []


def test_recover_indices_when_unsupported_words_disappear():
    record = MagicMock(prediction="cafe\u0301  un un")
    record.__getitem__.side_effect = [
        ("cafe\u0301", [(4, 9), (8, 2), (1, 4)], 0.9),
        ("un", (), 0),
        ("un", [(20, 2), (30, 7)], 0.9),
    ]
    assert word_boxes(["other", "café", "☃", "un", "un"], [1, 2, 3, 4], record) == {
        1: (1, 2, 8, 9),
        4: (20, 2, 30, 7),
    }
    assert [call.args[0] for call in record.__getitem__.call_args_list] == [
        slice(0, 5),
        slice(7, 9),
        slice(10, 12),
    ]


def test_forced_output_must_match_source_word_including_punctuation():
    record = MagicMock(prediction="ano dos.")
    assert word_boxes(["año", "dos"], [0, 1], record) == {}
    record.__getitem__.assert_not_called()
