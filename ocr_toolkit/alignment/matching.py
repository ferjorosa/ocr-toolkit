"""Match original word indices to Kraken lines, then to forced character cuts."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

from rapidfuzz.distance import LCSseq, Levenshtein

from ocr_toolkit.alignment.result import BoundingBox


def _fold(parts: Sequence[str]) -> tuple[str, list[int]]:
    """Retain the source index of every character used in line matching."""
    chars = []
    indices = []
    for i, part in enumerate(parts):
        for char in unicodedata.normalize("NFD", part.casefold()):
            if char.isalnum():
                chars.append(char)
                indices.append(i)
    return "".join(chars), indices


def assign_lines(words: Sequence[str], readings: Sequence[str]) -> list[list[int]]:
    """Vote for a baseline per source word using one paragraph-wide edit path."""
    source, word_ids = _fold(words)
    prediction, line_ids = _fold(readings)
    votes: list[Counter[int]] = [Counter() for _ in words]
    for edit in Levenshtein.opcodes(source, prediction):
        if edit.tag in ("equal", "replace"):
            for offset in range(edit.src_end - edit.src_start):
                word = word_ids[edit.src_start + offset]
                line = line_ids[edit.dest_start + offset]
                votes[word][line] += 2 if edit.tag == "equal" else 1

    # Include missing words and punctuation only between anchors on the same line.
    assigned: list[list[int]] = [[] for _ in readings]
    for i, counts in enumerate(votes):
        if counts:
            line = counts.most_common(1)[0][0]
            indices = assigned[line]
            if indices:
                indices.extend(range(indices[-1] + 1, i))
            indices.append(i)
    return assigned


def word_boxes(
    words: list[str], indices: list[int], record: Any
) -> dict[int, BoundingBox]:
    """Recover exact source positions even if Kraken couldn't encode some words."""
    spans = list(re.finditer(r"\S+", record.prediction))
    source = [unicodedata.normalize("NFC", words[i]) for i in indices]
    aligned = [unicodedata.normalize("NFC", span.group()) for span in spans]
    boxes = {}
    for match in LCSseq.opcodes(source, aligned).as_matching_blocks():
        for offset in range(match.size):
            span = spans[match.b + offset]
            _, polygon, _ = record[span.start() : span.end()]
            if polygon:
                xs, ys = zip(*polygon, strict=True)
                boxes[indices[match.a + offset]] = (
                    int(min(xs)),
                    int(min(ys)),
                    int(max(xs)),
                    int(max(ys)),
                )
    return boxes
