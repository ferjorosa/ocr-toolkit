"""Word-level ALTO preserves source text, block IDs and paragraph fallbacks."""

from xml.etree import ElementTree as ET

import pytest

from ocr_toolkit import ParseResult
from ocr_toolkit.exporters import to_alto_xml

NS = {"a": "http://www.loc.gov/standards/alto/ns-v3#"}
BOX = (10, 20, 280, 140)
WORD = (15, 30, 45, 55)


def page(text: str) -> ParseResult:
    return ParseResult(
        cells=[{"text": text, "bbox": list(BOX), "category": "Text"}],
        raw_response="",
        filtered=False,
        finish_reason="stop",
        page_width=300,
        page_height=200,
        model_id="dots.mocr",
    )


def render(result, alignment, **options):
    xml = to_alto_xml(
        result, source_image_filename="scan.jpg", alignment=alignment, **options
    )
    assert xml is not None
    return ET.fromstring(xml)


def corners(node):
    x, y, w, h = (float(node.get(k)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    return (x, y, x + w, y + h)


def transcription(line):
    return "".join(
        " " if node.tag == f"{{{NS['a']}}}SP" else node.attrib["CONTENT"]
        for node in line
    )


def test_partial_alignment_tags_each_unmatched_word_separately():
    result = page("En el año 1654")
    before = result.to_dict()
    last = (200, 30, 265, 55)
    root = render(result, {1: {3: last, 0: WORD}})
    tag = root.find("a:Tags/a:OtherTag", NS)
    assert tag is not None and tag.get("ID") == "paragraph-fallback"
    line = root.find(".//a:TextLine", NS)
    assert transcription(line) == "En el año 1654"
    strings = line.findall("a:String", NS)
    assert [s.get("CONTENT") for s in strings] == ["En", "el", "año", "1654"]
    assert [corners(s) for s in strings] == [WORD, BOX, BOX, last]
    assert [s.get("TAGREFS") for s in strings] == [
        None,
        tag.get("ID"),
        tag.get("ID"),
        None,
    ]
    assert result.to_dict() == before


def test_repeated_words_are_located_by_index_with_fallback_at_both_ends():
    root = render(page("de de de"), {1: {1: WORD}})
    line = root.find(".//a:TextLine", NS)
    assert transcription(line) == "de de de"
    assert [corners(s) for s in line.findall("a:String", NS)] == [BOX, WORD, BOX]


@pytest.mark.parametrize("text", ["Café & té", "  En  el\taño\n1654.  ", "á\x00 x <y>"])
def test_full_alignment_emits_clean_words_and_separate_spaces(text):
    boxes = {i: (10 + i * 30, 20, 35 + i * 30, 60) for i in range(len(text.split()))}
    root = render(page(text), {1: boxes})
    line = root.find(".//a:TextLine", NS)
    expected = text.replace("\x00", "").split()
    strings = line.findall("a:String", NS)
    assert [s.get("CONTENT") for s in strings] == expected
    assert transcription(line) == " ".join(expected)
    assert root.find("a:Tags", NS) is None
    assert not line.findall("a:String[@TAGREFS]", NS)
    assert [corners(s) for s in strings] == list(boxes.values())


def test_xml_sanitization_does_not_shift_word_indices():
    root = render(page("Uno \x00 dos"), {1: {2: WORD}})
    line = root.find(".//a:TextLine", NS)
    assert transcription(line) == "Uno dos"
    assert [corners(s) for s in line.findall("a:String", NS)] == [BOX, WORD]


@pytest.mark.parametrize(
    "box",
    [
        None,
        (15, 30, 15, 35),
        (9, 20, 40, 50),
        (25, 30, 20, 50),
        (15, 30, float("nan"), 50),
    ],
)
def test_missing_or_unusable_word_geometry_keeps_the_whole_transcription(box):
    root = render(page("Uno dos"), {1: {0: box}})
    strings = root.findall(".//a:String", NS)
    assert [s.get("CONTENT") for s in strings] == ["Uno", "dos"]
    assert all(s.get("TAGREFS") == "paragraph-fallback" for s in strings)
    assert all(corners(s) == BOX for s in strings)


def test_omitting_alignment_preserves_legacy_paragraph_output():
    result = page("Uno dos")
    root = render(result, None)
    assert root.find("a:Tags", NS) is None
    assert root.find(".//a:String", NS).attrib == {
        "CONTENT": "Uno dos",
        "HPOS": "10",
        "VPOS": "20",
        "WIDTH": "270",
        "HEIGHT": "120",
    }
    fallback = render(result, {}).findall(".//a:String", NS)
    assert [s.get("CONTENT") for s in fallback] == ["Uno", "dos"]
    assert all(s.get("TAGREFS") == "paragraph-fallback" for s in fallback)


@pytest.mark.parametrize("text", ["de de de", "  En  el\taño\n1654.  ", "á\x00 x <y>"])
def test_unmatched_paragraph_keeps_each_source_word_in_its_own_string(text):
    line = render(page(text), {}).find(".//a:TextLine", NS)
    clean = text.replace("\x00", "").split()
    assert transcription(line) == " ".join(clean)
    strings = line.findall("a:String", NS)
    assert [s.attrib["CONTENT"] for s in strings] == clean
    assert all(corners(s) == BOX for s in strings)
    assert all(s.get("TAGREFS") == "paragraph-fallback" for s in strings)


def test_blank_block_has_no_word_boxes():
    assert not render(page("  \t\n"), {}).findall(".//a:String", NS)


@pytest.mark.parametrize(
    "alignment",
    [
        {0: {}},
        {2: {}},
        {1: {-1: WORD}},
        {1: {2: WORD}},
        {1: {True: WORD}},
        {1: {"0": WORD}},
    ],
)
def test_invalid_source_references_are_rejected(alignment):
    with pytest.raises(ValueError):
        render(page("Uno dos"), alignment)


def test_filtering_preserves_block_numbers_and_table_structure():
    payload = page("dropped").to_dict()
    payload["cells"][0]["bbox"] = [-1, 0, 10, 10]
    payload["cells"].extend(
        [
            {"category": "Table", "text": "Uno dos", "bbox": list(BOX)},
            {"category": "Picture", "text": "ignored", "bbox": [10, 150, 20, 180]},
        ]
    )
    result = ParseResult.from_dict(payload)
    alignment = {2: {0: WORD}}
    assert (
        to_alto_xml(result, source_image_filename="scan.jpg", alignment=alignment)
        is None
    )
    root = render(result, alignment, on_invalid_box="drop-box")
    line = root.find(".//a:ComposedBlock[@ID='B2']/a:TextBlock/a:TextLine", NS)
    assert line is not None
    assert transcription(line) == "Uno dos"
    assert [corners(s) for s in line.findall("a:String", NS)] == [WORD, BOX]
    assert root.find(".//a:Illustration[@ID='B3']", NS) is not None
    assert len(root.findall(".//a:String", NS)) == 2
