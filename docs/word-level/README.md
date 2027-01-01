# Word-level OCR and ALTO export

The word-level workflow adds coordinates to an existing transcription. For example, dots.mocr produces page JSON containing text and paragraph bounding boxes, and Kraken aligns that text to words in the original scan.

The saved OCR JSON remains the source of the transcription and paragraph geometry. Alignment produces an in-memory `PageAlignment`. The ALTO exporter combines it with the original text to produce word-level XML. No intermediate word-level JSON file is created.

## Running the exporter

Install the optional Kraken dependencies and export saved OCR results against their original scans.

```sh
uv sync --locked --extra kraken
uv run --extra kraken alto --input ./ocr --images ./scans --output ./alto \
    --device cuda --on-invalid-box drop-box
```

By default, the ALTO command produces paragraph-level XML. Supplying `--images` enables word-level alignment. Kraken runs on CPU by default and supports CUDA. Use `--workers` for concurrent page processing and `--resume` to skip completed outputs. See the [README](../../README.md#word-boxes-with-kraken) for detailed installation, input pairing and resource configuration.

## How alignment works

For each page, the exporter performs the following steps.

1. Load and validate the saved OCR JSON and the matching image. Filter invalid paragraph boxes according to the selected geometry policy.
2. Crop each retained text block independently, without padding. Kraken's BLLA segmenter detects lines and their boundaries within the crop.
3. Kraken's PP-OCRv6 Medium recognizer reads the lines. A text matcher uses those readings to assign the original OCR words to the detected lines.
4. Perform forced alignment between the assigned transcription and the recognition model's character scores. This locates characters along the line, from which the exporter derives word boxes.
5. Translate the coordinates from the crop to the original page. Validate the resulting word boxes against their containing block.
6. Serialize the original text and the word coordinates into ALTO XML.

Recognition and forced alignment reuse the same underlying CTC recognition model. The optional [recognition reuse](recognition-reuse.md) mode retains the first inference's scores to avoid repeating the neural network calculation.

## Alignment data and fallback

`PageAlignment` is a sparse mapping. Block numbers start at one and correspond to the original `ParseResult.cells` order. Within each block, word indices start at zero and use the order returned by `text.split()`. Boxes use `(left, top, right, bottom)` in original page pixels.

For example, this alignment locates the first and fourth words in the first block.

```python
alignment = {
    1: {
        0: (10, 30, 45, 55),
        3: (200, 30, 265, 55),
    }
}
```

Word-level ALTO always produces one `String` per source word, including words without a usable box. Missing, invalid or out-of-paragraph word boxes receive the original paragraph coordinates and the `paragraph-fallback` tag. The tag describes the precision of the coordinates, so a consumer can distinguish located words from fallback positions.

The initial geometry policy determines which paragraphs survive. With `drop-document`, an invalid paragraph box drops the entire page's export. With `drop-box`, only invalid blocks and their text are removed.

## Components and extension points

| Component | Purpose |
|---|---|
| [Page result](../../ocr_toolkit/models/result.py) | The saved transcription and paragraph-level layout. |
| [Geometry](../../ocr_toolkit/geometry.py) | Validation and filtering of paragraph boxes. |
| [Kraken aligner](../../ocr_toolkit/alignment/kraken.py) | Model loading, line recognition, forced alignment and conversion to page coordinates. |
| [Matching](../../ocr_toolkit/alignment/matching.py) | Assignment of source words to recognized lines and extraction of word boxes. |
| [Alignment result](../../ocr_toolkit/alignment/result.py) | The sparse word-coordinate representation and fallback rules. |
| [ALTO exporter](../../ocr_toolkit/exporters/alto.py) | Image pairing and serialization of the original text with alignment results. |
| [Shared export infrastructure](../../ocr_toolkit/exporters/common.py) | File discovery, scheduling, resumability and outcome reporting for offline exports. |

The Python API accepts existing alignments through `to_alto_xml(result, source_image_filename=..., alignment=...)`. This allows another alignment approach to supply word boxes without changing ALTO serialization. Adding another batch alignment backend or a word-level JSON exporter would require integrating it with this data contract.

## Current limitations

- Alignment depends on the quality of the original transcription and on Kraken's evidence for locating its characters. Hallucinated words may be assigned incorrect coordinates.
- Words split across multiple lines can be difficult to locate with a single rectangular word box.
- Paragraphs that overlap in the original OCR can produce overlapping word boxes. Geometry filtering does not deduplicate overlapping content.
- Sideways text is not currently rotated before alignment (see the [repository notes](../../notes.md#rotated-text)).

Word boxes are estimates. Agreement between alignment methods measures consistency, while assessing localization accuracy requires verified word-level ground truth.

## Further reading

- [Recognition reuse](recognition-reuse.md) explains the optimization, records the performance evaluation and includes visual comparisons of changed word boxes.
- [Word-level ALTO Python API](../../README.md#word-level-alto-with-paragraph-fallback) documents the alignment mapping with a complete example.
