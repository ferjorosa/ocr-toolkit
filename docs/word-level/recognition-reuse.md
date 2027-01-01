# Recognition reuse

Recognition reuse is an optional performance optimization for [word-level ALTO export](README.md). It avoids running the same Kraken recognition network twice on an assigned text line.

## Why recognition scores can be reused

Kraken's CTC (Connectionist Temporal Classification) recognition network produces a sequence of character prediction scores, called logits, for successive positions across a line image. The scores can support two different tasks.

- **Recognition** decodes the most likely text from the scores. The exporter uses this text to match the supplied paragraph transcription to the detected lines.
- **Forced alignment** uses the supplied line transcription and the same scores to find likely character positions. The character positions are then grouped into word boxes.

In the default implementation, Kraken performs recognition once to match the transcription to lines and runs recognition again on the assigned lines for forced alignment.

When reuse is enabled, the exporter saves the raw scores from the first pass on CPU along with each line image and its coordinate scale. Kraken's existing forced-alignment task receives those records during the second step, eliminating the second neural network inference. The retained records are local to the current paragraph and discarded afterward.

The implementation relies on the recognition and forced-alignment behavior of Kraken 7.3. Upgrades to Kraken or the recognition model should recheck the line scaling, record ordering and coordinate comparisons described below.

## Usage

Recognition reuse is disabled by default. Enable it by adding `--reuse-recognition` to the ALTO command.

```sh
uv run --extra kraken alto --input ./ocr --images ./scans --output ./alto-reuse \
    --device cuda --workers 8 --cuda-memory-limit-mib 2750 --reuse-recognition \
    --on-invalid-box drop-box --resume
```

For Python, pass `reuse_recognition=True` to `export_alto()` or `KrakenAligner()`. Use a fresh output directory when changing alignment mode. Resume trusts existing non-empty XML files, so an output directory containing two-pass results would otherwise mix the two modes.

## BVPB evaluation — January 1, 2027

The following measurements evaluate the production ALTO command using a fixed sample of 100 pages from the Biblioteca Virtual del Patrimonio Bibliográfico (BVPB), consisting of 50 manuscripts and 50 printed pages from 26 books. In all runs, the same saved dots.mocr results, original scans, tight paragraph crops and `drop-box` policy were used.

The test system had an NVIDIA RTX 5090 (32 GiB), Intel i9-14900KF, Python 3.12.8, Kraken 7.3 and PyTorch 2.14.0 with CUDA 13.0. These measurements include file discovery, model initialization, alignment, XML writing and worker shutdown. No warmup passes were excluded. GPU memory is the device-wide peak sampled every 250 ms.

### Throughput

| Mode | Workers | CUDA limit per worker | Elapsed | Pages/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Two pass | 8 | 2,750 MiB | 63.65 s | 1.57 | 24.5 GiB |
| Reuse | 8 | 2,750 MiB | 45.05 s | 2.22 | 21.8 GiB |
| Two pass | 10 | 2,250 MiB | 59.35 s | 1.68 | 24.4 GiB |
| Reuse | 10 | 2,250 MiB | 41.13 s | 2.43 | 24.4 GiB |

All four runs exported the 100 pages without failures. Recognition reuse increased end-to-end throughput by 41% with eight workers and 44% with ten. At 2.43 pages/s, two million similar pages would take approximately 9.5 days of continuous processing. Throughput on a different document distribution, hardware configuration or larger sample may vary.

### Word-coordinate comparison

Both two-pass runs reproduced the saved reference ALTO byte-for-byte. The two recognition-reuse runs produced identical XML files to each other.

| Metric | Two pass | Reuse |
|---|---:|---:|
| Source words after geometry filtering | 31,915 | 31,915 |
| Word-level boxes | 28,566 | 28,566 |
| Paragraph fallbacks | 3,349 | 3,349 |
| Word boxes with changed coordinates | — | 14 |

Recognition reuse preserved word order, transcription and word-level coverage. Of the 28,566 word rectangles, 28,552 (99.951%) stayed identical. The other 14 changed in position or size across 12 pages, with nine changes in printed pages and five in manuscripts.

The most plausible source of these differences is the use of recognition scores obtained in batches instead of those from individual line inference in the default forced-alignment pass. The median largest coordinate or dimension change was four pixels, and 12 of the differences were at most six pixels. The median intersection over union of the changed rectangles was 0.92.

### Visual comparison of all changed boxes

The following images show every changed rectangle in the evaluation sample, ordered by the largest coordinate change. The blue rectangle shows default two-pass alignment and the orange rectangle shows recognition reuse on the same scan. The word displayed above each pair comes from dots.mocr. Each row includes the original BVPB scan identifier and the document type.

![Recognition reuse comparison, changed word boxes 1–7.](images/recognition-reuse-comparison-1.png)

![Recognition reuse comparison, changed word boxes 8–14.](images/recognition-reuse-comparison-2.png)

In the largest difference (`autem`, 28 pixels), both rectangles appear to cover part of another printed word. The reused rectangle is narrower. In `falsissimum` (18 pixels), the reused rectangle extends farther right toward an adjacent ink mark. Very short words such as `et` can show large relative changes even when the absolute displacement is small.

Most of the remaining differences are modest boundary adjustments. Some existing difficulties are visible in both modes, including words split across lines (such as `Nuestro` and `ciudadano`). The BVPB sample has no verified word-level ground truth, so the images and coordinate agreement cannot establish an improvement or regression in absolute alignment accuracy.

### Failure recovery

In a separate eight-page test using two workers with recognition reuse enabled, a deliberately low 900 MiB CUDA allocator limit caused three real CUDA out-of-memory failures. Five pages were exported successfully. Repeating the command with the same alignment settings, `--resume` and a 2,750 MiB limit recovered all three failed pages and preserved the five completed outputs.

The eight final XML files were byte-for-byte identical to the successful recognition-reuse benchmark outputs. Fully resumed runs of the 100-page sample also skipped every completed page without starting the worker pool.

## Interpretation

Recognition reuse offers a substantial throughput improvement while preserving almost all coordinates in this sample. Its optional status allows users to compare both modes on their own documents. A future evaluation with verified word positions would help determine whether it should become the default.
