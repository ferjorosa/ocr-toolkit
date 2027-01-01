# ALTO visualizer

Standalone viewer for scan images and their ALTO XML paragraph and word boxes.

Run it from the repository root:

```bash
uv run python tools/visualizer/app.py --images /path/to/scans --alto /path/to/alto
```

Open `http://127.0.0.1:8000` in a browser. Use `--host` and `--port` to change the address.

The image and ALTO trees should use the same relative folder layout. Each scan is located from the ALTO file's folder and its `sourceImageInformation/fileName` value.

Hover a word in the scan or the transcription panel to highlight its match in the other view. Words using `paragraph-fallback` appear red in the transcription and highlight their paragraph instead of a word box.
