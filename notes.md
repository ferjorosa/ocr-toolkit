# Notes

## Rotated text

We currently run Kraken without correcting for rotation, so sideways text may be hard to align. See `BVPBF20170006039-img_0053` for an example.

If alignment is poor, we could retry the crop at 90° and 270°, compare the readings with dots.mocr, and map any matched word boxes back to the original page.
