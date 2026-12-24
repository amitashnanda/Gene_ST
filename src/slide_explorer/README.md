# Slide Explorer

A viewer for very large slides, and a tool to select and export patches. Environment `spatial`. It opens a window, so it needs a screen.

```bash
$PY src/slide_explorer/slide_explorer.py <slide or folder>
$PY src/slide_explorer/slide_explorer.py dataset/inference_dataset/small_intestine/A1.jpg --pixel-size-um 0.1725
$PY src/slide_explorer/slide_explorer.py <slide or folder> --info                    # only print the properties of the images
$PY src/slide_explorer/slide_explorer.py <slide or folder> --output-dir <folder>     # where the patches are saved
```

- **Formats:** Zeiss CZI, SVS, TIFF, PNG and JPEG.
- **Large images:** the viewer shows a stored overview and reads only the visible region in full detail. Images above 32 megapixels in PNG or JPEG format are decoded once and kept in a cache.
- **Pixel size:** it is read from CZI, SVS and TIFF files. For PNG and JPEG files, give it with `--pixel-size-um`.
- **Selection:** a click places a square of a chosen size, and a drag draws a rectangle.
- **Export:** a patch is read at full resolution. It can be saved as it is, reduced by a factor of 1, 2 or 4, or reduced to 0.25 or 0.5 µm per pixel. Patches are never enlarged.

Every patch is saved as a PNG file with a JSON file beside it. The JSON file records the source image, the position of the patch in the slide, its pixel size and how it was made. `src/models/fm/infer_patches.py` reads this file to map the predicted crypts back to the slide.
