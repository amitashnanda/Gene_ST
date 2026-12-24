# Preprocessing

All scripts run on the CPU in the environment `spatial`. They read `src/configs/config_v3.yaml` and write to `dataset/derived/v3/`. The raw data are never changed.

**These scripts start at once when they are called:** `build_manifest.py`, `make_split.py`, `build_yolo_native.py`, `compare_interpolation.py` and `check_dataset.py` have no options, not even `--help`.

## Training data

| Step | Script in `training_data/` | What it does | Writes |
|---|---|---|---|
| 1 | `build_manifest.py` | lists every image with its source, patient or slide, stain and pixel size | `tables/manifest.csv` |
| 2 | `make_split.py` | divides the images into training and validation | `tables/split.csv`, `split_report.md` |
| 3 | `resample_images.py` | brings every image to 0.5 µm per pixel, in one step from the original file | `raw_0.5um/` |
| 4 | `build_yolo_native.py` | links the original images for YOLO | `native_yolo/` |
| 5 | `normalize_reinhard.py` | normalizes the colours to an IHC and to an H&E target | `reinhard_ihc_0.5um/`, `reinhard_he_0.5um/`, two sets with original pixels |
| 6 | `build_stain_sets.py` | normalizes each image to the target of its own stain | `reinhard_stain_0.5um/`, `reinhard_he_fix_0.5um/` |
| 7 | `checks/check_dataset.py` | checks all image sets | `qa/qa_report.md`; exit code 1 if a check fails |

`compare_interpolation.py` compares two methods for enlarging images. `checks/check_color.py` measures the colour-normalized images again.

**Every image set** holds `images/{train,val}/` and `coco/{train,val}.json`. The sets for YOLO also hold `labels/`, lists of the images and a `data.yaml`. All sets have the same images, identifiers and outlines, so models that were trained on different sets can be compared.

## Rules

- **Pixel size:** every image has a recorded or measured pixel size. It is scaled by the same factor in both directions. Images are never cropped or stretched.
- **Split:** all images of one patient, slide or tissue piece stay on one side. In every source that can be divided, the validation images hold about 20 % of the U-shaped and about 20 % of the O-shaped crypts.
- **Colour normalization:** the method of Reinhard, with statistics of the stained tissue only. Glass is found by its smooth texture and stays neutral.
- **Balance:** H&E images are listed twice per training epoch, because there are fewer of them.

**In-house slides:** `src/genest/split.py` reads the slide numbers of each tissue piece from the local file `dataset/slide_groups.json`. The file is needed only for the in-house images and is not public.

## Visium images

| Script in `visium/` | What it does |
|---|---|
| `measure_visium_scale.py` | measures the pixel size of a section on its printed fiducial frame |
| `make_visium_tiles.py` | cuts overlapping tiles of the mucosa |
| `normalize_patches.py` | makes colour-normalized copies of a patch folder, for models that were trained on normalized images |

```bash
$PY src/preprocessing/visium/normalize_patches.py --input dataset/inference_dataset/<patch folder> --um-per-px <pixel size>
```
