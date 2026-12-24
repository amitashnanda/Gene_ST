#!/usr/bin/env python
"""The new method (spatial_mapping_corrected.py) for the large intestine: LI A1 and A2, old_patches and final_patches_new, best, averaged and last weights.

Everything is the code of spatial_mapping_corrected.py (imported): every crypt once and none cut by the patch border, the same Dijkstra centreline, the same
limits 0.33 and 0.67, crypts without spots at both ends kept, the columns time and status. One thing differs, the map behind the direction:
  - Small intestine: the end that lies deeper on the region map is the bottom.
  - Large intestine: the end nearer to the mucosal surface is the top. The surface is the line where the crypts open into the lumen. It was traced by eye on both
    slides (crypt_regions_corrected_LI/colon_surface.json, slide pixels).
Reason: the colon region maps (results/benchmark/v3/genest_page/li_<A1|A2>_regions.npy) were made for a presentation page. They colour the lumen inside the folded
mucosa as mucosa, so they do not show where the crypts open. Checked by eye on the crypts with one clear top (direction_check.csv).
A direction is certain when the distances of the two ends to the surface differ by more than 30 µm, the limit of the small intestine. In some colon crypts
the centreline runs from one lip of the opening to the other; both ends are then at the top, and the direction is marked as not certain.

  cd Gene_ST/spatial_mapping
  env -u PYTHONPATH PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python spatial_mapping_corrected_LI.py [--workers 100]
-> crypt_regions_corrected_LI/<large_intestine_A1|A2>/<weights>/<patch set>/region/     files as in crypt_regions_corrected (its README)
   in all_crypts.txt, depth_difference_um is here the difference of the two ends in their distance to the mucosal surface
   <name>_corrected_clear-expr.txt, <name>_corrected_clear-survival.txt: the same Hegemon files with only the crypts whose direction is certain
"""
import json
import sys

import pandas as pd
from shapely.geometry import MultiLineString, Point

import spatial_mapping_corrected as c

c.OUT = c.sm.HERE / "crypt_regions_corrected_LI"
SURFACE = c.OUT / "colon_surface.json"


def surface(section):
    """The traced surface of a slide in place of the region map; 1 slide pixel per unit; µm per slide pixel."""
    lines = json.loads(SURFACE.read_text())[section[-2:]]
    return MultiLineString(list(lines.values())), 1.0, c.SAMPLES[section]["um"]


def depth(xy):
    """Minus the distance to the surface in slide pixels: small = deep, as in the small intestine."""
    return -c.G["depth"].distance(Point(xy))


def clear_files():
    """Hegemon files with only the crypts whose direction is certain, beside the files with all crypts."""
    for f in sorted(c.OUT.glob("*/*/*/region/*_corrected-survival.txt")):
        s = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        s = s[s["c direction certain"] == "yes"]
        e = pd.read_csv(str(f).replace("-survival.txt", "-expr.txt"), sep="\t", dtype=str, keep_default_na=False)
        new = str(f).replace("_corrected-survival.txt", "_corrected_clear")
        e[["ArrayID", "Name", *s.ArrayID]].to_csv(new + "-expr.txt", sep="\t", index=False)
        s.to_csv(new + "-survival.txt", sep="\t", index=False)


c.region_map, c.depth = surface, depth

if __name__ == "__main__":
    if "--only" not in sys.argv:
        sys.argv += ["--only", "large_intestine"]
    if "--sets" not in sys.argv:
        sys.argv += ["--sets", "old_patches,final_patches_new"]
    if "--workers" not in sys.argv:
        sys.argv += ["--workers", "100"]
    c.main()
    clear_files()
