#!/usr/bin/env python
"""Download the pinned encoder and head weights of src/models/fm/configs/config.yaml into the Hugging Face cache, and record them.

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/models/fm/download_weights.py [--only NAME ...] [--check]
  --only    names from `encoders` / `head_weights` (default: all)
  --check   download nothing: report which pinned files are already in the cache

Each entry is fetched at its pinned `revision` and only the listed `files`, so later runs load exactly these bytes
(runs work offline: common.hf_env). Uses the login of the Hugging Face cache; the token is never printed.
Writes models/fm/README.md: repository, revision, licence, files, size and sha256 of the weight file.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import load_config, md_table, now, sha256  # noqa: E402

CFG = load_config()
os.environ.setdefault("HF_HOME", CFG["paths"]["hf_home"])
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    entries = {**{k: {**v, "kind": "encoder"} for k, v in CFG["encoders"].items()},
               **{k: {**v, "kind": "head init"} for k, v in CFG["head_weights"].items()}}
    rows = []
    for name, e in entries.items():
        if a.only and name not in a.only:
            continue
        cached = [f for f in e["files"] if isinstance(try_to_load_from_cache(e["repo"], f, revision=e["revision"]), str)]
        if a.check or len(cached) == len(e["files"]):
            state = f"{len(cached)}/{len(e['files'])} files in the cache"
        else:
            try:
                snapshot_download(e["repo"], revision=e["revision"], allow_patterns=list(e["files"]))
                cached = [f for f in e["files"] if isinstance(try_to_load_from_cache(e["repo"], f, revision=e["revision"]), str)]
                state = f"downloaded, {len(cached)}/{len(e['files'])} files in the cache"
            except Exception as ex:  # noqa: BLE001 - report and go on with the next entry (e.g. no access to a gated repository)
                state = f"FAILED: {type(ex).__name__}"
        big, size, digest = "", "", ""
        paths = [try_to_load_from_cache(e["repo"], f, revision=e["revision"]) for f in e["files"]]
        paths = [Path(p) for p in paths if isinstance(p, str)]
        if paths:
            w = max(paths, key=lambda p: p.stat().st_size)
            big, size, digest = w.name, f"{w.stat().st_size / 1e6:.0f} MB", sha256(w)[:16]
        print(f"{name}: {e['repo']} @ {e['revision'][:10]}: {state}", flush=True)
        rows.append({"Name": name, "Kind": e["kind"], "Repository": f"`{e['repo']}`", "Revision": f"`{e['revision']}`",
                     "Licence": e.get("licence", "see the repository"), "Weight file": f"{big} ({size})", "sha256 (first 16)": f"`{digest}`",
                     "State": state})
    if not a.check and not a.only:
        out = Path(CFG["paths"]["weights_readme"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "# Foundation-model and head weights used by src/models/fm\n\n"
            f"Written by `src/models/fm/download_weights.py` on {now()}. The files live in the Hugging Face cache "
            f"(`{CFG['paths']['hf_home']}`); nothing is copied here. Every run loads the pinned revision offline.\n\n"
            + md_table(rows, list(rows[0].keys())) + "\n")
        print(f"written {out}")


if __name__ == "__main__":
    main()
