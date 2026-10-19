"""Copy one MolmoSpaces house, and only the furniture files it uses, into assets/house/.

  uv run python -m robotic_dog_assets.vendor_house MOLMO_ROOT [--split procthor-10k-val] [--house 930]

MOLMO_ROOT is a local MolmoSpaces download laid out as the dataset ships it:

  MOLMO_ROOT/scenes/<split>/val_<n>.xml (+ .json, _metadata.json, _assets/)
  MOLMO_ROOT/objects/thor/...            (the THOR object library)

The scene XML refers to the library as ../../objects/thor/..., so the same
layout is kept under assets/house/ and the XML loads unchanged. The ceiling
variant and the sky-box (only visible through windows, 225 MB) are not copied.
"""

import argparse
import re
import shutil
from pathlib import Path

from robotic_dog_assets import config

OUT = config.PROJECT_ROOT / "assets" / "house"

ATTRIBUTION = """\
# House assets: attribution

The house in this folder is scene `{scene}` of the `{split}` split of
**MolmoSpaces** (Allen Institute for AI), converted by Ai2 from the AI2-THOR /
ProcTHOR-10K house and the THOR object library to MuJoCo MJCF.

- Source: https://huggingface.co/datasets/allenai/molmospaces
  (`mujoco/scenes/{split}/20251217`, `mujoco/objects/thor/20251117`)
- Project: https://github.com/allenai/molmospaces
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
  The MolmoSpaces code is Apache 2.0; only data is copied here.

Changes made when loading it in this demo (`scene.py`, `build_house`): all
joints removed (furniture, drawers and doors are static), collision geoms given
this demo's collision bits, the house's floor plane and sky-box dropped. Only
the files the scene references were copied; the ceiling variant was not.
"""


def referenced_files(xml_path: Path) -> list[str]:
    return sorted(set(re.findall(r'file="([^"]+)"', xml_path.read_text())))


def vendor(root: Path, split: str, house: int, out: Path = OUT) -> None:
    src_scenes = root / "scenes" / split
    dst_scenes = out / "scenes" / split
    name = f"val_{house}" if split.endswith("val") else f"{split.split('-')[-1]}_{house}"
    xml = src_scenes / f"{name}.xml"
    if not xml.exists():
        raise SystemExit(f"no such scene: {xml}")
    if out.exists():
        shutil.rmtree(out)
    dst_scenes.mkdir(parents=True)
    for suffix in (".xml", ".json", "_metadata.json"):
        shutil.copy2(src_scenes / f"{name}{suffix}", dst_scenes / f"{name}{suffix}")
    shutil.copytree(src_scenes / f"{name}_assets", dst_scenes / f"{name}_assets")

    copied = skipped = 0
    for rel in referenced_files(xml):
        if "/SkyBox/" in rel or rel.startswith(f"{name}_assets/"):
            skipped += rel.startswith(f"{name}_assets/") is False
            continue
        source = (src_scenes / rel).resolve()
        target = (dst_scenes / rel).resolve()
        if not source.exists():
            raise SystemExit(f"missing in the download: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
    (out / "ATTRIBUTION.md").write_text(ATTRIBUTION.format(scene=name, split=split))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{name}: {copied} library files copied, {skipped} skipped (sky-box), "
          f"{size / 1e6:.0f} MB in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="local MolmoSpaces download")
    parser.add_argument("--split", default="procthor-10k-val")
    parser.add_argument("--house", type=int, default=930)
    args = parser.parse_args()
    vendor(args.root, args.split, args.house)


if __name__ == "__main__":
    main()
