"""Check supplied native crops against the public, path-free Galway manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import re


ID = re.compile(r"[A-Za-z0-9_-]+")
ASSET_NAMES = {"rgb", "divot", "valid", "style_support", "coarse"}


def rows(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def verify(manifest, directory, split=None, domain=None, rgb_only=False, pixels=False):
    """Return verified patch and asset counts, raising on the first mismatch."""
    root = Path(directory).resolve(strict=True)
    count_patches = count_assets = 0
    if pixels:
        from PIL import Image
    for row in rows(manifest):
        if (split and row["split"] != split) or (domain and row["domain"] != domain):
            continue
        if row["domain"] not in {"synthetic", "real"} or row["split"] not in {"train", "val"}:
            raise ValueError("Unexpected manifest domain or split")
        if not ID.fullmatch(row["patch_id"]):
            raise ValueError("Invalid manifest patch ID")
        base = root / row["domain"] / row["split"] / row["patch_id"]
        keys = ("rgb",) if rgb_only else row["assets"]
        for key in keys:
            if key not in ASSET_NAMES:
                raise ValueError(f"Unexpected manifest asset: {key}")
            path = base / f"{key}.png"
            resolved = path.resolve(strict=True)
            if root not in resolved.parents:
                raise ValueError(f"Asset resolves outside dataset root: {path}")
            asset = row["assets"][key]
            if hashlib.sha256(resolved.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError(f"Encoded hash mismatch: {path}")
            if pixels:
                with Image.open(resolved) as image:
                    mode = "RGB" if key == "rgb" else "L"
                    decoded = image.convert(mode)
                    if decoded.size != (400, 400):
                        raise ValueError(f"Expected native 400 by 400 crop: {path}")
                    if hashlib.sha256(decoded.tobytes()).hexdigest() != asset["pixel_sha256"]:
                        raise ValueError(f"Pixel hash mismatch: {path}")
            count_assets += 1
        count_patches += 1
    if not count_patches:
        raise ValueError("No matching crops")
    return count_patches, count_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"))
    parser.add_argument("--domain", choices=("synthetic", "real"))
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--pixels", action="store_true", help="Check decoded pixels using Pillow")
    args = parser.parse_args()
    patches, assets = verify(args.manifest, args.root, args.split, args.domain, args.rgb_only, args.pixels)
    print(f"Verified {assets:,} assets in {patches:,} native patches")


if __name__ == "__main__":
    main()
