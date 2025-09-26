#!/usr/bin/env python3
import argparse, yaml, shutil, sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def find_labels_dir(images_dir: Path) -> Path:
    # Typical YOLO layout: .../val/images  ->  .../val/labels
    if images_dir.name.lower() == "images":
        candidate = images_dir.parent / "labels"
        if candidate.is_dir():
            return candidate
    # Fallback: sibling "labels" anywhere up the tree
    for p in [images_dir, *images_dir.parents]:
        cand = p / "labels"
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Couldn't find a 'labels' directory for {images_dir}")

def remap_label_line(line: str) -> str:
    parts = line.strip().split()
    if not parts:
        return line
    try:
        cid = int(float(parts[0]))  # robust to "1.0"
    except ValueError:
        return line  # skip malformed
    if cid == 1:
        parts[0] = "2"
    else:
        parts[0] = str(cid)
    return " ".join(parts) + "\n"

def main():
    ap = argparse.ArgumentParser(description="Copy val split and remap class id 1→2 in labels.")
    ap.add_argument("--data", required=True, type=Path, help="Path to data.yaml")
    ap.add_argument("--out", type=Path, default=None,
                    help="Destination root for copied val split (default: <val_images>_cocoid)")
    args = ap.parse_args()

    if not args.data.is_file():
        sys.exit(f"data.yaml not found: {args.data}")

    with open(args.data, "r") as f:
        y = yaml.safe_load(f)

    if "val" not in y:
        sys.exit("data.yaml missing 'val' key.")
    val_images_dir = Path(y["val"]).expanduser().resolve()
    if not val_images_dir.is_dir():
        sys.exit(f"val images dir not found: {val_images_dir}")

    val_labels_dir = find_labels_dir(val_images_dir)

    # Destination
    out_root = args.out or Path(str(val_images_dir) + "_cocoid")
    out_images = out_root / "images"
    out_labels = out_root / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    # Walk images and copy + remap labels
    n_imgs = n_lbl = n_remap = 0
    for img_path in val_images_dir.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        rel = img_path.relative_to(val_images_dir)
        dst_img = out_images / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)
        n_imgs += 1

        # label with same stem under labels/
        lbl_src = val_labels_dir / rel.with_suffix(".txt")
        dst_lbl = out_labels / rel.with_suffix(".txt")
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        if lbl_src.is_file():
            with open(lbl_src, "r") as f:
                lines = f.readlines()
            new_lines = []
            for line in lines:
                before = line
                after = remap_label_line(line)
                if before != after and after.split() and after.split()[0] == "2":
                    # counted only when we actually changed 1→2
                    try:
                        if int(float(before.split()[0])) == 1:
                            n_remap += 1
                        # else it was malformed or already 2; ignore
                    except Exception:
                        pass
                new_lines.append(after)

            with open(dst_lbl, "w") as f:
                f.writelines(new_lines)
            n_lbl += 1
        else:
            # no label file → create empty label to keep structure (optional)
            open(dst_lbl, "w").close()

    print(f"Done.")
    print(f"Images copied: {n_imgs}")
    print(f"Label files written: {n_lbl}")
    print(f"Annotations remapped (class 1→2): {n_remap}")
    print(f"Output split at: {out_root}")

if __name__ == "__main__":
    main()
