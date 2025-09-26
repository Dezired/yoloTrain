import argparse, os, shutil, yaml
from pathlib import Path
from tqdm import tqdm

# COCO 80-class names in their canonical order
COCO80 = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush"
]

# ------- Mapping schemes (KITTI -> COCO id) -------
# Source names come from your data.yaml order:
# ['van','pedestrian','car','tram','truck','person_sitting','cyclist']
MULTICLASS_MAP = {
    "van": 7,               # truck
    "pedestrian": 0,        # person
    "car": 2,               # car
    "tram": 6,              # train
    "truck": 7,             # truck
    "person_sitting": 0,    # person
    "cyclist": 0            # person (KITTI bbox covers rider+bike)
}

TWOCLASS_MAP = {
    "van": 2,               # fold into car
    "pedestrian": 0,        # person
    "car": 2,               # car
    "tram": None,           # drop
    "truck": 2,             # car
    "person_sitting": 0,    # person
    "cyclist": 0            # person
}

def parse_args():
    ap = argparse.ArgumentParser("Remap KITTI-style labels to COCO indices")
    ap.add_argument("--data", required=True, help="Path to original data.yaml (7 KITTI classes)")
    ap.add_argument("--out", required=True, help="Output root folder for COCO-aligned copy")
    ap.add_argument("--scheme", choices=["multiclass","two-class"], default="multiclass",
                    help="Remapping scheme")
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train","val"],
                    help="Which splits to convert")
    ap.add_argument("--copy-images", action="store_true", help="Copy images (default: symlink)")
    return ap.parse_args()

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def remap_label_file(in_txt: Path, out_txt: Path, src_names, name_to_coco):
    """
    YOLO txt lines: "<cls> <rest...>" where <rest> may be bbox (x y w h) or polygons (x1 y1 ...).
    We only touch the first token (class id).
    """
    if not in_txt.exists():
        # it's fine: images without label files are allowed
        return False, set()

    used_coco_ids = set()
    out_lines = []
    for raw in in_txt.read_text().strip().splitlines():
        if not raw.strip():
            continue
        parts = raw.split()
        try:
            src_id = int(parts[0])
        except ValueError:
            # malformed line; skip
            continue
        if src_id < 0 or src_id >= len(src_names):
            # out of range; skip the line
            continue

        src_name = src_names[src_id]
        coco_id = name_to_coco.get(src_name, None)
        if coco_id is None:
            # dropped (e.g., tram in two-class scheme)
            continue

        parts[0] = str(coco_id)
        out_lines.append(" ".join(parts))
        used_coco_ids.add(coco_id)

    if out_lines:
        out_txt.write_text("\n".join(out_lines) + "\n")
        return True, used_coco_ids
    else:
        # create an empty file to be explicit (optional)
        out_txt.write_text("")
        return False, set()

def convert_split(img_dir: Path, lbl_dir: Path, out_split_dir: Path,
                  name_to_coco, copy_images=False):
    """
    Make out_split_dir/{images,labels} and remap all .txts in lbl_dir.
    """
    out_imgs = out_split_dir / "images"
    out_lbls = out_split_dir / "labels"
    ensure_dir(out_imgs); ensure_dir(out_lbls)

    # gather source class names from sibling data.yaml if possible (but caller should pass it)
    used_coco_ids_all = set()

    # We sync by images: for each image, handle its label
    exts = {".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
    images = [p for p in img_dir.glob("*") if p.suffix.lower() in exts]
    src_names = SRC_NAMES  # bound from outer scope (set below)

    for img_path in tqdm(images, desc=f"[{img_dir.name}]"):
        stem = img_path.stem
        in_txt = lbl_dir / f"{stem}.txt"
        out_txt = out_lbls / f"{stem}.txt"

        # remap label
        _, used_ids = remap_label_file(in_txt, out_txt, src_names, name_to_coco)
        used_coco_ids_all |= used_ids

        # copy or symlink image
        out_img_path = out_imgs / img_path.name
        if copy_images:
            shutil.copy2(img_path, out_img_path)
        else:
            try:
                if out_img_path.exists():
                    out_img_path.unlink()
                out_img_path.symlink_to(img_path)
            except Exception:
                shutil.copy2(img_path, out_img_path)

    return sorted(used_coco_ids_all)

def write_coco80_yaml(out_root: Path, train_imgs: Path, val_imgs: Path):
    data = {
        "path": str(out_root),
        "train": str(train_imgs),
        "val": str(val_imgs),
        "names": COCO80
    }
    yml = out_root / "data_coco80.yaml"
    with open(yml, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return yml

def main():
    args = parse_args()
    out_root = Path(args.out).resolve()
    ensure_dir(out_root)

    # --- Load source data.yaml ---
    with open(args.data, "r") as f:
        data = yaml.safe_load(f)

    # Expect your yaml to be:
    # names: [van, pedestrian, car, tram, truck, person_sitting, cyclist]
    global SRC_NAMES
    SRC_NAMES = [str(x) for x in data["names"]]

    # Remap table
    name_to_coco = MULTICLASS_MAP if args.scheme == "multiclass" else TWOCLASS_MAP

    # Input splits
    split_dirs = {}
    for split in args.splits:
        img_dir = Path(data["path"]) / Path(data[split]) if "path" in data and not os.path.isabs(data[split]) \
                  else Path(data[split])
        lbl_dir = img_dir.parent / "labels"  # typical YOLO layout
        # If above doesn't match your tree, fall back to sibling "labels"
        if not lbl_dir.exists():
            lbl_dir = img_dir.parent.parent / "labels"
            print("couldnt find labels dir, trying", lbl_dir)
        split_dirs[split] = (img_dir, lbl_dir)

    # Output split folders
    used_ids_total = set()
    for split, (img_dir, lbl_dir) in split_dirs.items():
        out_split = out_root / split
        used = convert_split(img_dir, lbl_dir, out_split, name_to_coco, copy_images=args.copy_images)
        used_ids_total |= set(used)

    # Write COCO80-aligned YAML (so you can use classes=[0,2] etc.)
    train_imgs = (out_root / "train" / "images") if "train" in split_dirs else ""
    val_imgs   = (out_root / "val" / "images")   if "val" in split_dirs   else ""
    yml_path = write_coco80_yaml(out_root, train_imgs, val_imgs)

    print(f"\nDone. COCO IDs used in remapped labels: {sorted(used_ids_total)}")
    print(f"COCO-aligned dataset root: {out_root}")
    print(f"Data YAML for validation:  {yml_path}\n")
    print("Example:")
    print("  from ultralytics import YOLO")
    print("  model = YOLO('yolo11x-seg.pt')")
    if args.scheme == "two-class":
        print("  # evaluate only person(0) and car(2)")
        print(f"  model.val(data='{yml_path}', classes=[0,2])")
    else:
        print("  # evaluate a subset (e.g., person, car, truck, train)")
        print(f"  model.val(data='{yml_path}', classes=[0,2,6,7])")

if __name__ == "__main__":
    main()