import cv2
import numpy as np
from ultralytics import YOLO
import torch
import os
import yaml
from tqdm import tqdm 
import shutil
from pathlib import Path
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

def load_boxes(path):
    """Load KITTI3D bounding boxes.
    
    Args:
        path (str): Absolute path to object annotation txt file.
        
    Returns:
        boxes (DataFrame): Pandas DataFrame containing object annotations.
    """
    return pd.read_csv(
        path,
        sep=" ",
        names=('type',    'truncation',  'occlusion',  'alpha',   'left',  'top',   'right',  'bottom',
               'height',  'width',       'length',     'x',       'y',     'z',     'ry',     'tid' )
    )

def convert_label_format(seg_path, box_path, image_path, class_names=None):
    """
    Converts a custom label format into YOLO label format. 

    This function takes a path to segmentation and box label files and the corresponding image file, processes the label information, 
    and outputs the annotations in YOLO format. YOLO format represents segmentations with normalized values 
    relative to the image dimensions and includes a class ID.

    Key Parameters:
    - `seg_path` (str): Path to the segmentation image in custom format.
    - `box_path` (str): Path to the kitti gt in custom format.
    - `image_path` (str): Path to the corresponding image file.
    - `class_names` (list or set, optional): A collection of class names. If not provided, 
    the function will create a set of unique class names encountered in the labels.

    Processing Details:
    1. Reads the image dimensions to normalize segmentation masks coordinates.
    2. Filters out labels that do not match predefined classes (e.g., car, pedestrian, etc.).
    3. Converts segmentation image from the custom format to YOLO's normalized <x1> <y1> <x2> <y2> ... <xn> <yn> format.
    4. Updates or utilizes the provided `class_names` to assign a class ID for each annotation.

    Returns:
    - `yolo_lines` (list): List of strings, each in YOLO format (<class-index> <x1> <y1> <x2> <y2> ... <xn> <yn>).
    - `class_names` (set or list): Updated set or list of unique class names.

    Notes:
    - The function assumes specific image for segmentation masks in the input label file.
    - Normalization is based on the dimensions of the input image.
    - Class filtering is limited to a predefined set of relevant classes.
    """

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_height, img_width, _ = img.shape
    pre_defined_classes = ['car', 'pedestrian']  #  'truck', 'cyclist', 'person_sitting', 'van', 'tram', misc, dontcare
    
    # Read original label files
    inst = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {seg_path}")

    uniques_ids = np.unique(inst)
    uniques_ids = uniques_ids[uniques_ids != 0]  # Remove background
    boxes = load_boxes(box_path)

    yolo_lines = []
    
    # Keep track of unique class names if not provided
    if class_names is None:
        class_names = set()
    
    for instance_id in uniques_ids:
        instance_id = int(instance_id)
        segm_class = instance_id//1000
        box_id = instance_id%1000
        if segm_class == 3 or segm_class == 0:
            continue
        if 'type' not in boxes or box_id >= len(boxes['type']):
            continue
        class_name = boxes['type'][box_id].lower()
        if class_name not in pre_defined_classes:
            continue
        
        # Extract segmentation masks
        mask = (inst==instance_id).astype(np.uint8)*255
        close_ks=7
        close_iters=1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ks, close_ks))
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iters)

        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)

        if not cnts:
            continue
        if len(cnts) > 1:
            pts = np.vstack(cnts).squeeze(1)
            contour = cv2.convexHull(pts)
        else:
            contour = cnts[0]
        simplify_contours= True
        if simplify_contours and len(contour)>=5:
            epsilon = 0.002 * cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, epsilon, True)
       
        h, w = inst.shape
        poly = contour.reshape(-1, 2)
        vals = []
        for x,y in poly:
            vals += [x/w, y/h]
       
        seg_str = " ".join(f"{v:.6f}" for v in vals)
        # Add class name to set if not provided
        if class_names is None:
            class_names.add(class_name)
    
        # Get class ID (if class_names is a list, use index; if set, convert to list first)
        if isinstance(class_names, set):
            class_list = list(class_names)
            class_id = class_list.index(class_name)
        else:
            class_id = class_names.index(class_name)
        
        # Create YOLO format line
        yolo_line = f"{class_id} {seg_str}"
        yolo_lines.append(yolo_line)
    
    return yolo_lines, class_names

def create_data_yaml(images_path, segmentations_path, box_path, base_path, train_ratio=0.8):
    """
    Creates a dataset directory structure with train and validation splits for YOLO format.

    This function organizes image and label files into separate training and validation directories,
    converts label files to the YOLO format, and ensures the output structure adheres to YOLO conventions.

    Key Parameters:
    - `images_path` (str): Path to the directory containing the image files.
    - `seg_path` (str): Path to the segmentation image in custom format.
    - `box_path` (str): Path to the kitti gt in custom format. 
    - `base_path` (str): Base directory where the train/val split directories will be created.
    - `train_ratio` (float, optional): Ratio of images to allocate for training (default is 0.8).

    Processing Details:
    1. **Dataset Splitting**:
    - Reads all image files from `images_path` and splits them into training and validation sets 
        based on `train_ratio`.
    2. **Directory Creation**:
    - Creates the necessary directory structure for train/val splits, including `images` and `labels` subdirectories.
    3. **Label Conversion**:
    - Uses `convert_label_format` to convert label files to YOLO format.
    - Updates a set of unique class names encountered in the labels.
    4. **File Organization**:
    - Copies image files into their respective directories (train or val).
    - Writes the converted YOLO labels into the appropriate `labels` subdirectory.

    Returns:
    - None (operates directly on the file system to organize the dataset).

    Notes:
    - The function assumes labels correspond to image files with the same name (except for the file extension).
    - Handles label conversion using a predefined set of class names, ensuring consistency.
    - Uses `shutil.copy` for images to avoid removing original files.

    Dependencies:
    - Requires `convert_label_format` to be implemented for proper label conversion.
    - Relies on `os`, `shutil`, `Path`, and `tqdm` libraries.

    Usage Example:
    ```python
    create_data_yaml(
        images_path='/path/to/images',
        labels_path='/path/to/labels',
        base_path='/output/dataset',
        train_ratio=0.8
    )
    """
    
    # Get all image files
    image_files = [f for f in os.listdir(images_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # Create train/val splits
    num_train = int(len(image_files) * train_ratio)
    train_images = image_files[:num_train]
    val_images = image_files[num_train:]
    
    # Create train and val directories
    for split in ['train', 'val']:
        Path(os.path.join(base_path, split, 'images')).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(base_path, split, 'labels')).mkdir(parents=True, exist_ok=True)
    
    # Initialize class_names
    class_names = set(['car', 'pedestrian'])
    
    # Process and move files to train/val splits
    for split, image_list in [('train', train_images), ('val', val_images)]:
        for img_file in tqdm(image_list):
            
            # Get corresponding label file
            label_file = img_file.rsplit('.', 1)[0] + '.txt'
            
            if label_file == '007204.txt':
                print('7204.txt')

            # Convert labels
            original_seg_img_path = os.path.join(segmentations_path, img_file)
            original_box_label_path = os.path.join(box_path, label_file)
            original_image_path = os.path.join(images_path, img_file)
            
            yolo_lines, updated_class_names = convert_label_format(
                original_seg_img_path,
                original_box_label_path,
                original_image_path,
                class_names
            )
            class_names.update(updated_class_names)
            
            # Write converted labels
            new_label_path = os.path.join(base_path, split, 'labels', label_file)
            with open(new_label_path, 'w') as f:
                f.write('\n'.join(yolo_lines))
            
            """
            # Move image
            os.rename(
                original_image_path,
                os.path.join(base_path, split, 'images', img_file)
            )
            """
            # Copy image to its new destination
            shutil.copy(original_image_path,
                        os.path.join(base_path, split, 'images', img_file))
    
    # Create data.yaml
    data = {
        'path': base_path,
        'train': os.path.join(base_path, 'train', 'images'),
        'val': os.path.join(base_path, 'val', 'images'),
        'names': list(class_names)  # Convert set to list
    }
    
    yaml_path = os.path.join(base_path, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)
    
    return yaml_path

def train_yolo(data_yaml_path, epochs=100):
    """
    Trains a YOLOv11 model on a custom dataset.

    This function leverages the YOLOv11 framework to fine-tune a pretrained model using a specified dataset
    and training configuration.

    Key Parameters:
    - `data_yaml_path` (str): Path to the YAML file containing dataset configuration (e.g., paths to train/val splits, class names).
    - `epochs` (int, optional): Number of training epochs (default is 100).

    Processing Details:
    1. **Model Initialization**:
    - Loads the YOLOv11 x-seg-sized model (`yolov11x-seg.pt`) as a base model for training.
    2. **Training Configuration**:
    - Defines training hyperparameters including image size, batch size, device, number of workers, and early stopping (`patience`).
    - Results are saved to a project directory (`yolo_runs`) with a specific run name (`fine_tuning`).
    3. **Training Execution**:
    - Initiates the training process and tracks metrics such as loss and mAP.

    Returns:
    - `results`: Training results, including metrics for evaluation and performance tracking.

    Notes:
    - Assumes that the YOLOv11 framework is properly installed and accessible via `YOLO`.
    - The dataset YAML file must include paths to the training and validation datasets, as well as class names.

    Dependencies:
    - Requires the `YOLO` class from the YOLOv11 framework.

    Usage Example:
    ```python
    results = train_yolo(
        data_yaml_path='path/to/data.yaml',
        epochs=50
    )
    print(results)
    """
    
    # Load YOLO model
    model = YOLO("/home/philipp/Documents/repos/models/yolo11x-seg.pt")
    
    # Training arguments
    args = {
        'data': data_yaml_path,
        'epochs': epochs,
        'imgsz': 640,
        'batch': 16,
        'device': 0,
        'workers': 8,
        'patience': 5,
        'save': True,
        'project': 'yolo_runs',
        'name': 'fine_tuning_seg'
    }
    
    # Start training
    results = model.train(**args)
    return results

def eval_yolo(data_yaml_path):
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    # model = "/home/philipp/Documents/repos/yoloKitti/yolo_runs/fine_tuning_seg/weights/best.pt" # kitti train
    model = "yolo11x-seg.pt" # coco
                
    model = YOLO(model)
    results = model.val(data=data_yaml_path, save_json=True) # COCO ids: person=0, car=2
    return results

def plot_eval(eval_results):
    mpl.rcParams['pdf.fonttype'] = 42   # keep text as text in PDF
    mpl.rcParams['ps.fonttype'] = 42
    mpl.rcParams['svg.fonttype'] = 'none'

    out = Path("yolo_vector_plots_coco")
    out.mkdir(parents=True, exist_ok=True)

    class_names = [name for name in eval_results.names.values()]

    # Helpers
    def _names(nc, class_names):
        if class_names and len(class_names) == nc:
            return list(class_names)
        return [f"class {i}" for i in range(nc)]

    def savefig(path):
        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight")  # SVG/PDF = vector
        plt.close()
        
    def savefig_multi(path_stem: Path, exts=("svg","pdf")):
        for ext in exts:
            plt.savefig(path_stem.with_suffix(f".{ext}"), bbox_inches="tight")
        plt.close()
    # ------------------------
    # 1) Precision–Recall curves
    # ------------------------
    # eval_results.curves is a list of curve labels, e.g.
    # ['Precision-Recall(B)', 'F1-Confidence(B)', ..., 'Precision-Recall(M)', ...]
    # eval_results.curves_results has matching entries; each PR entry is like [x, y, xlab, ylab]
    # where x is recall, y has shape (nc, n_points) with per-class precision
    def plot_pr(kind_tag, filename):
        # find the curve index by name prefix, e.g. 'Precision-Recall(B)' or '(M)'
        idxs = [i for i, name in enumerate(eval_results.curves) if name.startswith(f"Precision-Recall({kind_tag})")]
        if not idxs:
            return
        i = idxs[0]
        x, y, xlab, ylab = eval_results.curves_results[i][0], eval_results.curves_results[i][1], eval_results.curves_results[i][2], eval_results.curves_results[i][3]
        # y shape: (nc, n_points)
        if y.ndim == 1:
            y = y[None, :]
        nc = y.shape[0]
        names = _names(nc, class_names)

        plt.figure(figsize=(6, 5))
        # per-class curves (thin)
        for c in range(nc):
            plt.plot(x, y[c], lw=1, alpha=0.6, label=names[c])
        # mean curve (thick)
        mean_y = y.mean(axis=0)
        plt.plot(x, mean_y, lw=2.5, label="mean", zorder=10)

        plt.xlim(0, 1); plt.ylim(0, 1)
        plt.xlabel(xlab); plt.ylabel(ylab)
        plt.title(f"Precision–Recall ({'Boxes' if kind_tag=='B' else 'Masks'})")
        plt.legend(loc="lower left", ncol=2, fontsize=8, frameon=False)
        savefig_multi(out / filename)

    plot_pr("B", "pr_curve_boxes")
    plot_pr("M", "pr_curve_masks")  # will be skipped if metrics lacks mask curves

    # ------------------------
    # 2) Confusion Matrix (vector heatmap) — includes background
    # ------------------------
    cm = eval_results.confusion_matrix
    mat = cm.matrix.copy().astype(float)          # shape (nc+1, nc+1)
    nc = mat.shape[0] - 1
    names = _names(nc, class_names)
    names_bg = list(names) + ["background"]

    # Row-normalize INCLUDING background column
    row_sums = mat.sum(axis=1, keepdims=True) + 1e-12
    norm = mat / row_sums  # (nc+1, nc+1)

    # --- layout + font sizes ---
    FS_TICKS = 5           # tick label size
    FS_AXIS  = 8           # axis label size
    FS_TITLE = 10          # title size
    FS_TEXT  = 3.2         # overlay text size (very small, but readable)
    PAD_TICK = 2

    fig, ax = plt.subplots(figsize=(9.5, 8.0))   # a bit bigger canvas
    im = ax.imshow(norm, interpolation="nearest", aspect="auto")

    # add colorbar with small ticks
    cb = plt.colorbar(im, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=FS_TICKS)

    # ticks + labels
    ax.set_xticks(range(nc + 1))
    ax.set_xticklabels(names_bg, fontsize=FS_TICKS, rotation=45, ha="right")
    ax.set_yticks(range(nc + 1))
    ax.set_yticklabels(names_bg, fontsize=FS_TICKS)

    ax.tick_params(axis="both", which="major", pad=PAD_TICK)

    # axis titles
    ax.set_xlabel("Predicted", fontsize=FS_AXIS, labelpad=8)
    ax.set_ylabel("True", fontsize=FS_AXIS, labelpad=10)
    ax.set_title("Confusion Matrix (row-normalized, with background)", fontsize=FS_TITLE)

    # give more room for long/rotated tick labels
    plt.subplots_adjust(left=0.30, bottom=0.34, right=0.98, top=0.94)

    # overlay text only for non-zero values
    # (you can raise the threshold if desired, e.g. v > 0.005)
    nz = np.nonzero(norm)
    for r, c in zip(*nz):
        v = norm[r, c]
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=FS_TEXT)

    savefig_multi(out / "confusion_matrix")


    # ------------------------
    # 3) Per-class support (labels) — now `nc` and `names` are defined
    # ------------------------
    true_counts = mat[:-1, :-1].sum(axis=1)
    plt.figure(figsize=(6, 4), dpi=200)
    plt.bar(range(nc), true_counts)
    plt.xticks(range(nc), names, rotation=45, ha="right")
    plt.ylabel("Instances")
    plt.title("Per-class label counts (from CM)")
    savefig_multi(out / "labels_histogram")

    print("Saved vector plots to:", out.resolve())




if __name__ == "__main__":
    
    # Initialize the folder paths
    images_path = r"/home/philipp/Documents/repos/dataset/kitti_det/training/image_2"
    box_path = r"/home/philipp/Documents/repos/dataset/kitti_det/training/label_2"
    seg_path = r"/home/philipp/Documents/repos/dataset/kitti_det/training/instance_2"
    saving_base_path = r"/home/philipp/Documents/repos/dataset/kitti_det/Yolo_Format_seg"

    # Create data.yaml and organize dataset
    #yaml_path = create_data_yaml(images_path, seg_path, box_path, saving_base_path, train_ratio=0.8)
    yaml_path = os.path.join(saving_base_path, 'data.yaml')
    
    # Start training
    # results = train_yolo(yaml_path, epochs=100)

    # evaluate
    results = eval_yolo(yaml_path)
    plot_eval(eval_results=results)
    print("finished")