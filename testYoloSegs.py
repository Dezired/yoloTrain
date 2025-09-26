# show yolo seg from /home/philipp/Documents/repos/dataset/kitti_det/Yolo_Format_seg/data.yaml
# test segmentations
from ultralytics import YOLO
import cv2
import os
import numpy as np
import yaml
from matplotlib import pyplot as plt
import colorsys

HSV_mapping = {
#  ID:  [ H_min, H_max,    S,   v ]
    0:  [  0.00,  1.00, 0.00, 0.0 ], # Background
    1:  [  0.00,  1.00, 1.00, 0.9 ], # Vehicle linked to box
    2:  [  0.00,  1.00, 1.00, 0.9 ], # Pedestrian linked to box
    3:  [  0.00,  1.00, 0.40, 0.6 ], # Vehicle or Pedestrian without box 
}

def get_rgb_from_id(instance_id, hue_min=0, hue_max=1, saturation=0.9, value=0.9):
    """Map an instance/bbox id to a unique color.

    Args:
        instance_id (int): Value representing a unique id.
        hue_min (float, optional): Minimum value for the hue range in which this id should be mapped. Should be greater than or equal to 0. Default: 0
        hue_max (float, optional): Maximum value for the hue range in which this id should be mapped. If larger than 1, hue value will loop back to 0. Default: 1
        saturation (float, optional): Value between 0 and 1 for saturation. Default: 0.9
        value (float, optional): Value between 0 and 1 for brightness. Default: 0.9

    Returns:
        np.array[(3,)]: Array containing the RGB values for this instance id, with values between 0 and 1.
    """
    assert isinstance(instance_id, (int, np.int32)), f"instance_id should be of type 'int', not '{type(instance_id)}'"
    assert isinstance(hue_min, (int, float)) and isinstance(hue_max, (int, float)), f"hue_min and hue_max should be of type 'float', not '{type(hue_min)}' and '{type(hue_max)}'"
    assert isinstance(saturation, (int, float)) and saturation >= 0 and saturation <= 1, f"saturation should be a float between 0 and 1, not '{saturation}'"
    assert isinstance(value, (int, float)) and value >= 0 and value <= 1, f"value should be a float between 0 and 1, not '{value}'"
    
    # Golden angle: equally distributed colors but as far appart as possible; Hue will be between 0 and 1
    golden_angle = 137/360
    h = (instance_id*golden_angle) % 1
    # Scale hue in range (hue_min, hue_max)
    h = h*(hue_max-hue_min) + hue_min
    # Get rgb values
    rgb = np.array(colorsys.hsv_to_rgb(h, saturation, value))
    return rgb


dataYAML = "/home/philipp/Documents/repos/dataset/kitti_det/Yolo_Format_seg/data.yaml"
with open(dataYAML, 'r') as f:
    data = yaml.load(f, Loader=yaml.SafeLoader)

images = data['path'] + '/val' + '/images'
conv_labels = data['path'] + '/val' + '/labels'
class_names = data['names']


model = YOLO("/home/philipp/Documents/repos/yoloKitti/yolo_runs/fine_tuning_seg/weights/best.pt")

for img_file in os.listdir(images):
    if img_file.endswith('.png') or img_file.endswith('.jpg'):
        img_path = os.path.join(images, img_file)
        conv_label_path = os.path.join(conv_labels, img_file.replace('.png', '.txt').replace('.jpg', '.txt'))
        
        # Load image
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        yoloImg = img_rgb.copy()
        # predict
        results = model.predict(img_rgb, conf=0.25, iou=0.25, verbose=False)  # list of Results objects
        result = results[0]  # first image in batch
        color_map = []
        for i, (cls, mask) in enumerate(zip(result.boxes.cls, result.masks.xy)):
            hue_min, hue_max, saturation, value = HSV_mapping.get(cls, [0, 1, 1, 1])
            color_map.append(get_rgb_from_id(int(i), hue_min, hue_max, saturation=saturation, value=value))
        color_map = np.array(color_map)
        # plot masks on yoloImg
        instance_img = np.zeros(img.shape, dtype=np.float32)
        for i, mask in enumerate(result.masks.xy):
            mask = mask.astype(np.int32)
            cv2.fillPoly(instance_img, [mask], color_map[i])
        alpha = 0.6
        yoloImg[:] = yoloImg[:] * 0.5
        mask = instance_img.sum(axis=2) > 0
        yoloImg[mask] = yoloImg[mask] * (1 - alpha) + instance_img[mask] * 256 * alpha

        plt.figure()
        plt.imshow(yoloImg)
        plt.title(f"YOLOv8 Segmentation for {img_file}")
        plt.axis('off')
        plt.legend()
        plt.show()
        # read org gt img:
        instImgPath = '/home/philipp/Documents/repos/dataset/kitti_det/training/instance_2/' + img_file
        inst = cv2.imread(instImgPath, cv2.IMREAD_UNCHANGED) 
        uniques, instance_map = np.unique(inst, return_inverse=True)
        color_map = []
        valid_indices = []
        for idx, instance_id in enumerate(uniques):
            segm_class = instance_id // 1000
            box_id = instance_id % 1000
            if segm_class == 0 or segm_class == 3:
                continue  # Skip background or ignored
            hue_min, hue_max, saturation, value = HSV_mapping.get(segm_class, [0, 1, 1, 1])
            color_map.append(get_rgb_from_id(int(box_id), hue_min, hue_max, saturation=saturation, value=value))
            valid_indices.append(idx)
        color_map = np.array(color_map)
        # Build a mask for valid indices
        valid_mask = np.isin(instance_map, valid_indices)
        # Map valid indices to color_map indices
        color_idx_map = np.full(instance_map.shape, -1, dtype=int)
        for color_idx, unique_idx in enumerate(valid_indices):
            color_idx_map[instance_map == unique_idx] = color_idx
        # Create colored instance image
        instance_img = np.zeros(inst.shape + (3,), dtype=np.float32)
        mask = color_idx_map >= 0
        instance_img[mask] = color_map[color_idx_map[mask]]
        alpha = 0.6
        # img_rgb[:] = img_rgb[:] * 0.5
        img_rgb[mask] = img_rgb[mask] * (1 - alpha) + instance_img[mask] * 256 * alpha

        # load and display ground truth segmentation
        if os.path.exists(conv_label_path):
            with open(conv_label_path, 'r') as f:
                conv_gt_labels = f.readlines()
            for line in conv_gt_labels:
                print(f"Processing line: {line.strip()}")
                classID = line.split()[0]
                class_name = class_names[int(classID)]
                contour = line.split()[1:]
                contour = np.array(contour, dtype=np.float32).reshape(-1, 2)
                h,w = img_rgb.shape[:2]
                contour[:,0] = contour[:,0] * w
                contour[:,1] = contour[:,1] * h
                if class_name == 'car':
                    color = (255, 0, 0)  # red for Car
                elif class_name == 'pedestrian':
                    color = (0, 255, 0)  # green for Pedestrian
                cv2.drawContours(img_rgb, [contour.astype(np.int32)], -1, color, 2)
            plt.figure()
            plt.imshow(img_rgb)
            plt.title(f"converted GT Segmentation for {img_file}")
            plt.axis('off')
            plt.legend()
            plt.show()
        else:
            print(f"No converted GT Labels for {img_file}")
        
        
        print("-------")
            
