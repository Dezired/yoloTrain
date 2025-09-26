# visualize yolo segmentations
from ultralytics import YOLO
import cv2
import numpy as np
import yaml
import os

ckptPath =  'yolo11x-seg.pt' # coco pretrained
ckptPath2 = "/home/philipp/Documents/repos/yoloKitti/yolo_runs/fine_tuning_seg/weights/best.pt" # custom train

model = YOLO(ckptPath)
model2 = YOLO(ckptPath2)

dataYAML = "/home/philipp/Documents/repos/dataset/kitti_det/Yolo_Format_seg/data.yaml"
with open(dataYAML, 'r') as f:
    data = yaml.load(f, Loader=yaml.SafeLoader)

images = data['path'] + '/val' + '/images'
conv_labels = data['path'] + '/val' + '/labels'
class_names = data['names']

for img_file in os.listdir(images):
    if img_file.endswith('.png') or img_file.endswith('.jpg'):
        img_path = os.path.join(images, img_file)
        # Load image
        img_bgr = cv2.imread(img_path)
        img_bgr2 = img_bgr.copy()
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
       
        results = model.predict(img_rgb, conf=0.25, iou=0.25, verbose=False, retina_masks=True)  # list of Results objects
        for r in results: 
           
           for ci, c in enumerate(r):
                label  = c.names[c.boxes.cls.tolist().pop()]
                print("coco class:", label)
                contour = c.masks.xy.pop()
                contour = contour.astype(np.int32)
                contour = contour.reshape((-1, 1, 2))
                overlay = img_bgr.copy()
                cv2.drawContours(overlay, [contour], -1, (0, 0, 255), thickness=cv2.FILLED)
                alpha = 0.5  # adjust transparency here (0.0 - 1.0)
                img_bgr = cv2.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0)

        results = model.predict(img_rgb, conf=0.25, iou=0.25, verbose=False, retina_masks=False)  # list of Results objects
        for r in results: 
           
           for ci, c in enumerate(r):
                label  = c.names[c.boxes.cls.tolist().pop()]
                contour = c.masks.xy.pop()
                contour = contour.astype(np.int32)
                contour = contour.reshape((-1, 1, 2))
                _= cv2.drawContours(img_bgr, [contour], -1, (255, 0, 0), thickness=1)

        results = model2.predict(img_rgb, conf=0.25, iou=0.25, verbose=False, retina_masks=False)  # list of Results objects
        for r in results: 
           for ci, c in enumerate(r):
                label  = c.names[c.boxes.cls.tolist().pop()]
                contour = c.masks.xy.pop()
                contour = contour.astype(np.int32)
                contour = contour.reshape((-1, 1, 2))
                _= cv2.drawContours(img_bgr2, [contour], -1, (255, 0, 0), thickness=1)
                print("kitti class:", label)
        cv2.imshow("segmentation1", img_bgr)
        cv2.imshow("segmentation2", img_bgr2)
        cv2.waitKey(0)
cv2.destroyAllWindows()