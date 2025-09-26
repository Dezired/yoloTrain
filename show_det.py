from utils import perform_detection_and_nms, draw_detection_output, evaluate_detections, calculate_precision_recall, parse_label_file, compute_ap_kitti, precision_recall_curve, plot_pr_curves, filter_gt_by_difficulty, evaluate_detections2
from ultralytics import YOLO
import cv2
import random
import os
import numpy as np
from matplotlib import pyplot as plt
import yaml

target_class = "car"

try:
    model = YOLO("/home/philipp/Documents/repos/yoloKitti/yolo_runs/fine_tuning/weights/best.pt")
    ###############
    #### G.T. Label
    ###############
    kitti_main_path = "/home/philipp/Documents/repos/dataset/kitti_det"
    kitti_labels_path = os.path.join(kitti_main_path, 'training', 'label_2')

    kitti_training_labels = os.listdir(kitti_labels_path)
    kitti_training_labels_paths = [os.path.join(kitti_labels_path, label_file) for label_file in kitti_training_labels]

    results_dict_all = {"Easy": [], "Moderate": [], "Hard": []}
    total_gt_all = {"Easy": 0, "Moderate": 0, "Hard": 0}

    for analysis_file_index in range(len(kitti_training_labels_paths)):


        sample_label = parse_label_file(kitti_training_labels_paths[analysis_file_index])
        # print('The G.T. Objects and Their Meta Data')
        # print(sample_label)

        ###############
        #### Image Side
        ###############
        img_name = kitti_training_labels_paths[analysis_file_index].split("label_2")[1].replace(".txt", ".png")
        sample_image = cv2.imread("/home/philipp/Documents/repos/dataset/kitti_det/training/image_2" + img_name)
        sample_image_rgb = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)

        ## open yaml file to match class ids with their names
        class_name_2_ids = dict()

        with open(r"/home/philipp/Documents/repos/dataset/kitti_det/Yolo_Format/data.yaml") as stream:
            try:
                tuned_model_class_names = yaml.safe_load(stream)['names']
                for idx, class_name in enumerate(tuned_model_class_names):
                    class_name_2_ids[class_name] = idx
            except yaml.YAMLError as exc:
                print(exc)

        ids_2_class_name = {value: key for key, value in class_name_2_ids.items()}

        print(class_name_2_ids)
        print(ids_2_class_name)

        det_boxes, det_class_ids, det_scores = perform_detection_and_nms(model, sample_image_rgb, det_conf= 0.01, nms_thresh= 0.25) # set det_conf low for ap
        if det_boxes.ndim == 1:
            det_boxes = np.reshape(det_boxes, (1,4))
            det_class_ids = [det_class_ids]
            det_scores = [det_scores]
        else:
            pass
        ## create a list from detection boxes, class ids, und scores
        model_pred_detections = []
        for box, class_id, score in zip(det_boxes, det_class_ids, det_scores):
            class_name = ids_2_class_name[class_id].lower()
            if class_name != target_class:
                continue
            model_pred_detections.append({
                                "bounding_box": box.tolist(),
                                "object_name": class_name,
                                "confidence": float(score)
                            })
        # Display results
        pred_draw_image = draw_detection_output(sample_image_rgb, model_pred_detections)
        # cv2.imwrite('KITTI_Pred_draw_image.png', pred_draw_image[:,:,::-1])
        # cv2.imshow("KITTI_Pred", pred_draw_image[:,:,::-1])
        
        ## 3. Get the G.T. coordinatges
        gt_detections = []   
        for gt_object in sample_label:
            class_name = gt_object['Type'].lower()

            if class_name == 'dontcare' or class_name != target_class:
                continue
            
            x_min, y_min, x_max, y_max= gt_object["BBox_xmin"], gt_object["BBox_ymin"], gt_object["BBox_xmax"], gt_object["BBox_ymax"]
            gt_detections.append({
                                "bounding_box": [x_min, y_min, x_max, y_max],
                                "object_name": class_name.lower(),
                                "occlusion": int(gt_object["Occluded"]),
                                "truncation": float(gt_object["Truncated"]),
                                "confidence": float(1.0)
                            })
        # Display results
        # gt_draw_image = draw_detection_output(sample_image_rgb, gt_detections)
        # cv2.imwrite('GT_draw_image.png', gt_draw_image[:,:,::-1])
        # cv2.imshow("GT", gt_draw_image[:,:,::-1])
        
        # ## 4. Evaluate the predicted detections with G.T. detections
        # print("# predicted boxes: {}".format(len(model_pred_detections)))
        # print("# G.T. boxes: {}".format(len(gt_detections)))
        # tp, fp, fn, tp_boxes, fp_boxes, fn_boxes = evaluate_detections(model_pred_detections, gt_detections)
        # pred_precision, pred_recall = calculate_precision_recall(tp, fp, fn)
        # print(f"TP: {tp}, FP: {fp}, FN: {fn}")
        # print(f"Precision: {pred_precision}, Recall: {pred_recall}")

        for diff in ["Easy", "Moderate", "Hard"]:
            gt_split = filter_gt_by_difficulty(gt_detections, diff)
            results, total_gt = evaluate_detections2(model_pred_detections, gt_split)
            results_dict_all[diff].extend(results)
            total_gt_all[diff] += total_gt
        
    final_results = {}
    for diff in ["Easy", "Moderate", "Hard"]:
        prec, rec = precision_recall_curve(results_dict_all[diff], total_gt_all[diff])
        final_results[diff] = (prec, rec)
    plot_pr_curves(final_results, target_class)
    cv2.waitKey(0)
except KeyboardInterrupt:
    cv2.destroyAllWindows()
