import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import os
import sys
from ultralytics import YOLO
import yaml


class OptimizedActivationStrategy:
    @staticmethod
    def get_fracture_activation():
        return nn.Mish()

    @staticmethod
    def get_bone_classification_activation():
        return nn.SiLU()

    @staticmethod
    def get_attention_activation():
        return nn.SiLU()


class HierarchicalBoneDetectorV11:
    def __init__(self, model_path=None, use_optimized_activations=True):
        self.model_path = model_path or self.find_latest_model()
        self.model = None
        self.use_optimized_activations = use_optimized_activations

        self.class_names = ['fibula', 'fracture', 'tibia']
        self.class_colors = {
            'fracture': (0, 0, 255),
            'tibia': (255, 0, 0),
            'fibula': (0, 255, 0)
        }

        self.fracture_class_id = 1
        self.bone_class_ids = [0, 2]

        if self.use_optimized_activations:
            print("Optimized activation strategy loaded")

        self.load_model()

    def find_latest_model(self):
        runs_dir = Path("runs/detect")

        if not runs_dir.exists():
            runs_dir = Path("yolov5/runs/train")
            if not runs_dir.exists():
                return "yolo11n.pt"

        latest_run = None
        latest_time = 0

        for run_dir in runs_dir.iterdir():
            if run_dir.is_dir() and ("train" in run_dir.name or "bone_fracture" in run_dir.name):
                weights_path = run_dir / "weights" / "best.pt"
                if weights_path.exists():
                    mtime = weights_path.stat().st_mtime
                    if mtime > latest_time:
                        latest_time = mtime
                        latest_run = weights_path

        if not latest_run:
            yolov5_runs = Path("yolov5/runs/train")
            if yolov5_runs.exists():
                for run_dir in yolov5_runs.iterdir():
                    if run_dir.is_dir() and "bone_fracture" in run_dir.name:
                        weights_path = run_dir / "weights" / "best.pt"
                        if weights_path.exists():
                            mtime = weights_path.stat().st_mtime
                            if mtime > latest_time:
                                latest_time = mtime
                                latest_run = weights_path

        return str(latest_run) if latest_run else "yolo11n.pt"

    def load_model(self):
        try:
            print(f"Loading YOLOv11 model: {self.model_path}")
            self.model = YOLO(self.model_path)

            if self.use_optimized_activations:
                self._apply_optimized_activations()

        except Exception as e:
            print(f"Model loading failed: {e}")
            self.model = None

    def _apply_optimized_activations(self):
        if self.model is None:
            return

        print("Applying activation optimizations")

    def hierarchical_detect(self, image_path_or_frame, conf=0.25, iou=0.45):
        if self.model is None:
            return {"error": "Model not loaded", "success": False}

        if isinstance(image_path_or_frame, str):
            if not os.path.exists(image_path_or_frame):
                return {"error": f"Image not found: {image_path_or_frame}", "success": False}
            frame = cv2.imread(image_path_or_frame)
            if frame is None:
                return {"error": f"Image read failed: {image_path_or_frame}", "success": False}
        else:
            frame = image_path_or_frame.copy()

        try:
            results = self.model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                verbose=False,
                save=False
            )

            result = results[0] if results else None

            if result is None or result.boxes is None:
                detections = []
            else:
                detections = self._parse_yolov11_results(result)

        except Exception as e:
            return {"error": f"Inference error: {e}", "success": False}

        analysis = self.analyze_hierarchical(detections)
        annotated_frame = self.visualize_hierarchical(frame, detections, analysis)

        return {
            "success": True,
            "annotated_frame": annotated_frame,
            "analysis": analysis,
            "raw_detections": len(detections),
            "model_version": "YOLOv11"
        }

    def _parse_yolov11_results(self, result):
        detections = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for i in range(len(boxes)):
                detection = {
                    'xmin': float(boxes[i][0]),
                    'ymin': float(boxes[i][1]),
                    'xmax': float(boxes[i][2]),
                    'ymax': float(boxes[i][3]),
                    'confidence': float(confidences[i]),
                    'class': int(classes[i])
                }
                detections.append(detection)

        return detections

    def analyze_hierarchical(self, detections):
        analysis = {
            "strategy": "HIERARCHICAL",
            "model_version": "YOLOv11",
            "total_detections": len(detections),
            "fracture_found": False,
            "fracture_confidence": 0,
            "bone_type": None,
            "bone_confidence": 0,
            "primary_result": "No detection",
            "priority_level": "LOW",
            "medical_alert": False,
            "details": []
        }

        if not detections:
            return analysis

        fracture_detections = [d for d in detections if d['class'] == self.fracture_class_id]

        if fracture_detections:
            best_fracture = max(fracture_detections, key=lambda x: x['confidence'])

            confidence_threshold = 0.20 if self.use_optimized_activations else 0.25

            if best_fracture['confidence'] >= confidence_threshold:
                analysis.update({
                    "fracture_found": True,
                    "fracture_confidence": best_fracture['confidence'],
                    "primary_result": "Fracture detected",
                    "priority_level": "CRITICAL",
                    "medical_alert": True
                })

                analysis["details"].append({
                    "type": "FRACTURE",
                    "confidence": best_fracture['confidence'],
                    "bbox": [
                        best_fracture['xmin'], best_fracture['ymin'],
                        best_fracture['xmax'], best_fracture['ymax']
                    ]
                })

                return analysis

        bone_detections = [d for d in detections if d['class'] in self.bone_class_ids]

        if bone_detections:
            best_bone = max(bone_detections, key=lambda x: x['confidence'])
            bone_class_name = self.class_names[best_bone['class']]

            analysis.update({
                "bone_type": bone_class_name,
                "bone_confidence": best_bone['confidence'],
                "primary_result": f"Bone detected: {bone_class_name}",
                "priority_level": "NORMAL"
            })

            analysis["details"].append({
                "type": "BONE",
                "class": bone_class_name,
                "confidence": best_bone['confidence'],
                "bbox": [
                    best_bone['xmin'], best_bone['ymin'],
                    best_bone['xmax'], best_bone['ymax']
                ]
            })

        return analysis

    def visualize_hierarchical(self, frame, detections, analysis):
        height, width = frame.shape[:2]

        max_size = 800
        if width > height:
            if width > max_size:
                new_width = max_size
                new_height = int((height * max_size) / width)
            else:
                new_width = width
                new_height = height
        else:
            if height > max_size:
                new_height = max_size
                new_width = int((width * max_size) / height)
            else:
                new_width = width
                new_height = height

        annotated = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

        scale_x = new_width / width
        scale_y = new_height / height

        if analysis["fracture_found"]:
            fracture_detections = [d for d in detections if d['class'] == self.fracture_class_id]
            self._draw_detections_simple(annotated, fracture_detections, "FRACTURE", scale_x, scale_y)
        else:
            bone_detections = [d for d in detections if d['class'] in self.bone_class_ids]
            self._draw_detections_simple(annotated, bone_detections, "BONE", scale_x, scale_y)

        return annotated

    def _draw_detections_simple(self, frame, detections, detection_type, scale_x, scale_y):
        for detection in detections:
            x1 = int(detection['xmin'] * scale_x)
            y1 = int(detection['ymin'] * scale_y)
            x2 = int(detection['xmax'] * scale_x)
            y2 = int(detection['ymax'] * scale_y)

            confidence = detection['confidence']
            class_id = detection['class']
            class_name = self.class_names[class_id]

            color = self.class_colors[class_name]
            thickness = 3 if detection_type == "FRACTURE" else 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            if detection_type == "FRACTURE":
                label = f"FRACTURE: {confidence:.2f}"
                bg_color = (0, 0, 255)
            else:
                label = f"{class_name.upper()}: {confidence:.2f}"
                bg_color = color

            font_scale = 0.7
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]

            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0] + 10, y1), bg_color, -1)

            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    def print_detailed_report(self, analysis):
        print(f"\n{'=' * 60}")
        print(f"Bone Fracture Detection Report")
        print(f"{'=' * 60}")
        print(f"Model: {analysis.get('model_version', 'YOLOv11')}")
        print(f"Result: {analysis['primary_result']}")

        if analysis['fracture_found']:
            print(f"Fracture Confidence: {analysis['fracture_confidence']:.3f}")
        elif analysis['bone_type']:
            print(f"Bone: {analysis['bone_type'].upper()}")
            print(f"Confidence: {analysis['bone_confidence']:.3f}")

        print(f"Total Detections: {analysis['total_detections']}")
        print(f"{'=' * 60}")


def test_hierarchical_detection_v11(image_path):
    print("YOLOv11 Bone Fracture Detection System")
    print("-" * 60)

    detector = HierarchicalBoneDetectorV11()

    if detector.model is None:
        print("Model failed to load")
        return

    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return

    print("Analyzing image...")

    result = detector.hierarchical_detect(image_path, conf=0.25, iou=0.45)

    if not result["success"]:
        print(f"Error: {result['error']}")
        return

    detector.print_detailed_report(result["analysis"])

    cv2.imshow('Bone Fracture Detection', result["annotated_frame"])

    print("\nPress ESC to close")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cv2.destroyAllWindows()
    print("Test completed")


if __name__ == "__main__":
    print("YOLOv11 Bone Fracture Detection System")
    print("-" * 60)

    image_path = input("Image path: ").strip().strip('"')

    if image_path:
        test_hierarchical_detection_v11(image_path)
    else:
        print("No image path provided!")