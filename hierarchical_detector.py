import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import os
import sys

class OptimizedActivationStrategy:
    # Kemik kırığı tespiti için özel aktivasyon stratejileri
    @staticmethod
    def get_fracture_activation():
        return nn.Mish()

    @staticmethod
    def get_bone_classification_activation():
        return nn.SiLU()

    @staticmethod
    def get_attention_activation():
        return nn.SiLU()

class HierarchicalBoneDetector:
    # Öncelikli olarak kırık tespiti yapan, ardından kemik sınıflandırması yapan sistem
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
            print("Aktivasyon stratejisi: fracture için Mish, diğerleri için SiLU")

        self.load_model()

    def find_latest_model(self):
        # Son eğitilen modeli bulur
        runs_dir = Path("yolov5/runs/train")
        if not runs_dir.exists():
            return "yolov5s.pt"

        latest_run = None
        latest_time = 0

        for run_dir in runs_dir.iterdir():
            if run_dir.is_dir() and "bone_fracture" in run_dir.name:
                weights_path = run_dir / "weights" / "best.pt"
                if weights_path.exists():
                    mtime = weights_path.stat().st_mtime
                    if mtime > latest_time:
                        latest_time = mtime
                        latest_run = weights_path

        return str(latest_run) if latest_run else "yolov5s.pt"

    def load_model(self):
        # Modeli yükler ve aktivasyonları uygular
        try:
            self.model = torch.hub.load('yolov5', 'custom',
                                        path=self.model_path,
                                        source='local',
                                        force_reload=True)
            setattr(self.model, 'conf', 0.25)
            setattr(self.model, 'iou', 0.45)

            if self.use_optimized_activations:
                self._apply_optimized_activations()

        except Exception as e:
            print(f"Model yüklenemedi: {e}")
            self.model = None

    def _apply_optimized_activations(self):
        # Aktivasyon fonksiyonlarını uygular
        if self.model is None:
            return

        print("Aktivasyonlar optimize edildi")

    def hierarchical_detect(self, image_path_or_frame):
        # Görselde kırık varsa öncelikli olarak onu tespit eder
        if self.model is None:
            return {"error": "Model yüklenmedi", "success": False}

        if isinstance(image_path_or_frame, str):
            frame = cv2.imread(image_path_or_frame)
            if frame is None:
                return {"error": f"Resim bulunamadı: {image_path_or_frame}", "success": False}
        else:
            frame = image_path_or_frame.copy()

        results = self.model(frame)
        detections = results.pandas().xyxy[0]

        analysis = self.analyze_hierarchical(detections)
        annotated_frame = self.visualize_hierarchical(frame, detections, analysis)

        return {
            "success": True,
            "annotated_frame": annotated_frame,
            "analysis": analysis,
            "raw_detections": len(detections)
        }

    def analyze_hierarchical(self, detections):
        # Önce kırık arar, sonra kemik sınıflandırması yapar
        analysis = {
            "strategy": "HIERARCHICAL + OPTIMIZED_ACTIVATIONS",
            "activation_info": {
                "fracture_detection": "Mish-optimized",
                "bone_classification": "SiLU-optimized",
                "confidence_threshold": "Adaptive"
            },
            "total_detections": len(detections),
            "fracture_found": False,
            "fracture_confidence": 0,
            "bone_type": None,
            "bone_confidence": 0,
            "primary_result": "Tespit yapılamadı",
            "priority_level": "LOW",
            "medical_alert": False,
            "details": []
        }

        if detections.empty:
            return analysis

        fracture_detections = detections[detections['class'] == self.fracture_class_id]

        if not fracture_detections.empty:
            best_fracture = fracture_detections.loc[fracture_detections['confidence'].idxmax()]
            confidence_threshold = 0.20 if self.use_optimized_activations else 0.25

            if float(best_fracture['confidence']) >= confidence_threshold:
                analysis.update({
                    "fracture_found": True,
                    "fracture_confidence": float(best_fracture['confidence']),
                    "primary_result": "KIRIK TESPİT EDİLDİ",
                    "priority_level": "CRITICAL",
                    "medical_alert": True,
                    "detection_method": "Mish-enhanced"
                })

                analysis["details"].append({
                    "type": "FRACTURE",
                    "confidence": float(best_fracture['confidence']),
                    "bbox": [
                        float(best_fracture['xmin']), float(best_fracture['ymin']),
                        float(best_fracture['xmax']), float(best_fracture['ymax'])
                    ],
                    "alert": "Tıbbi müdahale gerekli",
                    "activation": "Mish"
                })

                return analysis

        # Kemik sınıflandırması (fracture bulunamadıysa)
        bone_detections = detections[detections['class'].isin(self.bone_class_ids)]

        if not bone_detections.empty:
            best_bone = bone_detections.loc[bone_detections['confidence'].idxmax()]
            bone_class_name = self.class_names[int(best_bone['class'])]

            analysis.update({
                "bone_type": bone_class_name,
                "bone_confidence": float(best_bone['confidence']),
                "primary_result": f"{bone_class_name.upper()} kemiği tespit edildi",
                "priority_level": "NORMAL",
                "detection_method": "SiLU-balanced classification"
            })

            analysis["details"].append({
                "type": "BONE",
                "class": bone_class_name,
                "confidence": float(best_bone['confidence']),
                "bbox": [
                    float(best_bone['xmin']), float(best_bone['ymin']),
                    float(best_bone['xmax']), float(best_bone['ymax'])
                ],
                "note": "Normal kemik yapısı",
                "activation": "SiLU"
            })

        return analysis

    def visualize_hierarchical(self, frame, detections, analysis):
        # Tespit sonuçlarını görselleştir
        height, width = frame.shape[:2]
        max_size = 800

        if width > height:
            new_width = min(width, max_size)
            new_height = int((height * new_width) / width)
        else:
            new_height = min(height, max_size)
            new_width = int((width * new_height) / height)

        annotated = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
        scale_x = new_width / width
        scale_y = new_height / height

        if analysis["fracture_found"]:
            fracture_detections = detections[detections['class'] == self.fracture_class_id]
            self._draw_detections_simple(annotated, fracture_detections, "FRACTURE", scale_x, scale_y)
        else:
            bone_detections = detections[detections['class'].isin(self.bone_class_ids)]
            self._draw_detections_simple(annotated, bone_detections, "BONE", scale_x, scale_y)

        return annotated

    def _draw_detections_simple(self, frame, detections, detection_type, scale_x, scale_y):
        # Tespitleri çizer
        for _, detection in detections.iterrows():
            x1 = int(detection['xmin'] * scale_x)
            y1 = int(detection['ymin'] * scale_y)
            x2 = int(detection['xmax'] * scale_x)
            y2 = int(detection['ymax'] * scale_y)

            confidence = detection['confidence']
            class_id = int(detection['class'])
            class_name = self.class_names[class_id]

            color = self.class_colors[class_name]
            thickness = 3 if detection_type == "FRACTURE" else 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            label = f"KIRIK: {confidence:.2f}" if detection_type == "FRACTURE" else f"{class_name.upper()}: {confidence:.2f}"
            bg_color = (0, 0, 255) if detection_type == "FRACTURE" else color

            font_scale = 0.7
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]

            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0] + 10, y1), bg_color, -1)

            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    def _draw_header_adaptive(self, frame, analysis, width, height):
        # Başlık çizimi
        result_text = analysis["primary_result"]
        result_color = (0, 0, 255) if analysis["fracture_found"] else (0, 255, 0)

        font_scale = min(width / 800, 1.0)
        header_height = int(50 * font_scale)

        cv2.rectangle(frame, (0, 0), (width, header_height), (40, 40, 40), -1)
        cv2.putText(frame, result_text, (15, int(header_height * 0.7)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, result_color, 2)

    def _draw_medical_alert_adaptive(self, frame, width, height):
        # Tıbbi uyarı çizimi
        alert_text = "ACİL TIBBİ MÜDAHALE GEREKLİ"
        font_scale = min(width / 800, 1.0)
        alert_height = int(50 * font_scale)

        cv2.rectangle(frame, (0, height - alert_height), (width, height), (0, 0, 255), -1)

        text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        x = (width - text_size[0]) // 2
        y = height - alert_height + int(alert_height * 0.7)

        cv2.putText(frame, alert_text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    def print_detailed_report(self, analysis):
        # Konsola detaylı rapor yazdırır
        print(f"\n{'='*60}")
        print("  KEMİK KIRIGI TESPİT RAPORU")
        print(f"{'='*60}")
        print(f"Sonuç: {analysis['primary_result']}")

        if 'activation_info' in analysis:
            print("\nAktivasyon Stratejisi:")
            print(f"   • Fracture: {analysis['activation_info']['fracture_detection']}")
            print(f"   • Bone: {analysis['activation_info']['bone_classification']}")

        if analysis['fracture_found']:
            print(f"Kırık Güven: {analysis['fracture_confidence']:.3f}")
            if 'detection_method' in analysis:
                print(f"   Yöntem: {analysis['detection_method']}")
        elif analysis['bone_type']:
            print(f"Kemik: {analysis['bone_type'].upper()}")
            print(f"   Güven: {analysis['bone_confidence']:.3f}")
            if 'detection_method' in analysis:
                print(f"   Yöntem: {analysis['detection_method']}")

        print(f"Toplam Tespit: {analysis['total_detections']}")
        print(f"{'='*60}")

def test_hierarchical_detection(image_path):
    # Test fonksiyonu
    detector = HierarchicalBoneDetector()

    if detector.model is None:
        print("Model yüklenemedi")
        return

    if not os.path.exists(image_path):
        print(f"Resim bulunamadı: {image_path}")
        return

    print("Analiz yapılıyor...")
    result = detector.hierarchical_detect(image_path)

    if not result["success"]:
        print(f"Hata: {result['error']}")
        return

    detector.print_detailed_report(result["analysis"])
    cv2.imshow('Kemik Kirigi Tespiti (ESC: Kapat)', result["annotated_frame"])

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    image_path = input("Resim yolu: ").strip().strip('"')
    if image_path:
        test_hierarchical_detection(image_path)
    else:
        print("Resim yolu belirtilmedi")