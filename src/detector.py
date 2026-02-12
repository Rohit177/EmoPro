import cv2
import numpy as np
from deepface import DeepFace
from ultralytics import YOLO
import os
import urllib.request

class EmotionDetector:
    def __init__(self):
        # Using YOLO11 nano model
        self.model_path = "yolo11n.pt"
        self.model = YOLO(self.model_path)

    def detect_emotion(self, image):
        """
        Detect faces and emotions in the given image.
        Args:
            image: numpy array (BGR).
        Returns:
            List of dictionaries containing 'region' and 'dominant_emotion'.
        """
        faces = []
        try:
            # Run YOLO inference
            results = self.model(image, verbose=False)
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Check confidence
                    if box.conf[0] < 0.4:
                        continue
                        
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                    
                    # Ensure coordinates are within image bounds
                    h_img, w_img = image.shape[:2]
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, w_img - x)
                    h = min(h, h_img - y)
                    
                    if w < 10 or h < 10:
                        continue

                    # Crop face
                    face_img = image[y:y+h, x:x+w]
                    
                    # Analyze emotion
                    # If we are using the face model, we can skip detection.
                    # If we are using the standard model (person detection), we should let DeepFace detect the face within the person crop.
                    backend = 'skip' if 'face' in self.model_path else 'opencv'
                    
                    try:
                        objs = DeepFace.analyze(
                            img_path=face_img,
                            actions=['emotion'],
                            detector_backend=backend,
                            enforce_detection=False,
                            silent=True
                        )
                        
                        if objs:
                            emotion_data = objs[0]
                            faces.append({
                                'region': {'x': x, 'y': y, 'w': w, 'h': h},
                                'dominant_emotion': emotion_data['dominant_emotion'],
                                'emotion': emotion_data['emotion']
                            })
                    except Exception as e:
                        # DeepFace might fail on very small or blurry faces
                        pass
                        
        except Exception as e:
            print(f"Error during detection: {e}")
            
        return faces
