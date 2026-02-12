import sys
import os
import numpy as np
import cv2

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.detector import EmotionDetector

def test_detector():
    print("Initializing detector...")
    detector = EmotionDetector()
    
    # Create a dummy image (black square)
    # DeepFace might fail to detect a face in a black square, but it shouldn't crash.
    # To test face detection, we ideally need a real face, but for now let's just ensure the code runs.
    dummy_image = np.zeros((300, 300, 3), dtype=np.uint8)
    
    print("Running detection on dummy image...")
    results = detector.detect_emotion(dummy_image)
    
    print(f"Results: {results}")
    print("Test passed (no crash).")

if __name__ == "__main__":
    test_detector()
