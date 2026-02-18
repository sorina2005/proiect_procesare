import cv2
import numpy as np
import os
from datetime import datetime

class ImageEvidenceExporter:
    def __init__(self, folder="detections_output"):
        self.folder = folder
        if not os.path.exists(folder): os.makedirs(folder)

    def create_evidence(self, frame, roi, text, bbox): # Rezolva AttributeError
        x, y, w, h = bbox
        canvas = frame.copy()
        zoom = cv2.resize(roi, (320, 90))
        zoom = cv2.copyMakeBorder(zoom, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        canvas[20:20+zoom.shape[0], 20:20+zoom.shape[1]] = zoom
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(canvas, f"VALIDAT: {text}", (x, y-10), 0, 0.7, (0, 255, 0), 2)
        return canvas

    def save_result(self, img, text):
        path = os.path.join(self.folder, f"{text}_{datetime.now().strftime('%H%M%S')}.jpg")
        cv2.imwrite(path, img)