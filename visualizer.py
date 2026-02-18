import cv2
import numpy as np
import os
from datetime import datetime


class ImageEvidenceExporter:
    def __init__(self, folder="detections_output"):
        self.folder = folder
        if not os.path.exists(self.folder): os.makedirs(self.folder)

    def create_evidence(self, frame, roi, text, bbox):
        """Pregătește imaginea de dovadă."""
        x, y, w, h = bbox
        canvas = frame.copy()

        # Zoom PiP procesat
        zoom = cv2.resize(roi, (320, 90))
        zoom = cv2.copyMakeBorder(zoom, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=[255, 255, 255])

        # Inserare zoom prin slicing de matrici
        canvas[20:20 + zoom.shape[0], 20:20 + zoom.shape[1]] = zoom
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 3)
        return canvas

    def save_result(self, img, plate_text):
        fname = f"{plate_text}_{datetime.now().strftime('%H%M%S')}.jpg"
        cv2.imwrite(os.path.join(self.folder, fname), img)