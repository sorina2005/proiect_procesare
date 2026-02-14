import cv2
import numpy as np
import os
from datetime import datetime


class ImageEvidenceExporter:
    """
    clasa responsabila cu generarea rapoartelor vizuale prin tehnici
    de insertie tip picture-in-picture si adnotari grafice.
    """

    def __init__(self, folder="detections_output"):
        # initializarea directorului de iesire pentru stocarea persistenta a datelor
        self.folder = folder
        if not os.path.exists(folder): os.makedirs(folder)

    def _add_fancy_corners(self, img, x, y, w, h):
        """
        implementarea unei interfete grafice de tip hud (heads-up display)
        pentru evidentierea obiectului detectat.
        """
        c = (0, 255, 0);  # constanta de culoare pentru succes (verde)
        t = 3;  # grosimea liniei in pixeli
        l = 30  # lungimea segmentelor de colt

        # trasarea segmentelor rectilinii pentru fiecare vertex al bounding-box-ului
        # coltul stanga-sus
        cv2.line(img, (x, y), (x + l, y), c, t);
        cv2.line(img, (x, y), (x, y + l), c, t)
        # coltul dreapta-sus
        cv2.line(img, (x + w, y), (x + w - l, y), c, t);
        cv2.line(img, (x + w, y), (x + w, y + l), c, t)
        # coltul stanga-jos
        cv2.line(img, (x, y + h), (x + l, y + h), c, t);
        cv2.line(img, (x, y + h), (x, y + h - l), c, t)
        # coltul dreapta-jos
        cv2.line(img, (x + w, y + h), (x + w - l, y + h), c, t);
        cv2.line(img, (x + w, y + h), (x + w, y + h - l), c, t)

    def generate_report(self, frame, roi, text, bbox):
        """
        compune imaginea finala prin tehnici de slicing si alpha blending.
        """
        x, y, w, h = bbox
        canvas = frame.copy()

        # 1. insertie tip zoom (pip - picture-in-picture)
        # redimensionam roi-ul pentru a fi lizibil intr-un colt al imaginii
        zoom = cv2.resize(roi, (300, 80))
        zoom = cv2.copyMakeBorder(zoom, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        canvas[20:20 + zoom.shape[0], 20:20 + zoom.shape[1]] = zoom

        # 2. aplicarea elementelor de design asistat pentru localizarea placutei
        self._add_fancy_corners(canvas, x, y, w, h)

        # 3. generarea unui banner semi-transparent pentru lizibilitatea textului
        # folosim formula de combinare liniara: $I_{out} = \alpha \cdot I_{foreground} + (1 - \alpha) \cdot I_{background}$
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x, y - 40), (x + w, y), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)
        cv2.putText(canvas, f"ID: {text}", (x + 5, y - 10), 0, 0.8, (255, 255, 255), 2)

        # 4. serializarea datelor pe suport magnetic cu timestamp pentru indexare
        ts = datetime.now().strftime("%H%M%S")
        cv2.imwrite(f"{self.folder}/{text}_{ts}.jpg", canvas)

    def add_debug_info(self, frame, blur_val, lum_val):
        """
        afisarea parametrilor optici in timp real pentru monitorizarea
        starii sistemului de achizitie.
        """
        h, w = frame.shape[:2]
        # zona de background pentru textul de debug
        cv2.rectangle(frame, (10, h - 60), (250, h - 10), (0, 0, 0), -1)

        # adnotarea indicilor de calitate calculati anterior
        cv2.putText(frame, f"Blur Index: {blur_val:.2f}", (20, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Avg Lum: {lum_val:.2f}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)