import cv2
import numpy as np
import easyocr


class AlprEngine:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False)

    def deskew_plate(self, frame, approx):
        pts = approx.reshape(4, 2)
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1);
        rect[0] = pts[np.argmin(s)];
        rect[2] = pts[np.argmax(s)]
        d = np.diff(pts, axis=1);
        rect[1] = pts[np.argmin(d)];
        rect[3] = pts[np.argmax(d)]
        dst = np.array([[0, 0], [400, 0], [400, 100], [0, 100]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(frame, M, (400, 100))

    def get_plate_candidates(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 75, 75)
        edged = cv2.Canny(blur, 50, 200)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edged, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if 1500 < area < 90000:
                approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(c)
                    if 2.1 < (w / h) < 6.0:
                        roi = self.deskew_plate(frame, approx)
                        candidates.append((roi, (x, y, w, h)))
        return candidates, dilated

    def advanced_ocr(self, roi):
        """Procesare optimizata pentru ecrane de telefon si eliminarea confuziei V/M."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 1. CLAHE: Normalizeaza lumina pe suprafata placutei
        # Aceasta tehnica imbunatateste contrastul local fara a amplifica zgomotul digital.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 2. Denoising: Un blur Gaussian usor (3x3)
        # Previne interpretarea pixelilor ecranului ca fiind fragmente de litere.
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # 3. Binarizare Adaptiva cu bloc marit la 13
        # Ajuta la mentinerea formei literelor groase specifice formatului RO.
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 13, 2)

        # 4. Operatie Morfologica 'Opening'
        # Elimina micile puncte albe parazite care pot aparea din reflexii.
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        results = self.reader.readtext(binary, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')

        # Returnam etapele pentru ferestrele de debug
        return results, blurred, binary

    def improve_image(roi):
        # Conversie in grayscale daca nu este deja
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Aplicare CLAHE pentru contrast local imbunatatit (util pentru ecrane)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Filtru bilateral pentru a elimina zgomotul (Moire) pastrand marginile
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        return denoised