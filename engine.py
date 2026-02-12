import cv2
import numpy as np
import easyocr


class AlprEngine:
    def __init__(self):
        # initializam motorul de ocr; am setat gpu pe false pentru compatibilitate generala
        self.reader = easyocr.Reader(['en'], gpu=False)

    def deskew_plate(self, frame, approx):
        """
        redresarea perspectivei folosind transformari proiective.
        vrem sa mapam punctele detectate intr-un dreptunghi standard.
        """
        # organizam cele 4 puncte ale conturului intr-o ordine fixa (sus-stanga -> jos-dreapta)
        pts = approx.reshape(4, 2)
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)];
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)];
        rect[3] = pts[np.argmax(diff)]

        # definim dimensiunile de iesire pentru placuta normalizata
        width, height = 400, 100
        dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype="float32")

        # calculam matricea de homografie H pentru transformarea de perspectiva:
        # $$p' = H \cdot p$$ unde $$H = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & 1 \end{bmatrix}$$
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(frame, M, (width, height))

    def get_plate_candidates(self, frame):
        """
        detectie geometrica bazata pe marginile canny si filtrare de contururi.
        """
        # preprocesare: trecere in gri si filtrare bilaterala pentru a pastra marginile clare
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 75, 75)
        # detectia marginilor folosind operatorul canny
        edged = cv2.Canny(blur, 50, 200)

        # dilatam marginile ca sa inchidem micile goluri din contur
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edged, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # filtram dupa arie: sa nu fie nici prea mici, nici cat tot cadrul
            if 1500 < area < 80000:
                peri = cv2.arcLength(cnt, True)
                # aproximam forma conturului; cautam poligoane cu 4 laturi
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(cnt)
                    # verificam raportul de aspect pentru a confirma ca e o placuta auto
                    ratio = float(w) / h
                    if 2.1 < ratio < 6.0:
                        roi = self.deskew_plate(frame, approx)
                        candidates.append((roi, (x, y, w, h)))
        return candidates, dilated

    def advanced_ocr(self, roi):
        """
        procesare ocr in doua etape pentru a maximiza rata de succes.
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # metoda 1: incercam citirea pe imaginea grayscale (standard pentru easyocr)
        results = self.reader.readtext(gray, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')

        # metoda 2: daca prima esueaza, binarizam imaginea adaptiv pentru contrast maxim
        if not results:
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 11, 2)
            results = self.reader.readtext(binary, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
            return results, binary

        return results, gray