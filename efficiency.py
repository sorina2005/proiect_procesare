import cv2
import numpy as np


class PerformanceTelemetrie:
    """Modul pentru monitorizarea si vizualizarea eficientei in timp real."""

    def __init__(self, buffer_size=50):
        self.latency_history = []
        self.buffer_size = buffer_size

    def log(self, val):
        self.latency_history.append(val)
        if len(self.latency_history) > self.buffer_size: self.latency_history.pop(0)

    def draw_graph(self, frame):
        """Randeaza graficul latentei pe imaginea de dashboard."""
        if len(self.latency_history) < 2: return
        h, w = frame.shape[:2]
        x_base, y_base = 20, h - 20
        # Background transparent pentru grafic
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_base, y_base - 100), (x_base + 200, y_base), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # Desenarea liniilor de semnal
        mx = max(self.latency_history) if max(self.latency_history) > 0 else 1
        for i in range(1, len(self.latency_history)):
            p1 = (x_base + (i - 1) * 4, y_base - int((self.latency_history[i - 1] / mx) * 80))
            p2 = (x_base + i * 4, y_base - int((self.latency_history[i] / mx) * 80))
            cv2.line(frame, p1, p2, (0, 255, 255), 2)
        cv2.putText(frame, "LATENTA MS", (x_base, y_base + 15), 0, 0.4, (255, 255, 255), 1)