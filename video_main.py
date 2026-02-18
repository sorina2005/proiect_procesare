import cv2
import time
from engine import AlprEngine
from utils import PlateValidator, PlateHistory
from visualizer import ImageEvidenceExporter


def run_live_system():
    engine, validator, stability, exporter = AlprEngine(), PlateValidator(), PlateHistory(), ImageEvidenceExporter()
    cap = cv2.VideoCapture(0)  # Camera LIVE

    while cap.isOpened():
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret: break

        view = cv2.resize(frame, (800, 600))
        sx, sy = 800 / frame.shape[1], 600 / frame.shape[0]
        candidates, _ = engine.get_plate_candidates(frame)

        for roi, (x, y, w, h) in candidates:
            # FIX: Prevenire UnboundLocalError
            clean = None

            # 1. Obtinem rezultate si imagini de debug
            results, proc_gray, proc_binary = engine.advanced_ocr(roi)

            # 2. Afisare ferestre LIVE de Debug
            cv2.imshow("Debug: 1. Cropped Plate", cv2.resize(roi, (300, 80)))
            cv2.imshow("Debug: 2. Grayscale Processed", cv2.resize(proc_gray, (300, 80)))
            cv2.imshow("Debug: 3. Binary (OCR Input)", cv2.resize(proc_binary, (300, 80)))

            cv2.rectangle(view, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 255), 2)

            for (_, text, _) in results:
                clean = validator.validate(text)
                if clean and stability.is_stable(clean):
                    # FIX: create_evidence apelat corect
                    evidence = exporter.create_evidence(frame, roi, clean, (x, y, w, h))
                    exporter.save_result(evidence, clean)

                    cv2.rectangle(view, (int(x * sx), int(y * sy)),
                                  (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 4)

        latency = (time.perf_counter() - t_start) * 1000
        cv2.putText(view, f"Latency: {latency:.1f}ms", (10, 30), 0, 0.7, (0, 255, 255), 2)
        cv2.imshow("ALPR Academic LIVE Dashboard", view)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release();
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_system()