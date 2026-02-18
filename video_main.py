import cv2
import time
import csv
from datetime import datetime
from engine import AlprEngine
from utils import PlateValidator, PlateHistory
from visualizer import ImageEvidenceExporter


def run_live_system():
    # Initializare componente
    engine, validator, stability, exporter = AlprEngine(), PlateValidator(), PlateHistory(), ImageEvidenceExporter()
    cap = cv2.VideoCapture(0)

    # Parametri de siguranta
    CONFIDENCE_THRESHOLD = 0.80
    CSV_FILE = "performanta_alpr.csv"

    # Initializarea fisierului CSV si scrierea capului de tabel
    with open(CSV_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Latenta_ms", "Status_Detectie", "Numar_Identificat"])

    print(f"[SYSTEM] Logarea a inceput in: {CSV_FILE}")
    print("-" * 50)

    while cap.isOpened():
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret: break

        view = cv2.resize(frame, (800, 600))
        sx, sy = 800 / frame.shape[1], 600 / frame.shape[0]
        candidates, _ = engine.get_plate_candidates(frame)

        detectie_activa = False
        numar_salvat = ""

        for roi, (x, y, w, h) in candidates:
            results, proc_gray, proc_binary = engine.advanced_ocr(roi)

            # Debug Vizual
            cv2.imshow("Debug: 1. Plate", cv2.resize(roi, (300, 80)))
            cv2.imshow("Debug: 2. Binary", cv2.resize(proc_binary, (300, 80)))
            cv2.rectangle(view, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 255), 2)

            for (_, text, conf) in results:
                clean = validator.validate(text)

                if clean:
                    print(f"[DEBUG] Candidat: {clean} | Conf: {conf:.2f}")

                if clean and stability.is_stable(clean) and conf >= CONFIDENCE_THRESHOLD:
                    evidence = exporter.create_evidence(frame, roi, clean, (x, y, w, h))
                    exporter.save_result(evidence, clean)

                    detectie_activa = True
                    numar_salvat = clean

                    print(f"[SUCCESS] Salvat: {clean}")
                    cv2.rectangle(view, (int(x * sx), int(y * sy)),
                                  (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 4)

        # Calculul latentei si salvarea datelor
        latency = (time.perf_counter() - t_start) * 1000
        timestamp_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Inregistrarea datelor in fisierul CSV
        with open(CSV_FILE, mode='a', newline='') as file:
            writer = csv.writer(file)
            status = "DETECTAT" if detectie_activa else "SCANARE"
            writer.writerow([timestamp_actual, f"{latency:.2f}", status, numar_salvat])

        # Interfata Grafica
        cv2.putText(view, f"Latency: {latency:.1f}ms", (10, 30), 0, 0.7, (0, 255, 255), 2)
        cv2.imshow("ALPR Academic LIVE Dashboard", view)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

    print("-" * 50)
    print("[SYSTEM] Sesiune finalizata. Datele de performanta au fost arhivate.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_system()