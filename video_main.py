import cv2
from engine import AlprEngine
from utils import PlateValidator, PlateHistory


def run_system(video_path):
    # initializarea motorului de analiza si a utilitarelor pentru validare sintactica
    engine = AlprEngine()
    validator = PlateValidator()
    # configurarea sistemului de persistenta pentru asigurarea stabilitatii temporale a detectiilor
    stability = PlateHistory(min_hits=2)

    # instantierea obiectului pentru captura si procesarea secventiala a fluxului video
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # redimensionarea cadrului pentru optimizarea proceselor de afisare si calculul factorilor de scala
        view = cv2.resize(frame, (800, 600))
        scale_x, scale_y = 800 / frame.shape[1], 600 / frame.shape[0]

        # identificarea regiunilor de interes care contin potentiale placute de inmatriculare
        candidates, _ = engine.get_plate_candidates(frame)

        for roi, (x, y, w, h) in candidates:
            # marcarea vizuala a regiunilor detectate prin bounding-box-uri galbene
            cv2.rectangle(view, (int(x * scale_x), int(y * scale_y)),
                          (int((x + w) * scale_x), int((y + h) * scale_y)), (0, 255, 255), 2)

            # aplicarea algoritmului avansat de recunoastere optica a caracterelor pe regiunea extrasa
            results, _ = engine.advanced_ocr(roi)
            for (_, text, prob) in results:
                if len(text) > 3: print(f"[DEBUG] Sir de caractere identificat: {text}")

                # filtrarea textului prin validatorul sintactic si verificarea constantei in timp
                clean = validator.validate(text)
                if clean and stability.is_stable(clean):
                    # evidentierea grafica a rezultatului validat final prin bounding-box verde
                    cv2.rectangle(view, (int(x * scale_x), int(y * scale_y)),
                                  (int((x + w) * scale_x), int((y + h) * scale_y)), (0, 255, 0), 4)
                    print(f" >>> REZULTAT VALIDAT FINAL: {clean} <<<")

        # actualizarea interfetei grafice si monitorizarea intreruperilor de la utilizator
        cv2.imshow("ALPR Academic Dashboard", view)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    # eliberarea resurselor hardware si inchiderea ferestrelor de sistem
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # executia sistemului asupra fisierului video tinta
    run_system("Generare_Videoclip_Masini_cu_Placute.mp4")