import cv2


class ImageScientist:
    """
    clasa care se ocupa cu analiza trasaturilor de baza din poza.
    vrem sa vedem daca ce am gasit e intr-adevar text sau doar zgomot.
    """

    def verify_character_blobs(self, binary_roi):
        """
        verificam daca 'petele' din imagine seamana cu niste caractere auto.
        """
        # extragem componentele conectate pentru a analiza fiecare obiect separat
        # matematic: $C = \{p \in I \mid p \text{ este conectat}\}$
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_roi, connectivity=8)

        valid_blobs = 0
        for i in range(1, num_labels):  # sarim peste background
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]

            # calculam raportul intre latime si inaltime
            aspect_ratio = w / float(h)

            # filtre de bun simt pentru litere: sa nu fie nici prea late, nici prea mici
            if 0.2 < aspect_ratio < 0.9 and 50 < area < 1500:
                valid_blobs += 1

        # daca avem intre 4 si 9 obiecte ok, inseamna ca e placa de inmatriculare
        return valid_blobs >= 4

    def detect_motion_blur(self, gray_img):
        """
        vedem cat de clara e poza folosind varianta laplacianului.
        daca valoarea e mica, poza e prea miscata pentru ocr.
        """
        # operatorul laplacian ne arata schimbarile bruste de intensitate

        return cv2.Laplacian(gray_img, cv2.CV_64F).var()

    def get_luminance_stats(self, roi):
        """
        scoatem media si deviatia standard ca sa stim daca poza e prea intunecata.
        """
        mean, stddev = cv2.meanStdDev(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
        return mean[0][0], stddev[0][0]