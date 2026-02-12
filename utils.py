import re
from collections import Counter

class PlateValidator:
    def __init__(self):
        # lista indicativelor judetene valide conform standardului national
        self.judete = ["AB", "AR", "AG", "BC", "BH", "BN", "BT", "BV", "BR", "BZ", "CS", "CL",
                       "CJ", "CT", "CV", "DB", "DJ", "GL", "GR", "GJ", "HR", "HD", "IL", "IS",
                       "IF", "MM", "MH", "MS", "NT", "OT", "PH", "SM", "SJ", "SB", "SV", "TR",
                       "TM", "TL", "VS", "VL", "VN", "B"]
        # expresie regulata pentru verificarea conformitatii sintactice a numarului
        self.pattern = r'^(B|[A-Z]{2})\d{2,3}[A-Z]{3}$'

    def clean_text(self, text):
        # normalizarea sirului prin conversie la majuscule si eliminarea caracterelor non-alfanumerice
        t = re.sub(r'[^A-Z0-9]', '', str(text).upper())
        if len(t) < 5: return ""

        # procedura de corectie pentru identificarea prefixului municipiului bucuresti
        if len(t) == 6 and t[:3].isdigit(): t = "B" + t

        # algoritm pentru identificarea si izolarea indicativului judetean valid
        for i in range(min(4, len(t))):
            if t[i:i+2] in self.judete or (t[i] == "B" and t[i+1:i+2].isdigit()):
                t = t[i:]
                break

        # remedierea erorilor sistematice generate de sistemele de recunoastere optica
        if len(t) >= 6:
            prefix_len = 1 if t.startswith("B") else 2
            # procesarea segmentului numeric pentru eliminarea substitutiilor alfabetice
            digits = t[prefix_len:-3].replace('S', '5').replace('Z', '4').replace('I', '1')
            # procesarea sufixului alfabetic pentru eliminarea substitutiilor numerice
            letters = t[-3:].replace('5', 'S').replace('0', 'O').replace('Q', 'G').replace('C', 'G')
            t = t[:prefix_len] + digits + letters
        return t

    def validate(self, text):
        # validarea finala a sirului procesat prin raportare la modelul definit
        cleaned = self.clean_text(text)
        if cleaned and re.match(self.pattern, cleaned):
            return cleaned
        return None

class PlateHistory:
    def __init__(self, min_hits=2):
        # monitorizarea frecventei de aparitie a indicativelor identificate
        self.hits = Counter()
        self.min_hits = min_hits
        self.already_saved = set()

    def is_stable(self, plate_text):
        # evaluarea stabilitatii temporale a datelor pentru evitarea duplicatelor
        if not plate_text or plate_text in self.already_saved: return False
        self.hits[plate_text] += 1
        # confirmarea validitatii dupa atingerea pragului minim de detectii
        if self.hits[plate_text] >= self.min_hits:
            self.already_saved.add(plate_text)
            return True
        return False