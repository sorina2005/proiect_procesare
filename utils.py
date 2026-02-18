import re
from collections import Counter


class PlateValidator:
    def __init__(self):
        self.judete = ["AB", "AR", "AG", "BC", "BH", "BN", "BT", "BV", "BR", "BZ", "CS", "CL",
                       "CJ", "CT", "CV", "DB", "DJ", "GL", "GR", "GJ", "HR", "HD", "IL", "IS",
                       "IF", "MM", "MH", "MS", "NT", "OT", "PH", "SM", "SJ", "SB", "SV", "TR",
                       "TM", "TL", "VS", "VL", "VN", "B"]
        self.pattern = r'^(B|[A-Z]{2})\d{2,3}[A-Z]{3}$'

    def clean_text(self, text):
        t = re.sub(r'[^A-Z0-9]', '', str(text).upper())
        if len(t) == 6 and t[:3].isdigit(): t = "B" + t

        # Corecție V / M pentru telefoane
        if len(t) >= 6:
            sufix = t[-3:].replace('M', 'V').replace('0', 'O').replace('5', 'S')
            t = t[:-3] + sufix
        return t

    def validate(self, text):
        """Metodă cerută de video_main.py."""
        cleaned = self.clean_text(text)
        if cleaned and re.match(self.pattern, cleaned):
            return cleaned
        return None


class PlateHistory:
    def __init__(self, min_hits=1):
        self.seen = set()

    def is_stable(self, text):
        if text and text not in self.seen:
            self.seen.add(text);
            return True
        return False