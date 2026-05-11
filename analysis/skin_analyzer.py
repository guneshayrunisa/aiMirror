import numpy as np

class SkinAnalyzer:

    def calculate_redness(self, region):
        rgb = region[:, :, ::-1]

        r = rgb[:, :, 0].astype(float)
        g = rgb[:, :, 1].astype(float)
        b = rgb[:, :, 2].astype(float)

        redness = r - (g + b) / 2

        return np.mean(redness)

    def analyze(self, face_region):

        h, w, _ = face_region.shape

        # Bölgeleri ayır
        forehead = face_region[0:int(h * 0.25), :]

        left_cheek = face_region[
            int(h * 0.30):int(h * 0.65),
            0:int(w * 0.45)
        ]

        right_cheek = face_region[
            int(h * 0.30):int(h * 0.65),
            int(w * 0.55):w
        ]

        chin = face_region[
            int(h * 0.70):h,
            int(w * 0.25):int(w * 0.75)
        ]

        # Her bölge için skor hesapla
        results = {
            "forehead": self.calculate_redness(forehead),
            "left_cheek": self.calculate_redness(left_cheek),
            "right_cheek": self.calculate_redness(right_cheek),
            "chin": self.calculate_redness(chin)
        }

        return results