import cv2
from camera.camera_service import CameraService
from detection.face_detector import FaceDetector
from analysis.skin_analyzer import SkinAnalyzer


def draw_analysis_panel(frame, results):

    x, y = 20, 20
    width, height = 220, 135

    overlay = frame.copy()

    # Daha soft koyu arka plan
    cv2.rectangle(
        overlay,
        (x, y),
        (x + width, y + height),
        (35, 35, 35),
        -1
    )

    # Daha şık transparanlık
    alpha = 0.45
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # İnce kenarlık
    cv2.rectangle(
        frame,
        (x, y),
        (x + width, y + height),
        (90, 90, 90),
        1
    )

    # Başlık
    cv2.putText(
        frame,
        "AI Cilt Analizi",
        (x + 12, y + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        2
    )

    # Türkçe isimler
    region_names = {
        "forehead": "Alin",
        "left_cheek": "Sol Yanak",
        "right_cheek": "Sag Yanak",
        "chin": "Cene"
    }

    start_y = y + 50

    for index, (region, score) in enumerate(results.items()):

        label = region_names.get(region, region)

        # Sol taraf isim
        cv2.putText(
            frame,
            label,
            (x + 15, start_y + index * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1
        )

        # Sağ taraf skor
        cv2.putText(
            frame,
            f"{score:.2f}",
            (x + 150, start_y + index * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 120),
            2
        )

def main():
    camera = CameraService()
    detector = FaceDetector()
    analyzer = SkinAnalyzer()

    cv2.namedWindow("aiMirror", cv2.WINDOW_NORMAL)

    while True:
        frame = camera.get_frame()

        if frame is None:
            print("Kamera alınamadı")
            break

        frame = cv2.flip(frame, 1)

        frame, face = detector.detect(frame)

        if face is not None:
            results = analyzer.analyze(face)
            draw_analysis_panel(frame, results)

        cv2.imshow("aiMirror", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()