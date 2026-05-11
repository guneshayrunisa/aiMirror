import cv2
import mediapipe as mp

class FaceDetector:
    def __init__(self):
        self.mp_face = mp.solutions.face_detection
        self.mp_draw = mp.solutions.drawing_utils
        self.detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        face_crop = None

        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape

                x = int(bboxC.xmin * w)
                y = int(bboxC.ymin * h)
                width = int(bboxC.width * w)
                height = int(bboxC.height * h)

                x_padding = int(width * 0.15)
                y_top_padding = int(height * 0.4)
                y_bottom_padding = int(height * 0.15)

                x1 = max(0, x - x_padding)
                y1 = max(0, y - y_top_padding)
                x2 = min(w, x + width + x_padding)
                y2 = min(h, y + height + y_bottom_padding)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

                face_crop = frame[y1:y2, x1:x2]

        return frame, face_crop