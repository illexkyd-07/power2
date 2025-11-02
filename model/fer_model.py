from fer.fer import FER
import cv2

class EmotionRecognizer:
    def __init__(self):
        self.detector = FER(mtcnn=True)

    def predict_emotion(self, image):
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Detect emotions
        result = self.detector.detect_emotions(image_rgb)
        if not result:
            return None, None
        
        emotions = result[0]["emotions"]
        top_emotion = max(emotions, key=emotions.get)
        return top_emotion, emotions
