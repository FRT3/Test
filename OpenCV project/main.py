"""Распознавание эмоций по веб-камере в реальном времени.

Запуск:  python main.py
Выход:   клавиша q
"""
import argparse
from collections import Counter, deque

import cv2
from deepface import DeepFace

COLORS = {
    "happy": (0, 200, 0),
    "sad": (200, 100, 0),
    "angry": (0, 0, 220),
    "surprise": (0, 200, 220),
    "fear": (150, 0, 150),
    "disgust": (0, 120, 80),
    "neutral": (180, 180, 180),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0, help="индекс камеры")
    p.add_argument("--every", type=int, default=5,
                   help="анализировать каждый N-й кадр (больше = быстрее)")
    p.add_argument("--smooth", type=int, default=7,
                   help="окно сглаживания (кол-во последних предсказаний)")
    return p.parse_args()


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру")

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    history = deque(maxlen=args.smooth)   # последние предсказания
    last_scores = {}                      # вероятности по последнему анализу
    frame_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # зеркальное отображение
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
        )

        if len(faces) == 0:
            history.clear()
            last_scores = {}

        for (x, y, w, h) in faces:
            # Тяжёлую нейросеть запускаем не на каждом кадре
            if frame_id % args.every == 0:
                face_img = frame[y:y + h, x:x + w]
                try:
                    res = DeepFace.analyze(
                        face_img,
                        actions=["emotion"],
                        detector_backend="skip",   # лицо уже найдено
                        enforce_detection=False,
                        silent=True,
                    )
                    res = res[0] if isinstance(res, list) else res
                    history.append(res["dominant_emotion"])
                    last_scores = res["emotion"]
                except Exception as e:
                    print("Ошибка анализа:", e)

            emotion = Counter(history).most_common(1)[0][0] if history else "..."
            color = COLORS.get(emotion, (255, 255, 255))
            conf = last_scores.get(emotion, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{emotion} {conf:.0f}%" if history else emotion
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Панель вероятностей в углу
        for i, (name, val) in enumerate(sorted(last_scores.items(),
                                               key=lambda kv: -kv[1])):
            bar = int(val * 1.5)
            y0 = 25 + i * 22
            cv2.rectangle(frame, (10, y0 - 12), (10 + bar, y0 + 4),
                          COLORS.get(name, (255, 255, 255)), -1)
            cv2.putText(frame, f"{name}: {val:.0f}%", (15, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Emotion detector (q - exit)", frame)
        frame_id += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
