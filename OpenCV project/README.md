# Распознавание эмоций по веб-камере

## Установка
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Нужен Python 3.9–3.11. При первом запуске DeepFace скачает веса модели (нужен интернет).

## Запуск
```bash
python main.py                  # стандартная камера
python main.py --camera 1 --every 8 --smooth 10
```
Выход — клавиша `q`.

## Как это работает
1. OpenCV читает кадры с камеры.
2. Каскад Хаара находит лицо.
3. DeepFace (CNN) предсказывает вероятности 7 эмоций:
   angry, disgust, fear, happy, sad, surprise, neutral.
4. Последние N предсказаний усредняются голосованием — подпись не мерцает.

## Идеи для развития
- Заменить каскад Хаара на MediaPipe / RetinaFace (точнее при поворотах головы).
- Логировать эмоции в CSV и строить график во времени (pandas + matplotlib).
- Веб-интерфейс: Streamlit + streamlit-webrtc или Flask + WebSocket.
- Дообучить свою модель на FER2013 / AffectNet (PyTorch).
- Русские подписи: рисовать текст через Pillow (cv2.putText не поддерживает кириллицу).
