import cv2
import numpy as np
import os
import urllib.request
import time

print("Лабораторная работа №3: Применение каскада Хаара для детекции лиц")

# Создаем папку для каскадов если её нет
cascade_dir = 'haarcascades'
if not os.path.exists(cascade_dir):
    os.makedirs(cascade_dir)


# Функция для скачивания каскадов
def download_cascades():
    cascades = {
        'haarcascade_frontalface_default.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml',
        'haarcascade_eye.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml',
        'haarcascade_smile.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_smile.xml'
    }

    for cascade_name, url in cascades.items():
        file_path = os.path.join(cascade_dir, cascade_name)
        if not os.path.exists(file_path):
            print(f"Скачиваю {cascade_name}...")
            try:
                urllib.request.urlretrieve(url, file_path)
            except Exception as e:
                print(f"Ошибка скачивания {cascade_name}: {e}")
                return False
    return True


# Скачиваем каскады
if not download_cascades():
    print("Не удалось скачать каскады!")
    exit()

# Загружаем каскады
face_cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml'))
eye_cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_eye.xml'))
smile_cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_smile.xml'))

# Проверяем загрузку
if face_cascade.empty() or eye_cascade.empty() or smile_cascade.empty():
    print("Ошибка загрузки каскадов!")
    exit()

print("Все каскады загружены успешно!")

# Инициализируем видеопоток
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Ошибка подключения к камере!")
    exit()

# Переменные для расчета FPS
prev_time = 0
fps_list = []
start_time = time.time()
frame_count = 0

print("Система запущена. Нажмите 'q' для выхода")

while True:
    # Замер времени начала обработки кадра
    current_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Улучшаем качество изображения
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # Детекция лиц
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(100, 100),
        maxSize=(400, 400),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # Фильтруем лица по соотношению сторон
    filtered_faces = []
    for (x, y, w, h) in faces:
        aspect_ratio = w / h
        if 0.7 < aspect_ratio < 1.4:
            filtered_faces.append((x, y, w, h))

    faces = filtered_faces

    for (x, y, w, h) in faces:
        # Рисуем прямоугольник вокруг лица
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        # ДЕТЕКЦИЯ УЛЫБКИ
        smile_detected = False
        smile_roi_gray = roi_gray[int(h * 0.5):int(h * 0.9), int(w * 0.1):int(w * 0.9)]

        if smile_roi_gray.size > 0:
            smiles = smile_cascade.detectMultiScale(
                smile_roi_gray,
                scaleFactor=1.5,
                minNeighbors=15,
                minSize=(25, 15),
                maxSize=(120, 50)
            )

            if len(smiles) > 0:
                smile_detected = True
                for (sx, sy, sw, sh) in smiles:
                    abs_sx = sx + int(w * 0.1)
                    abs_sy = sy + int(h * 0.5)
                    cv2.rectangle(roi_color, (abs_sx, abs_sy),
                                  (abs_sx + sw, abs_sy + sh), (0, 255, 0), 2)
                    cv2.putText(roi_color, "Smile", (abs_sx, abs_sy - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # ДЕТЕКЦИЯ ГЛАЗ
        eyes_detected = False
        eyes_roi_gray = roi_gray[int(h * 0.15):int(h * 0.5), int(w * 0.1):int(w * 0.9)]

        if eyes_roi_gray.size > 0:
            # Пробуем разные параметры для лучшего обнаружения глаз
            eyes1 = eye_cascade.detectMultiScale(
                eyes_roi_gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(15, 15),
                maxSize=(60, 60),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            eyes2 = eye_cascade.detectMultiScale(
                eyes_roi_gray,
                scaleFactor=1.1,
                minNeighbors=2,
                minSize=(12, 12),
                maxSize=(55, 55),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            # Объединяем результаты
            all_eyes = list(eyes1) + list(eyes2)

            # Фильтруем глаза по положению и удаляем дубликаты
            valid_eyes = []
            for (ex, ey, ew, eh) in all_eyes:
                center_x = ex + ew / 2 + int(w * 0.1)
                center_y = ey + eh / 2 + int(h * 0.15)

                if center_y < y + h * 0.45:
                    is_duplicate = False
                    for existing_eye in valid_eyes:
                        existing_center_x = existing_eye[0] + existing_eye[2] / 2
                        existing_center_y = existing_eye[1] + existing_eye[3] / 2
                        distance = np.sqrt((center_x - existing_center_x) ** 2 + (center_y - existing_center_y) ** 2)
                        if distance < 20:
                            is_duplicate = True
                            break

                    if not is_duplicate:
                        valid_eyes.append((ex, ey, ew, eh))

            # Отображаем найденные глаза
            for (ex, ey, ew, eh) in valid_eyes:
                abs_ex = ex + int(w * 0.1)
                abs_ey = ey + int(h * 0.15)
                cv2.rectangle(roi_color, (abs_ex, abs_ey),
                              (abs_ex + ew, abs_ey + eh), (0, 0, 255), 2)
                cv2.putText(roi_color, "Eye", (abs_ex, abs_ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # Проверка открытых глаз
            if len(valid_eyes) >= 2:
                eye_heights = [ey + eh / 2 for (ex, ey, ew, eh) in valid_eyes]
                max_height_diff = max(eye_heights) - min(eye_heights)

                eye_centers = [(ex + ew / 2, ey + eh / 2) for (ex, ey, ew, eh) in valid_eyes]
                if len(eye_centers) >= 2:
                    distances = []
                    for i in range(len(eye_centers)):
                        for j in range(i + 1, len(eye_centers)):
                            dist = np.sqrt((eye_centers[i][0] - eye_centers[j][0]) ** 2 +
                                           (eye_centers[i][1] - eye_centers[j][1]) ** 2)
                            distances.append(dist)

                    avg_distance = np.mean(distances) if distances else 0

                    if (max_height_diff < 25 and
                            w * 0.2 < avg_distance < w * 0.8):
                        eyes_detected = True
            elif len(valid_eyes) == 1:
                ex, ey, ew, eh = valid_eyes[0]
                eye_aspect_ratio = ew / eh
                if 0.5 < eye_aspect_ratio < 2.0:
                    eye_region = eyes_roi_gray[ey:ey + eh, ex:ex + ew]
                    if eye_region.size > 0:
                        contrast = np.std(eye_region)
                        if contrast > 20:
                            eyes_detected = True

        # ЛОГИКА СООБЩЕНИЙ
        message = ""
        color = (255, 255, 255)

        if not eyes_detected:
            message = "Open eyes!"
            color = (0, 165, 255)
        elif not smile_detected:
            message = "Smile!"
            color = (0, 0, 255)
        else:
            message = "Good! :)"
            color = (0, 255, 0)

        # Отображаем сообщение
        cv2.putText(frame, message, (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Детальная отладочная информация
        debug_info = f"Eyes: {len(valid_eyes)} Smile: {smile_detected}"
        cv2.putText(frame, debug_info, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # ВЫЧИСЛЕНИЕ FPS
    time_diff = current_time - prev_time
    if time_diff > 0:
        fps = 1 / time_diff
        fps_list.append(fps)
    else:
        fps = 0

    prev_time = current_time

    # Отображение FPS в левом верхнем углу
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Статус обнаружения лиц
    if len(faces) == 0:
        cv2.putText(frame, "No face detected", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        status = f"Faces: {len(faces)}"
        cv2.putText(frame, status, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Инструкция
    cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow('Face Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Расчет среднего FPS после завершения программы
end_time = time.time()
total_time = end_time - start_time
average_fps = frame_count / total_time if total_time > 0 else 0

print(f"\n=== СТАТИСТИКА РАБОТЫ ===")
print(f"Общее время работы: {total_time:.2f} секунд")
print(f"Обработано кадров: {frame_count}")
print(f"Средний FPS: {average_fps:.2f}")
if fps_list:
    print(f"Максимальный FPS: {max(fps_list):.2f}")
    print(f"Минимальный FPS: {min(fps_list):.2f}")

cap.release()
cv2.destroyAllWindows()
