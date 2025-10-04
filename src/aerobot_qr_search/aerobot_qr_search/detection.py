# import cv2
# import numpy as np
# import os


# class ObstacleFinder:
#     def __init__(self) -> None:
#         self.ring_lower_color = np.array([40, 150, 40])
#         self.ring_upper_color = np.array([160, 255, 160])
#         self.ring_erode_kernel = np.ones((10, 10))
#         self.log_erode_kernel = np.ones((70, 70))
#         self.log_thresh = 230
#         self.img_center_x = 340
#         self.pix2pos_coef = 0.005

#     def _find_ring_center(self, img) -> tuple[int, int]:
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#         mask = cv2.inRange(
#             img,
#             self.ring_lower_color,
#             self.ring_upper_color
#         )
#         mask = cv2.erode(mask, self.ring_erode_kernel)

#         contours, _ = cv2.findContours(
#             mask,
#             cv2.RETR_EXTERNAL,
#             cv2.CHAIN_APPROX_SIMPLE
#         )
#         if contours:
#             cnt = max(contours, key=cv2.contourArea)
#             M = cv2.moments(cnt)
#             cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else -1
#             cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else -1

#             return cx, cy
#         return -1, -1

#     def _find_log(self, img) -> bool:
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#         _, mask = cv2.threshold(
#             img,
#             self.log_thresh,
#             255,
#             cv2.THRESH_BINARY_INV
#         )
#         mask = cv2.erode(mask, self.log_erode_kernel)

#         if any(mask[0]):
#             return True
#         return False

#     def detect(self, img: np.ndarray) -> tuple[str, float]:
#         ring_x, ring_y = self._find_ring_center(img)
#         if ring_y != -1:
#             height_diff_pix = self.img_center_x - ring_x
#             return "ring", height_diff_pix * self.pix2pos_coef
#         if self._find_log(img):
#             return "log", .0
#         return "no", .0


# if __name__ == '__main__':
#     of = ObstacleFinder()
#     for file in os.listdir('img'):
#         img = cv2.imread(f'img/{file}')
#         type, h = of.detect(img)
#         img = cv2.putText(img, f"{type} | {h}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
#         cv2.imwrite(f'detects/{file}', img)

import cv2
import numpy as np

class RingHeightDetector:
    def __init__(self):
        self.img_center_y = 240  # Центр изображения по вертикали
        self.adjustment_gain = 1.2  # Коэффициент усиления
        self.min_contour_area = 300  # Минимальная площадь контура
        self.debug = False  # Режим отладки
        
    def detect_height_adjustment(self, image: np.ndarray) -> float:
        """
        Обнаруживает ЗЕЛЕНОЕ кольцо и возвращает коррекцию высоты
        Returns: -1.0 (опуститься) до +1.0 (подняться), 0.0 - нет коррекции
        """
        if image is None or image.size == 0:
            return 0.0
            
        try:
            # Получаем размеры изображения
            height, width = image.shape[:2]
            self.img_center_y = height // 2
            
            # Конвертируем в HSV для лучшего выделения цвета
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # ДИАПАЗОНЫ ДЛЯ ЗЕЛЕНОГО ЦВЕТА
            # Основной диапазон зеленого
            lower_green1 = np.array([35, 50, 50])
            upper_green1 = np.array([85, 255, 255])
            mask1 = cv2.inRange(hsv, lower_green1, upper_green1)
            
            # Расширенный диапазон для разных оттенков зеленого
            lower_green2 = np.array([30, 40, 40])
            upper_green2 = np.array([90, 255, 255])
            mask2 = cv2.inRange(hsv, lower_green2, upper_green2)
            
            # Ярко-зеленый (неоновый)
            lower_green3 = np.array([45, 150, 50])
            upper_green3 = np.array([75, 255, 255])
            mask3 = cv2.inRange(hsv, lower_green3, upper_green3)
            
            # Объединяем все маски
            combined_mask = cv2.bitwise_or(mask1, mask2)
            combined_mask = cv2.bitwise_or(combined_mask, mask3)
            
            # Морфологические операции для очистки маски
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_close)
            
            # Находим контуры
            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.0
                
            # Ищем самый большой контур
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            # Фильтруем по размеру
            if area < self.min_contour_area:
                return 0.0
                
            # Получаем ограничивающий прямоугольник
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Вычисляем центр кольца
            ring_center_y = y + h // 2
            
            # Вычисляем вертикальное смещение (нормализованное)
            # Если кольцо выше центра - нужно подняться (+), если ниже - опуститься (-)
            vertical_offset = (self.img_center_y - ring_center_y) / (height / 2)
            
            # Применяем нелинейное преобразование для лучшего отклика
            adjustment = np.clip(vertical_offset * self.adjustment_gain, -1.0, 1.0)
            
            # Мертвая зона для маленьких отклонений
            if abs(adjustment) < 0.15:
                return 0.0
                
            # Режим отладки
            if self.debug:
                debug_img = image.copy()
                cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(debug_img, (width // 2, ring_center_y), 5, (0, 0, 255), -1)
                cv2.line(debug_img, (0, self.img_center_y), (width, self.img_center_y), (255, 0, 0), 2)
                cv2.putText(debug_img, f"Adjust: {adjustment:.2f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Ring Detection", debug_img)
                cv2.waitKey(1)
                
            return adjustment
            
        except Exception as e:
            print(f"Ring detection error: {e}")
            return 0.0

    def enable_debug(self):
        """Включить режим отладки с выводом изображения"""
        self.debug = True

# Простая функция для быстрой интеграции
def get_ring_height_adjustment(image: np.ndarray) -> float:
    """
    Простая функция для получения коррекции высоты по кольцу
    """
    detector = RingHeightDetector()
    return detector.detect_height_adjustment(image)