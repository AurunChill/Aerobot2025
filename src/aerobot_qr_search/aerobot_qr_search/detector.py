from datetime import datetime
from typing import TypeAlias
from pathlib import Path
import os
import shutil

from shapely import Point
import cv2
import numpy as np


Point3D: TypeAlias = tuple[float, float, float]
Point2D: TypeAlias = tuple[float, float]


class DObject:
    def __init__(self, pts: np.array, type: str, color: str, position: Point, image: np.ndarray):
        self.pts = pts
        self.type = type
        self.color = color
        self.position = position
        self.image = image

    def __hash__(self):
        return hash(self.color)
    
    def __repr__(self):
        return f'{self.type} {self.color}: x={self.position.x} y={self.position.y}'
    
    def __str__(self):
        return f'{self.type} {self.color}: x={self.position.x} y={self.position.y}'


class ShapeDetector:
    def __init__(self, 
        save_dir=None, 
    ):
        self.COLOR_FILTERS = {
            'Blue': {'channel': 'H', 'range': (90, 130)},
            'Green': {'channel': 'H', 'range': (40, 80)},
            'Red': {'channel': 'S', 'range': (200, 256)}
        }
                
        if save_dir is None:
            current_dir = Path(__file__).resolve().parent
            parent_dir = current_dir.parent
            save_dir = parent_dir / 'task2_data'

        self.save_dir = save_dir
        self.detection_counter = 0

        try:
            if os.path.exists(self.save_dir):
                for filename in os.listdir(self.save_dir):
                    file_path = os.path.join(self.save_dir, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)
                    except Exception as e:
                        print(f"Ошибка при удалении {file_path}: {e}")
                print(f"Содержимое папки {self.save_dir} очищено")
            else:
                os.makedirs(self.save_dir, exist_ok=True)
                print(f"Папка {self.save_dir} создана")
        except Exception as e:
            print(f"Ошибка при работе с папкой {self.save_dir}: {e}")
    
    def detect_square(
        self,
        approx: np.ndarray, 
        area: float
    ) -> bool:
        if len(approx) < 4:
          return False
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = w / float(h)
        extent = area / (w * h)
        return 0.8 < aspect_ratio < 2.0 and extent > 0.7

    def detect_triangle(
        self,
        cnt: np.ndarray, 
        area: float
    ) -> bool:
        retval, triangle = cv2.minEnclosingTriangle(cnt)
        if triangle is None:
          return False
        tri_area = cv2.contourArea(np.int32(triangle))
        return 0.75 < area / tri_area < 1.1

    def detect_circle(
        self,
        cnt: np.ndarray, 
        area: float
        ) -> tuple[int, int] | None:

        (x0, y0), radius = cv2.minEnclosingCircle(cnt)
        circle_area = np.pi * (radius ** 2)
        roundness = area / circle_area
        if 0.7 < roundness < 1.2:
          return (int(x0), int(y0))
        return None
    
    def get_objects(
        self,
        img: np.ndarray
    ) -> list:
        objects = []
        s_img = img.shape[0] * img.shape[1]
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
          area = cv2.contourArea(cnt)
          if area < s_img*0.001:
            continue
          approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
          M = cv2.moments(approx)
          if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
          else:
            cx, cy = 0, 0
          
          circle_center = self.detect_circle(cnt, area)
          if circle_center:
            objects.append(('Circle', circle_center))
            continue

          if self.detect_square(approx, area):
            objects.append(('Square', (cx, cy)))
            continue

          if self.detect_triangle(cnt, area):
            objects.append(('Triangle', (cx, cy)))
            continue

          objects.append((f"Polygon_{len(approx)}", (cx, cy)))

        return objects

    def find_objects( self, image: np.ndarray) -> list:
        if image is None:
          return []

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        all_objects = []
        used_mask = np.zeros(h.shape, dtype=np.uint8)

        for color_name in self.COLOR_FILTERS:
          channel, range = self.COLOR_FILTERS[color_name]['channel'], self.COLOR_FILTERS[color_name]['range']
          if channel == "H":
            mask = cv2.inRange(h, range[0], range[1])
          else:
            mask = cv2.inRange(s, range[0], range[1])
          mask = cv2.bitwise_and(mask, cv2.bitwise_not(used_mask))

          filtered = cv2.bitwise_and(image, image, mask=mask)
          gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
          blurred = cv2.GaussianBlur(gray, (5, 5), 0)
          edges = cv2.Canny(blurred, 50, 150)
          kernel = np.ones((5, 5), np.uint8)
          closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
          dilated = cv2.dilate(closed, kernel, iterations=1)

          objs = self.get_objects(dilated)

          """fig, axes = plt.subplots(1, 7, figsize=(21,4))
          axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
          axes[0].set_title("Original")
          axes[1].imshow(mask, cmap='gray')
          axes[1].set_title("Mask")
          axes[2].imshow(cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB))
          axes[2].set_title("Filtered")
          axes[3].imshow(gray, cmap='gray')
          axes[3].set_title("Gray")
          axes[4].imshow(blurred, cmap='gray')
          axes[4].set_title("Blurred")
          axes[5].imshow(edges, cmap='gray')
          axes[5].set_title("Edges")
          axes[6].imshow(dilated, cmap='gray')
          axes[6].set_title("Dilated")
          for ax in axes:
                ax.axis('off')
          plt.suptitle(f"Color filter: {color_name}")
          plt.show()"""

          used_mask = cv2.bitwise_or(used_mask, mask)
          range = 70
          for typ, coord in objs:
            pts = [
              [coord[0] - range, coord[1] + range], [coord[0] + range, coord[1] + range],
              [coord[0] + range, coord[1] - range], [coord[0] - range, coord[1] - range]
            ]
            all_objects.append((np.array(pts), coord, typ, color_name))

        return all_objects

    def save_image(self, object: DObject):
        # Получаем координаты объекта
        x, y = int(object.position.x), int(object.position.y)
        line = f'{object.type} {object.color}: ({object.position.x:.1f}, {object.position.y:.1f})'
        
        # Нормальный размер шрифта
        font_scale = 0.7
        thickness = 2
        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        
        # Позиция текста - в левом верхнем углу изображения
        text_x = 10
        text_y = 30
        
        color = (255, 255, 255)  # Белый по умолчанию

        # Добавляем текст в левом верхнем углу
        cv2.putText(
            object.image, 
            line, 
            (text_x, text_y), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            color, 
            thickness
        )

        # Рисуем точку в центре объекта
        cv2.circle(object.image, (x, y), 6, color, -1)

        # Рисуем рамку вокруг объекта (используем bounding box из pts)
        if hasattr(object, 'pts') and object.pts is not None:
            pts = object.pts.astype(int)
            cv2.polylines(object.image, [pts], True, color, 2)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.detection_counter += 1
        
        filename = f"detection_{timestamp}_{self.detection_counter:03d}.jpg"
        filepath = f'{self.save_dir}/{filename}'

        success = cv2.imwrite(str(filepath), object.image)

        if success:
            print(f"Detection saved: {filepath}")
        else:
            print(f"Error saving: {filepath}")