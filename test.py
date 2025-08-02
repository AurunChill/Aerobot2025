import math
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, LineString, Point
from shapely.affinity import rotate


def find_gaps(distances, angles, deep_threshold=1.0, min_gap_width=0.8):
    """Находит дверные проемы в данных лидара"""
    gaps = []
    i = 0
    while i < len(distances) - 1:
        if distances[i+1] - distances[i] > deep_threshold:
            gap_start_idx = i
            j = i + 1
            while j < len(distances) and distances[j] > distances[gap_start_idx] + deep_threshold:
                j += 1
            if j < len(distances):
                # Границы проема
                x1 = distances[gap_start_idx] * math.cos(angles[gap_start_idx])
                y1 = distances[gap_start_idx] * math.sin(angles[gap_start_idx])
                x2 = distances[j] * math.cos(angles[j])
                y2 = distances[j] * math.sin(angles[j])
                gap_width = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if gap_width >= min_gap_width:
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    gaps.append({
                        'center': (cx, cy),
                        'start': (x1, y1),
                        'end': (x2, y2),
                        'start_idx': gap_start_idx,
                        'end_idx': j
                    })
                i = j
            else:
                i += 1
        else:
            i += 1
    return gaps


def create_room_polygon(distances, angles, gaps):
    """Создает полигон комнаты, закрывая дверные проёмы"""
    xs = [d * math.cos(a) for d, a in zip(distances, angles)]
    ys = [d * math.sin(a) for d, a in zip(distances, angles)]
    
    room_points = []
    skip_until = -1
    
    for i in range(len(xs)):
        if i <= skip_until:
            continue
            
        # Проверяем, не начинается ли здесь проём
        gap_found = False
        for gap in gaps:
            if i == gap['start_idx']:
                # Добавляем виртуальную стену вместо проема
                room_points.append((xs[i], ys[i]))
                room_points.append((xs[gap['end_idx']], ys[gap['end_idx']]))
                skip_until = gap['end_idx']
                gap_found = True
                break
        
        if not gap_found:
            room_points.append((xs[i], ys[i]))
    
    poly = Polygon(room_points)
    return poly.buffer(0) if not poly.is_valid else poly


def boustrophedon_path(poly: Polygon, step: float, angle: float = 0.0, 
                       safety_margin: float = 1.0) -> LineString:
    """Генерирует зигзагообразный путь для покрытия области"""
    # Применяем безопасный отступ от стен
    safe_poly = poly.buffer(-safety_margin)
    
    if safe_poly.is_empty:
        print(f"Область слишком мала для отступа {safety_margin}м")
        return LineString()
    
    # Поворачиваем для выравнивания линий сканирования
    rotated = rotate(safe_poly, -angle, origin='centroid', use_radians=False)
    minx, miny, maxx, maxy = rotated.bounds
    
    # Создаем линии сканирования
    path_points = []
    y = miny + step/2
    flip = False
    
    while y <= maxy - step/2:
        line = LineString([(minx - 1, y), (maxx + 1, y)])
        intersection = rotated.intersection(line)
        
        if not intersection.is_empty:
            if isinstance(intersection, LineString):
                coords = list(intersection.coords)
            else:
                # Обрабатываем множественные пересечения
                segments = [g for g in intersection.geoms if isinstance(g, LineString)]
                segments.sort(key=lambda s: s.bounds[0], reverse=flip)
                coords = []
                for seg in segments:
                    coords.extend(list(seg.coords))
            
            if flip and coords:
                coords.reverse()
            path_points.extend(coords)
            
        flip = not flip
        y += step
    
    # Поворачиваем обратно
    if len(path_points) > 1:
        path = LineString(path_points)
        return rotate(path, angle, origin=safe_poly.centroid, use_radians=False)
    return LineString()


def path_to_waypoints(path: LineString, initial_yaw: float = 0.0, 
                     waypoint_spacing: float = 0.5, scan_height: float = 1.5):
    """Конвертирует путь в waypoints для дрона"""
    if path.is_empty:
        return []
    
    coords = list(path.coords)
    waypoints = []
    current_yaw = initial_yaw
    
    # Прореживаем точки
    filtered = [coords[0]]
    for coord in coords[1:]:
        dist = Point(filtered[-1]).distance(Point(coord))
        if dist >= waypoint_spacing:
            filtered.append(coord)
    
    # Создаем waypoints
    for i, (x, y) in enumerate(filtered):
        if i < len(filtered) - 1:
            # Вычисляем направление к следующей точке
            dx = filtered[i+1][0] - x
            dy = filtered[i+1][1] - y
            target_yaw = math.degrees(math.atan2(dy, dx))
            
            # Относительный поворот
            relative_yaw = target_yaw - current_yaw
            while relative_yaw > 180: relative_yaw -= 360
            while relative_yaw < -180: relative_yaw += 360
            
            current_yaw = target_yaw
        else:
            relative_yaw = 0.0
        
        waypoints.append((x, y, scan_height, relative_yaw, 0.0))
    
    return waypoints


# === ОСНОВНАЯ ПРОГРАММА ===
if __name__ == "__main__":
    # Данные лидара
    # distances = [7.62, 7.64, 7.64, 7.66, 7.7, 7.76, 7.81, 7.89, 7.95, 8.08, 8.16, 7.81, 7.16, 6.82, 6.34, 5.96, 5.67, 5.31, 5.11, 4.86, 4.69, 4.49, 4.35, 4.21, 4.09, 3.96, 3.83, 3.73, 3.66, 3.6, 3.53, 3.46, 3.38, 3.32, 3.32, 3.25, 3.22, 3.18, 3.16, 3.15, 3.12, 3.11, 3.08, 3.07, 3.09, 3.08, 3.09, 3.09, 3.11, 3.11, 3.15, 3.17, 3.19, 3.23, 3.26, 3.33, 3.37, 3.42, 3.48, 3.55, 3.62, 3.71, 3.7, 3.55, 3.36, 3.24, 3.11, 3.0, 2.89, 2.81, 2.88, 5.18, 5.39, 5.78, 6.11, 6.49, 6.97, 7.34, 7.58, 7.46, 7.37, 7.34, 7.22, 7.18, 7.1, 7.06, 7.06, 7.01, 2.11, 2.13, 2.17, 2.15, 2.16, 2.18, 2.17, 2.19, 2.22, 2.24, 2.27, 2.31, 2.36, 2.37, 2.43, 2.47, 2.54, 2.59, 2.66, 2.52, 2.44, 2.35, 2.26, 2.18, 2.13, 2.04, 1.97, 1.95, 1.89, 1.87, 1.84, 1.8, 1.76, 1.73, 1.78, 6.43, 6.88, 6.83, 6.76, 6.71, 6.68, 6.64, 6.62, 6.59, 6.6, 6.58, 6.61, 6.6, 6.63, 6.66, 6.72, 6.77, 6.81, 6.89, 6.95, 7.05, 6.97, 6.38, 5.9, 5.62, 2.03, 1.97, 1.94, 1.99, 2.03, 2.1, 2.18, 2.24, 2.31, 2.43, 2.51, 2.64, 2.75, 2.91, 3.07, 3.27, 3.51, 3.69, 4.0, 4.44, 8.07, 7.96, 6.29, 7.19, 7.76, 7.72, 7.67, 7.64, 7.63, 7.61]
    # distances = [2.21, 2.22, 2.22, 2.22, 2.25, 2.29, 2.29, 2.31, 2.33, 2.36, 2.4, 2.43, 2.47, 2.5, 2.53, 2.6, 2.66, 2.74, 2.8, 2.88, 2.93, 3.06, 3.16, 3.25, 3.39, 3.55, 3.73, 3.67, 3.6, 3.52, 3.46, 3.37, 3.32, 3.27, 3.24, 3.18, 3.16, 3.12, 8.08, 8.07, 7.96, 7.95, 7.92, 7.89, 7.87, 7.87, 7.9, 7.9, 7.94, 7.96, 8.04, 8.11, 8.19, 3.25, 3.22, 3.26, 3.27, 3.33, 3.41, 3.48, 3.54, 3.62, 3.7, 3.77, 3.89, 3.81, 3.7, 3.55, 3.41, 3.33, 3.24, 3.14, 3.07, 3.0, 8.73, 8.55, 6.81, 7.19, 7.88, 8.04, 7.94, 7.86, 7.76, 7.7, 12.58, 12.51, 12.47, 12.41, 12.39, 7.54, 2.52, 2.54, 2.55, 2.56, 2.59, 2.61, 2.63, 2.68, 2.67, 2.74, 2.78, 2.83, 2.87, 2.94, 2.98, 3.06, 2.99, 2.85, 2.76, 2.65, 2.55, 2.45, 2.39, 2.32, 2.24, 2.19, 2.16, 2.11, 2.28, 5.86, 5.88, 6.4, 6.84, 7.15, 7.03, 6.98, 6.91, 6.84, 6.81, 6.79, 6.75, 6.74, 6.71, 6.73, 6.74, 6.75, 6.78, 6.81, 6.86, 6.9, 6.93, 2.05, 1.87, 1.92, 1.93, 1.96, 2.01, 2.04, 2.09, 2.13, 2.18, 2.22, 2.3, 2.37, 2.43, 2.51, 2.6, 2.73, 2.83, 2.79, 2.72, 2.64, 2.58, 2.55, 2.5, 2.47, 2.42, 2.37, 2.35, 2.33, 2.3, 2.28, 2.28, 2.27, 2.25, 2.23, 2.22, 2.23]
    # distances = [6.58, 6.59, 6.6, 6.62, 6.66, 6.7, 6.74, 6.82, 6.87, 6.97, 7.03, 7.15, 7.0, 6.66, 6.21, 5.98, 7.84, 8.05, 8.24, 8.5, 8.7, 2.32, 2.28, 2.38, 2.48, 2.58, 2.71, 2.84, 2.98, 3.13, 3.34, 3.38, 3.31, 3.27, 3.21, 3.16, 3.14, 3.12, 3.08, 3.07, 3.05, 3.01, 3.02, 3.02, 3.01, 7.9, 7.89, 7.91, 7.96, 7.99, 8.04, 8.1, 8.15, 8.23, 8.36, 8.49, 8.06, 7.39, 8.88, 3.45, 3.53, 3.62, 3.69, 3.78, 3.91, 4.01, 4.16, 4.28, 4.32, 4.18, 4.1, 3.97, 3.88, 3.76, 3.69, 3.61, 3.53, 3.68, 7.87, 8.55, 8.48, 8.37, 8.28, 8.22, 8.17, 8.13, 8.09, 8.05, 8.06, 8.03, 3.18, 3.21, 3.21, 3.24, 3.25, 3.27, 3.32, 3.35, 3.38, 3.45, 3.5, 3.55, 3.61, 3.53, 3.33, 3.15, 3.01, 2.88, 2.76, 2.65, 2.52, 2.46, 2.4, 2.33, 2.24, 2.17, 2.16, 2.1, 2.06, 2.01, 1.98, 1.95, 1.92, 1.9, 1.87, 1.85, 1.85, 1.83, 1.82, 1.79, 1.8, 1.81, 1.79, 1.79, 1.8, 1.79, 1.8, 1.8, 1.83, 1.82, 1.85, 1.85, 1.9, 1.9, 1.94, 1.96, 2.0, 2.04, 2.08, 2.13, 2.19, 2.23, 2.29, 2.37, 2.38, 2.32, 2.23, 2.16, 2.09, 2.03, 1.98, 1.91, 1.88, 1.86, 1.84, 1.79, 1.77, 1.73, 1.7, 1.7, 1.68, 1.66, 1.65, 1.66, 1.63, 1.61, 6.57, 6.57]
    distances = [5.29, 4.55, 4.01, 3.58, 3.08, 2.85, 2.64, 2.39, 2.33, 2.39, 2.44, 2.51, 2.56, 2.61, 2.68, 2.77, 2.84, 2.96, 3.07, 3.2, 3.29, 3.49, 13.3, 12.99, 7.02, 6.88, 6.72, 5.02, 5.26, 5.71, 6.31, 6.28, 6.23, 6.16, 6.11, 6.05, 6.04, 6.02, 10.88, 10.86, 10.87, 10.88, 10.92, 10.95, 11.02, 11.07, 6.15, 6.21, 6.28, 6.34, 6.41, 6.51, 6.06, 5.71, 5.27, 4.92, 4.71, 4.45, 4.22, 4.06, 3.9, 3.74, 3.64, 3.49, 3.39, 3.29, 3.2, 3.14, 3.06, 2.98, 2.94, 2.88, 2.83, 2.77, 2.74, 2.7, 2.67, 2.64, 2.63, 2.6, 2.6, 2.58, 2.56, 2.58, 2.56, 2.54, 2.56, 2.55, 2.59, 2.61, 2.64, 2.67, 2.69, 2.71, 2.77, 2.81, 2.87, 2.9, 2.95, 3.02, 3.11, 3.14, 3.25, 3.35, 3.44, 3.6, 3.68, 3.85, 3.97, 4.16, 4.38, 4.5, 4.41, 4.32, 4.2, 4.18, 4.1, 4.03, 3.98, 3.92, 3.88, 3.84, 3.82, 3.8, 3.78, 3.77, 3.72, 3.75, 3.73, 3.74, 3.74, 3.76, 3.76, 3.8, 3.83, 3.86, 3.88, 3.92, 3.99, 4.03, 4.1, 4.2, 4.24, 4.34, 4.4, 4.52, 4.66, 4.77, 4.92, 5.05, 5.24, 5.38, 5.62, 5.87, 6.14, 6.4, 6.72, 7.18, 7.53, 8.0, 7.89, 7.72, 7.63, 7.52, 7.43, 12.52, 12.4, 12.28, 12.21, 12.15, 12.09, 7.12, 7.1, 7.1, 7.12, 7.12, 7.15, 6.98]
    angles = [-3.12, -3.09, -3.05, -3.02, -2.98, -2.95, -2.91, -2.88, -2.84, -2.81, -2.77, -2.74, -2.7, -2.67, -2.63, -2.6, -2.56, -2.53, -2.49, -2.46, -2.42, -2.39, -2.35, -2.32, -2.28, -2.25, -2.21, -2.18, -2.14, -2.11, -2.07, -2.04, -2.0, -1.97, -1.93, -1.9, -1.86, -1.83, -1.79, -1.76, -1.72, -1.69, -1.65, -1.62, -1.58, -1.55, -1.51, -1.48, -1.44, -1.41, -1.37, -1.34, -1.3, -1.27, -1.23, -1.2, -1.16, -1.13, -1.09, -1.06, -1.02, -0.99, -0.95, -0.92, -0.88, -0.85, -0.81, -0.78, -0.74, -0.71, -0.67, -0.64, -0.6, -0.57, -0.53, -0.5, -0.46, -0.43, -0.39, -0.36, -0.32, -0.29, -0.25, -0.22, -0.18, -0.15, -0.11, -0.08, -0.04, 0.04, 0.08, 0.11, 0.15, 0.18, 0.22, 0.25, 0.29, 0.32, 0.36, 0.39, 0.43, 0.46, 0.5, 0.53, 0.57, 0.6, 0.64, 0.67, 0.71, 0.74, 0.78, 0.81, 0.85, 0.88, 0.92, 0.95, 0.99, 1.02, 1.06, 1.09, 1.13, 1.16, 1.2, 1.23, 1.27, 1.3, 1.34, 1.37, 1.41, 1.44, 1.48, 1.51, 1.55, 1.58, 1.62, 1.65, 1.69, 1.72, 1.76, 1.79, 1.83, 1.86, 1.9, 1.93, 1.97, 2.0, 2.04, 2.07, 2.11, 2.14, 2.18, 2.21, 2.25, 2.28, 2.32, 2.35, 2.39, 2.42, 2.46, 2.49, 2.53, 2.56, 2.6, 2.63, 2.67, 2.7, 2.74, 2.77, 2.81, 2.84, 2.88, 2.91, 2.95, 2.98, 3.02, 3.05, 3.09, 3.12]

    min_indx = distances.index(min(distances))
    distances = distances[min_indx:] + distances[:min_indx]
    angles = angles[min_indx:] + angles[:min_indx]

    # ПАРАМЕТРЫ
    SCAN_ANGLE = 0    # Угол линий сканирования (0=горизонт, 90=вертикаль)
    SCAN_STEP = 0.8     # Расстояние между линиями
    SAFETY_MARGIN = 0.75 # Отступ от стен
    
    # 1. Находим проемы
    gaps = find_gaps(distances, angles, deep_threshold=2, min_gap_width=0.8)
    print(f"Найдено проемов: {len(gaps)}")
    
    # 2. Создаем полигон комнаты
    room_poly = create_room_polygon(distances, angles, gaps)
    
    # 3. Генерируем путь
    path = boustrophedon_path(room_poly, SCAN_STEP, SCAN_ANGLE, SAFETY_MARGIN)
    
    # 4. Конвертируем в waypoints
    waypoints = path_to_waypoints(path, initial_yaw=0.0)
    
    print(f"\nСгенерировано waypoints: {len(waypoints)}")
    for i, (x, y, z, yaw, hold) in enumerate(waypoints[:5]):
        print(f"WP{i}: x={x:.2f}, y={y:.2f}, z={z:.2f}, yaw={yaw:.1f}°")
    
    # 5. Визуализация
    plt.figure(figsize=(10, 10))
    
    # Лидар
    xs = [d * math.cos(a) for d, a in zip(distances, angles)]
    ys = [d * math.sin(a) for d, a in zip(distances, angles)]
    plt.plot(xs, ys, 'b.', alpha=0.3, label='Лидар')
    
    # Комната
    if room_poly.exterior:
        x, y = room_poly.exterior.xy
        plt.fill(x, y, alpha=0.1, color='gray')
        plt.plot(x, y, 'k-', linewidth=1)
    
    # Проемы
    for gap in gaps:
        cx, cy = gap['center']
        plt.scatter(cx, cy, c='orange', s=200, marker='s', 
                   edgecolors='red', linewidth=2)
    
    # Путь
    if not path.is_empty:
        px, py = path.xy
        plt.plot(px, py, 'r-', linewidth=2, label='Маршрут')
        plt.scatter(px[0], py[0], c='green', s=100, marker='o', label='Старт')
        plt.scatter(px[-1], py[-1], c='red', s=100, marker='x', label='Финиш')
    
    # Waypoints
    if waypoints:
        wx = [w[0] for w in waypoints]
        wy = [w[1] for w in waypoints]
        plt.plot(wx, wy, 'g.', markersize=8, alpha=0.5)
    
    plt.scatter(0, 0, c='blue', s=200, marker='^', label='Дрон')
    plt.axis('equal')
    plt.grid(alpha=0.3)
    plt.xlabel('X (м)')
    plt.ylabel('Y (м)')
    plt.title(f'Маршрут сканирования (угол={SCAN_ANGLE}°, шаг={SCAN_STEP}м)')
    plt.legend()
    plt.show()