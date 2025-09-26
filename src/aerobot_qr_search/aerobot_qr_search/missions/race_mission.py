import cv2
import numpy as np

from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.mavros_lidar import Lidar

CAM_ANGLE = np.radians(69), np.radians(42)
IMG_SIZE = 1280, 720
IMG_CENTER = 640, 360
RELATIVE_SPEED = 1
LINE_WIDTH = 0.132
TEST_WAY = False

class RaceMission(Mission):
    HEIGHT = 1

    def __init__(self, drone: Drone):
        super().__init__(name='Race mission', drone=drone)
        self.status = 'takeoff'
        self.hist_st = None
        self.started = False
        self.noda = self.drone.node.create_timer(0.5, self.drone.update_navigation)
        


    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True
        self.path_angle = self.drone.info_sens.get_yaw()

        self.logger.info(f"initial yaw: {self.path_angle}")

    def on_mission_end(self):
        self.drone.height = 0
        self.drone.safe_speed = True
        self.path_angle = 0#self.drone.info_sens.get_yaw()
        self.drone.land_client.land(fufu)

        self.logger.info(f"End yaw: {self.path_angle}")

    def try_pass_through(
        self,
        drone_pos: tuple[float, float, float],
        drone_yaw_enu: float,
        view_deg_enu: float,
        drone_width: float,
        min_safe_gap: float = 0.1
    ) -> tuple [str, tuple[float, float]] | str:
        """
        lidar: Lidar объект
        drone_yaw_enu: текущий yaw дрона (ENU градусы)
        view_deg_enu: направление движения (ENU градусы)
        drone_width: ширина дрона (м)
        min_safe_gap: минимальный запас (м)
        """

        gap = self.drone.lidar.get_view_gap(drone_yaw_enu, view_deg_enu, fov_deg=90)

        if gap is not None:
            if gap.width < drone_width + min_safe_gap:
                return "UP"

            if gap.width - drone_width <= min_safe_gap * 3:
                cx, cy = gap.center
                return "FIX", (cx, cy)

        return "CORRECT"

    def get_hist(self, image, mask=None):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], mask, [30, 32, 32], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist

    def is_start(self, image, threshold=0.3):
        hist_img = self.get_hist(image)
        dist = cv2.compareHist(self.hist_st, hist_img, method=cv2.HISTCMP_BHATTACHARYYA)
        return dist < threshold

    def on_setpoint_callback(self):
    
        #self.logger.debug(f'Z: {self.drone.info_sens.position.z}')

        match self.status:
            case 'takeoff':
                if self.drone.at_height and self.drone.stable:
                    self.logger.info('new status: find_path')
                    self.status = 'follow'
            case 'follow':
                if self.hist_st is None:
                    img = self.drone.camera_down.get_cv_image()
                    self.hist_st = self.get_hist(img)
                else:
                    if not self.started:
                        if not self.is_start(self.drone.camera_down.get_cv_image()):
                            self.started = True
                    if self.started and not self.is_start(self.drone.camera_down.get_cv_image()):
                        self.logger.info('new status: boarding')
                        self.status = "boarding"
                        self.on_mission_end()
                    else:
                        action = self.try_pass_through(
                            drone_pos=(
                            self.drone.info_sens.position.x,
                            self.drone.info_sens.position.y,
                            self.drone.info_sens.position.z,
                            ),
                            drone_yaw_enu=self.drone.info_sens.get_yaw(),
                            view_deg_enu=self.path_angle,
                            drone_width=0.3,
                            min_safe_gap=0.1
                        )

                        if isinstance(action, str):
                            if action == "UP":
                                self.logger.warning("Lidar: Obstacle! Up!")
                                current_pos = (
                                    self.drone.info_sens.position.x,
                                    self.drone.info_sens.position.y,
                                    self.drone.info_sens.position.z
                                )
                                up_point = (
                                    self.drone.info_sens.position.x,
                                    self.drone.info_sens.position.y,
                                    self.drone.info_sens.position.z + 0.1
                                )
                                if self.drone.path:
                                    end_point = self.drone.path.coords[-1]
                                    self.drone.path = self._make_path(up_point, end_point)
                                else:
                                    self.drone.path = Point(up_point)
                            if action == "CORRECT":

                                self.logger.debug("Lidar: Following")
                                self.drone.abs_rotate_to(self.path_angle)
                                self.logger.info('gooo')
                                self._find_path()
                            return

                        elif isinstance(action, tuple):
                            act, offset = action
                            if act == "FIX":
                                cx, cy = offset
                                self.logger.info(f"Lidar: Fix: ({cx:.2f}, {cy:.2f})")
                                current_pos = (
                                    self.drone.info_sens.position.x,
                                    self.drone.info_sens.position.y,
                                    self.drone.info_sens.position.z
                                )
                                corrected_point = (current_pos[0] + cx, current_pos[1] + cy, current_pos[2])
                                if self.drone.path:
                                    end_point = self.drone.path.coords[-1]
                                    corrected_point = (current_pos[0] + cx, current_pos[1] + cy, current_pos[2])
                                    self.drone.path = self._make_path(corrected_point, end_point)
                                else:
                                    corrected_point = (current_pos[0] + cx, current_pos[1] + cy, current_pos[2])
                                    self.drone.path = Point(corrected_point)
                                return



    def _find_path(self, SPEED=1):
        image = self.drone.camera_down.get_cv_image()
        if isinstance(image, np.ndarray):
            self.logger.info('finding points')

            drone_position = self.drone.info_sens.position.x, self.drone.info_sens.position.y, self.drone.info_sens.position.z
            drone_yaw, drone_roll, drone_pitch = self.drone.info_sens.get_yaw(), self.drone.info_sens.roll, self.drone.info_sens.pitch
            speed_on_img = IMG_SIZE[0] / (2 * np.tan((CAM_ANGLE[0] + CAM_ANGLE[1]) / 2)) * SPEED / drone_position[2]
            line_width_on_image = IMG_SIZE[0] / (2 * np.tan(CAM_ANGLE[0] / 2)) * LINE_WIDTH / drone_position[2]
            center = np.array((IMG_SIZE[1]/2, IMG_SIZE[0]/2))

            points = get_line(image, line_width_on_image)

            self.logger.info('Getted the line')

            if TEST_WAY:
                points = filter_points(image, points, speed_on_img)
                cand = choose_point(points, speed_on_img)

            else:
                cand = points[0]
            

            self.logger.debug(f'POINTS: {points}')
            
            self.logger.debug(f'CAND: {cand}')

            if cand is not None:
                cand = np.array(cand)
                future_angle = _get_angle(tuple(center), tuple(cand))
                cand = project_to_world(drone_position, drone_yaw,  drone_yaw, drone_roll, drone_pitch, cand[1], cand[0])

                self.drone.path = Point(cand)
                self.path_angle = future_angle + drone_yaw
                self.logger.debug(f'ROtate_TO:{future_angle}')

    def _make_path(self, *points) -> LineString | None:
        if any(points):
            return LineString([Point(*p) for p in points if p])
        return None


def project_to_world(drone_pos, yaw, pitch, roll, u, v, ground_z=0):
    """
    Перевод координат объекта на изображении в глобальные координаты
    с учетом наклона дрона и известной плоскости пола.
    """

    # dx, dy относительно центра изображения
    dx = u - IMG_SIZE[0] / 2
    dy = v - IMG_SIZE[1] / 2

    # Размер одного пикселя в метрах на высоте дрона (как у тебя)
    scale_x = 2 * drone_pos[2] * np.tan(CAM_ANGLE[0] / 2) / IMG_SIZE[0]
    scale_y = 2 * drone_pos[2] * np.tan(CAM_ANGLE[1] / 2) / IMG_SIZE[1]

    # Смещение в СК камеры
    x_cam = dx * scale_x
    y_cam = -dy * scale_y  # инверсия по Y
    z_cam = -drone_pos[2]  # камера смотрит "вниз"

    # Вектор направления в СК дрона (из камеры в точку на земле)
    dir_local = np.array([x_cam, y_cam, z_cam])
    dir_local = dir_local / np.linalg.norm(dir_local)

    # Поворот в глобальные координаты
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [ 0,   0, 1]])
    Ry = np.array([[cp, 0, sp],
                   [ 0, 1,  0],
                   [-sp, 0, cp]])
    Rx = np.array([[1,  0,   0],
                   [0, cr, -sr],
                   [0, sr,  cr]])

    R = Rz @ Ry @ Rx
    dir_global = R @ dir_local

    # Пересечение луча с плоскостью z=ground_z
    t = (ground_z - drone_pos[2]) / dir_global[2]
    obj_pos = np.array(drone_pos) + t * dir_global

    return obj_pos.tolist()

import matplotlib.pyplot as plt
def get_line(
    image: np.ndarray,
    line_width: int
    ) -> np.ndarray:
    binary = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = 255 - binary
    _, binary = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)

    """fig, axes = plt.subplots(1, 5, figsize=(21,4))
    axes[0].imshow(binary)
    axes[0].set_title("binary")"""

    k = line_width // 5
    if k > 0:
      for i in range(3):
          kernel = np.ones((int(k), int(k)), np.uint8)
          binary = cv2.erode(binary, kernel, cv2.BORDER_REFLECT)

          """axes[1+i].imshow(binary, cmap='gray')
          axes[1+i].set_title("gray")"""

    points = np.column_stack(np.where(binary > 0))

    """axes[4].imshow(image)
    axes[4].plot(points[:, 1], points[:, 0])
    axes[4].set_title("points")

    for ax in axes:
        ax.axis('off')
    plt.show()"""

    return points


def filter_points(
    image,
    points,
    speed: float,
    max_angle_deg: int = 45
    ) -> np.ndarray:

    if len(points) == 0:
      return []

    filtered = []

    c = 0

    while len(filtered) < 1:
        filtered = [points[0]]
        for p in points[1:]:
            if np.linalg.norm(p - filtered[-1]) >= speed/(2**c):
              filtered.append(p)
        
        print(c, filtered)
        """plt.imshow(image)
        plt.plot(filtered[:, 1], filtered[:, 0])
        plt.show()"""

        filtered = np.array([(y, x) for y, x in filtered if y < IMG_SIZE[1] / 2])
        c += 1
        """plt.imshow(image)
        plt.plot(filtered[:, 1], filtered[:, 0])
        plt.show()"""

    return filtered


def _get_angle(
    point1: tuple[float, float],
    point2: tuple[float, float]
) -> float:

    vector = - point2[0] + point1[0], point2[1] - point1[1]
    return -np.degrees(np.arctan2(vector[0], vector[1]))


def choose_point(
    points,
    speed: float
    ) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:

    if len(points) == 0:
      return None

    center = np.array((IMG_SIZE[0]/2, IMG_SIZE[1]/2))
    distances = np.linalg.norm(points - center, axis=1)
    idx_best = np.argmin(np.abs(distances - speed))
    point = tuple(points[idx_best]) if len(points) > 0 else None

    return point

def fufu(res):
    print("ILLUMINATY")