import math
import cv2
import numpy as np

from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission


CAM_ANGLE = np.radians(69), np.radians(42)
IMG_SIZE = 1280, 720
IMG_CENTER = 640, 360
RELATIVE_SPEED = 1
LINE_WIDTH = 0.132


class RaceMission(Mission):
    HEIGHT = 1

    def __init__(self, drone: Drone):
        super().__init__(name='Race mission', drone=drone)
        self.status = 'takeoff'

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True
        self.path_angle = self.drone.info_sens.get_yaw()

        self.logger.info(f"initial yaw: {self.path_angle}")

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        match self.status:
            case 'takeoff':
                if self.drone.at_height and self.drone.stable:
                    self.logger.info('new status: find_path')
                    self.status = 'follow'
                    self._find_path()
            case 'follow':
                self.drone.abs_rotate_to(self.path_angle)
                # if self.drone.at_end:
                #     self._find_path()
        self.drone.update_navigation()

    def _find_path(self):
        camera_down_img = self.drone.camera_down.get_cv_image()
        drone_pos = self.drone.info_sens.position.x, self.drone.info_sens.position.y, self.drone.info_sens.position.z
        drone_angle = self.drone.info_sens.get_yaw()

        p1, p2, angle = _get_next_point(camera_down_img, drone_pos, drone_angle)

        path = _make_path(drone_pos, p1, p2)
        if path is not None:
            self.drone.path = path
        if angle is not None:
            self.path_angle = angle

        self.logger.info(f'path: {self.drone.path} angle: {self.drone.info_sens.get_yaw():.2f}/{self.path_angle:.2f}')


def _make_path(*points) -> LineString | None:
    if any(points):
        return LineString([Point(*p) for p in points if p])
    return None


# =============== path finding ===============
def _convert_pix_offset_to_position(
    drone_position: tuple[float, float, float],
    drone_angle: float,
    coords_on_img: tuple[int, int],
) -> tuple[float, float, float]:
    drone_on_img = IMG_SIZE[0] / 2, IMG_SIZE[1] / 2
    angle = np.deg2rad(drone_angle - 90)
    dx, dy = coords_on_img[0] - drone_on_img[0], coords_on_img[1] - drone_on_img[1]
    scale_dx = 2 * drone_position[2] * np.tan(CAM_ANGLE[0] / 2) / IMG_SIZE[0] * dx
    scale_dy = 2 * drone_position[2] * np.tan(CAM_ANGLE[1] / 2) / IMG_SIZE[1] * dy
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    real_dx = scale_dx * cos_a - scale_dy * sin_a
    real_dy = scale_dx * sin_a + scale_dy * cos_a
    new_drone_position = (
        drone_position[0] + RELATIVE_SPEED * real_dx,
        drone_position[1] + RELATIVE_SPEED * real_dy,
        drone_position[2]
    )
    return new_drone_position


def _get_angle(
    point1: tuple[float, float],
    point2: tuple[float, float]
) -> float:
    vector = point2[0] - point1[0], point2[1] - point1[1]
    return math.degrees(math.atan2(vector[0], vector[1])) + 90


def _get_line(
    image: np.ndarray
) -> np.ndarray:

    binary = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = 255 - binary
    binary = binary.T
    _, binary = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)

    kernel = np.ones((6, 6), np.uint8)
    binary = cv2.erode(binary, kernel, cv2.BORDER_REFLECT) 
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.erode(binary, kernel, cv2.BORDER_REFLECT) 
    #skeleton = cv2.ximgproc.thinning(binary)
    #points = np.column_stack(np.where(skeleton > 0))
    points = np.column_stack(np.where(binary > 0))
    return points


def _filter_points(
    points,
    speed: float,
) -> np.ndarray:
    if len(points) == 0:
        return []

    filtered = [points[0]]

    for p in points[1:]:
        if np.linalg.norm(p - filtered[-1]) >= speed:
            filtered.append(p)
    filtered = [(x, y) for x, y in filtered if y < IMG_SIZE[1] / 2]

    return np.array(filtered)


def _choose_points(
    points,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if len(points) == 0:
      return None, None

    center = np.array((IMG_SIZE[0]/2, IMG_SIZE[1]/2))
    distances = np.linalg.norm(points - center, axis=1)
    idx_sorted = np.argsort(distances)

    point1 = tuple(points[idx_sorted[0]]) if len(points) > 0 else None
    point2 = tuple(points[idx_sorted[1]]) if len(points) > 1 else None

    return point1, point2


def _get_next_point(
    image: np.ndarray,
    drone_position: tuple[float, float, float],
    drone_angle: float
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None, float | None]:
    speed_on_img = IMG_SIZE[0] / (2 * np.tan((CAM_ANGLE[0] + CAM_ANGLE[1]) / 2)) * 0.5 / drone_position[2]

    points = _get_line(image)
    for point in points:
        cv2.circle(image, point, 5, (0,255, 255), -1)

    if drone_position[2] < 1.5: # подсчитать когда будут ирл данные
        cand1, cand2 = points[0], None
    else:
        points = _filter_points(points, speed_on_img)

        cand1, cand2 = _choose_points(points)
    if cand1 is not None and cand2 is not None:
        cand1 = np.array(cand1)
        cand2 = np.array(cand2)
        image_angle = _get_angle(tuple(cand1), tuple(cand2))
        print('-=-=-= points:', IMG_CENTER, cand1, cand2)
        print('-=-=-= image angle:', image_angle)

        cv2.line(image, IMG_CENTER, cand1, (255, 0, 0), 5)
        cv2.line(image, cand1, cand2, (255, 0, 0), 5)
        cv2.imwrite('pathfinding.png', image)

        cand1 = _convert_pix_offset_to_position(drone_position, drone_angle, cand1)
        cand2 = _convert_pix_offset_to_position(drone_position, drone_angle, cand2)
        future_angle = _get_angle(tuple(cand1), tuple(cand2))
        print('-=-=-= real angle:', future_angle)

        return cand1, cand2, future_angle
    else:
        angle = _get_angle(IMG_CENTER, cand1)
        print('-=-=-= points:', IMG_CENTER, cand1, cand2)
        print('-=-=-= image angle:', angle)
        print('-=-=-= drone angle:', drone_angle)

        cv2.line(image, IMG_CENTER, cand1, (255, 0, 0), 5)
        cv2.imwrite('pathfinding.png', image)

        cand1 = _convert_pix_offset_to_position(drone_position, drone_angle, cand1)
        angle = _get_angle(drone_position, cand1)
        print('-=-=-= real angle:', angle)
        return cand1, None, angle
