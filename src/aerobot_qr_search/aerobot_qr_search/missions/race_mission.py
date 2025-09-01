import math
import cv2
import numpy as np

from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


CAM_ANGLE = np.radians(69), np.radians(42)
IMG_SIZE = 1280, 720


class RaceMission(Mission):
    HEIGHT = 1
 
    def __init__(self, drone: Drone):
        super().__init__(name='Race mission', drone=drone)
        self.status = 'takeoff'

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        self.drone.update_navigation()

        match self.status:
            case 'takeoff':
                if self.drone.info_sens.position.z > self.HEIGHT * 0.98:
                    self.logger.info('new status: find_path')
                    self.status = 'find_path'
            case 'find_path':
                self._find_path()
                if self.drone.path:
                    self.logger.info(f'path: {self.drone.path} angle: {self.drone.info_sens.get_yaw()}')
                    self.logger.info('new status: wait')
                    self.status = 'wait'
            case 'wait':
                if self.drone.progress > 0.5:
                    self.status = 'find_path'

    def _find_path(self):
        camera_down_img = self.drone.camera_down.get_cv_image()
        points = _get_path_points(camera_down_img)
        if not points.shape[0]:
            return
        for point in points:
            if point[0] < IMG_SIZE[1] // 2:
                break
        else:
            return

        drone_pos = self.drone.info_sens.position.x, self.drone.info_sens.position.y, self.drone.info_sens.position.z
        goal = _convert_pix_offset_to_position(
            drone_pos,
            self.drone.info_sens.get_yaw(),
            point
        )
        path = _make_path_to_point(drone_pos[:2], goal)
        angle = _get_angle_between_points(drone_pos, goal)

        self.drone.abs_rotate_to(angle)
        self.drone.path = path


def _get_path_points(img: np.ndarray) -> np.ndarray:
    binary = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = 255 - binary
    _, binary = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)

    skeleton = cv2.ximgproc.thinning(binary)
    points = np.column_stack(np.where(skeleton > 0))
    return points

def _make_path_to_point(start: tuple[float, float], end: tuple[float, float]) -> LineString:
    return LineString([
        Point(*start),
        Point(*end)
    ])

def _convert_pix_offset_to_position(
    drone_position: tuple[float, float, float],
    drone_angle: float,
    coords_on_img: tuple[int, int],
) -> tuple[float, float]:
    drone_on_img = IMG_SIZE[0] / 2, IMG_SIZE[1] / 2
    drone_angle = np.deg2rad(drone_angle - 90)
    dx, dy = coords_on_img[0] - drone_on_img[0], coords_on_img[1] - drone_on_img[1]
    scale_dx = 2*drone_position[2]*np.tan(CAM_ANGLE[0]/2)/IMG_SIZE[0]*dx
    scale_dy = 2*drone_position[2]*np.tan(CAM_ANGLE[1]/2)/IMG_SIZE[1]*dy
    cos_a, sin_a = np.cos(drone_angle), np.sin(drone_angle)
    real_dx = scale_dx * cos_a - scale_dy * sin_a
    real_dy = scale_dx * sin_a + scale_dy * cos_a
    new_drone_position = drone_position[0] + real_dx, drone_position[1] + real_dy
    return new_drone_position

def _get_angle_between_points(
    point1: tuple[float, float],
    point2: tuple[float, float]
) -> float:
    vector = point2[0] - point1[0], point2[1] - point1[1]
    return -math.degrees(math.atan2(vector[1], vector[0])) + 90

