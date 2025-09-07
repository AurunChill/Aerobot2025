import math
import cv2
import numpy as np

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission


CAM_ANGLE = np.radians(69), np.radians(42)
IMG_SIZE = 1280, 720
IMG_CENTER = IMG_SIZE[0] // 2, IMG_SIZE[1] // 2


class RaceMission(Mission):
    HEIGHT = 1.5
 
    def __init__(self, drone: Drone):
        super().__init__(name='Race mission', drone=drone)
        self.status = 'takeoff'
        self.speed = 1
        self.path_angle = 11
        self.line_width = 30

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        match self.status:
            case 'takeoff':
                self.drone.update_navigation()
                if self.drone.at_height:
                    self.logger.info('new status: find_path')
                    self.status = 'find_path'
                    self.drone.node.create_timer(1, self._find_path)
            case 'find_path':
                self.drone.abs_rotate_to(self.path_angle)
                self.drone.move_forward(self.speed)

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
        point[1] += self.line_width
        self.path_angle = _get_image_angle(point, IMG_CENTER) + self.drone.info_sens.get_yaw()
        self.logger.info(f'TURN INFO: {self.path_angle:.2f}/{self.drone.info_sens.get_yaw():.2f}')


def _get_path_points(img: np.ndarray) -> np.ndarray:
    binary = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = 255 - binary
    _, binary = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)

    skeleton = cv2.ximgproc.thinning(binary)
    points = np.column_stack(np.where(skeleton > 0))
    return points


def _get_image_angle(
    point1: tuple[float, float],
    point2: tuple[float, float],
) -> float:
    return -math.degrees(math.atan2(
        point2[0] - point1[1],
        point2[1] - point1[0]
    ))

