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
        self.speed = 1.5
        self.path_angle = 0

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
            case 'find_path':
                self.drone.rotate_to(self.path_angle)
                self.drone.move_forward(self.speed)
                self._find_path()
                self.logger.info(f'TURN INFO: {self.path_angle}/{self.drone.info_sens.get_yaw(system='ENU')}')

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
        self.path_angle = _get_image_angle(point)


def _get_path_points(img: np.ndarray) -> np.ndarray:
    binary = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = 255 - binary
    _, binary = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)

    skeleton = cv2.ximgproc.thinning(binary)
    points = np.column_stack(np.where(skeleton > 0))
    return points


def _get_image_angle(point: tuple[float, float]) -> float:
    return 180 - math.degrees(math.atan2(
        point[1] - IMG_CENTER[0],
        point[0] - IMG_CENTER[1]
    ))

