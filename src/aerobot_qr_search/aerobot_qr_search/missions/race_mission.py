
import cv2
import numpy as np
import matplotlib.pyplot as plt

from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class RaceMission(Mission):
    HEIGHT = 0.5
 
    def __init__(self, drone: Drone):
        super().__init__(name="Race mission", drone=drone)
        self.status = None

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True

    def on_mission_end(self):
        self.logger.info("||\n" * 10)

    def on_setpoint_callback(self):
        self.drone.update_navigation()

        self._find_path()


    def _find_path(self):
        camera_down_img = self.drone.camera_down.get_cv_image()
        points = _get_path_points(camera_down_img)
        if not points.shape[0]:
            return

        drone_pos = self.drone.info_sens.position.x, self.drone.info_sens.position.y
        goal = _convert_pix_offset_to_position(
            points[0],
            camera_down_img.shape,
            drone_pos
        )
        path = _make_path_to_point(drone_pos, goal)
        angle = _get_angle_between_points(drone_pos, goal)

        self.drone.rotate_to(angle)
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
    image_point: tuple[int, int],
    img_size: tuple[int, int],
    drone_position: tuple[float, float]
) -> tuple[float, float]:
    # ToDo
    return (drone_position[0] + 1, drone_position[1] + 1)

def _get_angle_between_points(
        point1: tuple[float, float],
        point2: tuple[float, float]
) -> float:
    # ToDo
    return 45.
