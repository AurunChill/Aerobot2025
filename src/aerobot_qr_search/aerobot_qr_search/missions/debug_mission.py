#!/usr/bin/env python3
from shapely.geometry import LineString, Point

from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.global_local import GlobalLocal


class DebugMission(Mission):
    """Debug mission: takeoff -> circle -> stop at end point."""
    HEIGHT = 5
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Circle Mission", drone=drone)
        self.status = None

    def on_mission_start(self):
        self.drone.height = self.HEIGHT
        self.drone.safe_speed = True
        self.drone.abs_rotate_to(target_deg=315)
        self.status = 'takeoff'

    def on_mission_end(self):
        pass

    def on_setpoint_callback(self):
        self.drone.update_navigation()

        match self.status:
            case 'takeoff':
                if self.drone.at_height:
                    self.logger.info("Takeoff complete, starting path")
                    self.status = 'rect_path'
                    cur_position = self.drone.info_sens.position
                    cur_point = Point(cur_position.x, cur_position.y)
                    path = LineString([
                        (cur_point.x, cur_point.y),
                        Point(cur_point.x + 6, cur_point.y),      # Вправо на 6м
                        Point(cur_point.x + 6, cur_point.y + 7),  # Вверх на 7м
                        Point(cur_point.x, cur_point.y + 7),      # Влево на 6м
                        (cur_point.x, cur_point.y)                # Обратно к началу
                    ])
                    self.drone.path = path
                else:
                    cur_height = self.drone.info_sens.position.z
                    self.logger.info(f"Height: ({cur_height:.2f}m/{self.HEIGHT}m)")
                # Просто устанавливаем целевую высоту
            #     self.drone.set_height(height=self.HEIGHT)
            #     if self.drone.is_height_reached():
            #         self.logger.info("Takeoff complete, starting path")
            #         self.status = 'rect_path'
            #         cur_position = self.drone.loc_pos_sensor.get_position()
            #         cur_point = Point(cur_position.x, cur_position.y)
            #         path = LineString([
            #             (cur_point.x, cur_point.y),
            #             Point(cur_point.x + 6, cur_point.y),      # Вправо на 6м
            #             Point(cur_point.x + 6, cur_point.y + 7),  # Вверх на 7м
            #             Point(cur_point.x, cur_point.y + 7),      # Влево на 6м
            #             (cur_point.x, cur_point.y)                # Обратно к началу
            #         ])
            #         self.drone.move_along(path=path, speed_limit=1.0)
                    
            # case 'rect_path':
            #     if self.drone.is_path_complete():
            #         if not self.is_rotating:
            #             self.logger.info("PATH COMPLETE. Starting rotation")
            #             self.drone.stop_movement()  # Останавливаем путь
            #             self.drone.rotate_to(degree=90, system='enu')
            #             self.is_rotating = True
                        
            #         elif self.drone.is_rotation_complete():
            #             self.logger.info("ROTATION COMPLETE. Landing")
            #             self.is_rotating = False
            #             self.status = 'land'
            #             self.drone.set_height(0)  # Устанавливаем высоту 0 для посадки
                        
            # case 'land':
            #     if self.drone.is_height_reached(tolerance=0.1):  # Более строгая толерантность для посадки
            #         self.logger.info("Landing complete. Mission finished")
            #         self.drone.land_client.land()  # Вызываем сервис посадки
            #         self.status = 'complete'
                    
            # case 'complete':
            #     pass