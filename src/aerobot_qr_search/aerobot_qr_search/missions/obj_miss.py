from   enum import Enum
import math
from   typing import Optional, Tuple, List
from   time import time
from   collections import defaultdict, deque
from   uuid import uuid4

import numpy as np
from   shapely.geometry import LineString, Point, Polygon, MultiPolygon
from   shapely.affinity import translate, rotate
from   shapely.ops import unary_union

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.mavros_lidar import Gap
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.pathfinder import SafePolygonPlanner
from   aerobot_qr_search.detector import ShapeDetector, DObject


class Room:
    def __init__(self,
        path: Optional[LineString] = None,
        polygon: Optional[Polygon | MultiPolygon] = None,
        gaps: Optional[list[Gap]] = None
    ):
        self.id = str(uuid4())
        self.path: Optional[LineString] = path
        self.gaps: list[Gap] = gaps if gaps is not None else []
        self.cur_poly: Optional[Polygon] = polygon
        self.prev_poly: Optional[Polygon] = None
        self.full_poly: Optional[Polygon | MultiPolygon] = polygon

    def get_common_gap(self, other: 'Room') -> Optional[Gap]:
        for gp1 in self.gaps:
            for gp2 in other.gaps:
                if gp1.in_range(other=gp2, radius=0.5):
                    return gp1
        return None

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other: object):
        if not isinstance(other, Room):
            return False
        return self.id == other.id

    def __repr__(self):
        return f"Room(id='{self.id[:8]}', gaps={len(self.gaps)})"

class RoomGraph:
    RADIUS_INTERSECT = 0.5
    DIST_FROM_CENTER = 1

    def __init__(self):
        self.graph = defaultdict(list)
        self.current_room: Optional[Room] = None
        self.all_gaps: list[Gap] = []
        self.map: Polygon | MultiPolygon = None


    def find_path_between_rooms(self, start_room: Room, target_room: Room) -> List[Room]:
        """Находит кратчайший путь между двумя комнатами через граф"""
        if start_room == target_room:
            return []
            
        queue = deque([(start_room, [])])
        visited = set()
        
        while queue:
            current_room, path = queue.popleft()
            if current_room == target_room:
                return path
                
            visited.add(current_room)
            
            for neighbor in self.graph.get(current_room, []):
                if neighbor not in visited:
                    queue.append((neighbor, path + [neighbor]))
                    
        return []  # Путь не найден


    def find_room_by_point(self, point: Point) -> Room | None:
        for room in self.graph.keys():
            if room.full_poly.intersects(point):
                return room

    
    def find_room_by_gap(self, target_gap: Gap, radius: float, exclude_room: Optional[Room] = None) -> Optional[Room]:
        for room in self.graph.keys():
            if room == exclude_room:
                continue
            for gap in room.gaps:
                if gap.in_range(target_gap, radius):
                    return room
        return None

    def __str__(self) -> str:
        if not self.graph:
            return "RoomGraph is empty."
        
        output_lines = ["RoomGraph Connections:"]
        for room, neighbours in self.graph.items():
            output_lines.append(f"  - {room!r} connects to:")
            
            if not neighbours:
                output_lines.append("    -> (None)")
            else:
                for neighbour in neighbours:
                    output_lines.append(f"    -> {neighbour!r}")
        return "\n".join(output_lines)

  
class States(Enum):
    TAKEOFF = 'takeoff'
    SCAN = 'scan'
    SEARCH = 'search'
    MOVE_ROOM = 'move_new_room'
    MOVE_TO_GAP = 'move_to_gap'
    ADJUST_AT_GAP = 'adjust_at_gap'
    CROSS_GAP = 'cross_gap'
    MOVE_LAND = 'move_land'
    LAND = 'land'


class ObjMiss(Mission):
    FLIGHT_HEIGHT = 1.8
    BOUF_DIST_FROM_WALL = 1.3
    BOUF_STEP = 0.9
    GAP_INTERSECT_RADIUS = 1.25
    GAP_APPROACH_DIST = 1.45
    GAP_IN_RANGE = 1.25
    POLY_AREA_LIMIT = 7 # meters square

    GAP_POS_ERROR = 0.2
    GAP_HOLD_DIST = 0.8

    OFFSET_ERROR = 0.4
    START_OBJ_ERROR = 0.6

    def __init__(self, drone: Drone):
        super().__init__(name="ObjMiss Mission :3", drone=drone)
        self.state: Optional[States] = None

        self.scan_position = None
        self.scan_yaw = None

        self.rg = RoomGraph()

        self.target_room_seq: list[Room] = []
        self.current_gap: Optional[Gap] = None

        self.is_landing_run = False

        self.all_detections: list[DObject] = []
        self.room_detections = defaultdict(list)

        self.detector = ShapeDetector()
        self.detections: list[tuple[float, float]] = []

        self._state_timer = time()
        self.mission_completed = False

    def on_mission_start(self):
        self.logger.warning('ObjMiss started!')
        self.drone.safe_speed = True
        self.drone.camera_down.enhance_search = True
        self.state = States.TAKEOFF
        self.drone.height = self.FLIGHT_HEIGHT

    def on_mission_end(self):
        self.mission_completed = True
        self.logger.warning('ObjMiss ended!')

    def on_setpoint_callback(self):
        if self.mission_completed:
            return
        
        self.drone.update_navigation()
        match self.state:
            case States.TAKEOFF: self._process_takeoff()
            case States.SCAN: self._process_scan()
            case States.SEARCH: self._process_search()
            case States.MOVE_ROOM: self._process_move_new_room()
            case States.MOVE_TO_GAP: self._process_move_to_gap()
            case States.ADJUST_AT_GAP: self._process_adjust_at_gap()
            case States.CROSS_GAP: self._process_cross_gap()
            case States.MOVE_LAND: self._process_move_land()
            case States.LAND: self._process_land()

        if time() - self._state_timer > 1:
            pos = self.drone.info_sens.position
            self.logger.info(f'Current state: {self.state}. Position: ({round(pos.x, 2)}, {round(pos.y, 2)}, {round(pos.z, 2)})')
            self._state_timer = time()

    def _process_takeoff(self):
        if self.drone.at_height and self.drone.stable:
            self.state = States.SCAN

    def _process_scan(self):
        if not self.drone.stable: 
            self.logger.info(f'Drone is not stable. Cancle scanning')
            return 
        position = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()
        self.scan_position = position
        self.scan_yaw = yaw

        if self.rg.current_room is None:
            self.logger.info('Setting up initial room')
            self.rg.current_room = Room()
            self._add_room_to_graph(self.rg.current_room)

        r, a, gaps, raw_poly, path = self.drone.lidar.get_room_data(
            distance_from_wall=self.BOUF_DIST_FROM_WALL, b_step=self.BOUF_STEP
        )

        poly = self._handle_polygon(raw_poly)
        self._handle_gaps(gaps)
        path = self._handle_path(path)

        if poly.area < self.POLY_AREA_LIMIT:
            position = self.drone.info_sens.position
            self.drone.rotate_to(15)
            self.drone.path = Point(position.x - 0.1, position.y - 0.1)
            return
        
        if self.drone.visualizer:
            self.drone.visualizer.update_lidar(
                r, a, self.rg.current_room.gaps, self.rg.current_room.full_poly, 
                path
            )

        if not path.is_empty:
            self.logger.info(f'Continue to search in room')
            if not self.rg.current_room.path or self.rg.current_room.path.is_empty:
                self.rg.current_room.path = path
            else:
                self.rg.current_room.path = Utils.combine_paths(self.rg.current_room.path, path)
            self.drone.path = path
            self.state = States.SEARCH
            return

        self._add_room_to_graph(self.rg.current_room)
        path_to_target, target_gap, target_room = self._find_next_unexplored_gap()

        if target_gap is None:
            self.logger.info("Exploration complete. No unexplored gaps found. Starting landing sequence.")
            self._start_landing_sequence()
            return

        self.logger.info(f"Next target is a gap in room {target_room!r} at {target_gap.center}")
        self.target_room_seq = path_to_target
        self.current_gap = target_gap
        self.state = States.MOVE_ROOM

    def _process_search(self):
        image = self.drone.camera_down.get_cv_image()
        if image is None:
            return
        
        objs = self.detector.find_objects(image)
        for obj in objs:
            pts, _, type, color = obj
            z_c = round(self.drone.info_sens.position.z, 1)
            offset = self._calculate_offset(
                pts=pts, height_m=z_c,
                img_width=image.shape[1], img_height=image.shape[0]
            )
            off_point = self._offset_path(offset=offset)
            if ('polygon' in type.lower()) or (self.START_OBJ_ERROR > off_point.x > -self.START_OBJ_ERROR or self.START_OBJ_ERROR> off_point.y > -self.START_OBJ_ERROR):
                continue
            
            obj = DObject(pts=pts, type=type, color=color, position=None, image=image)
            self.room_detections[obj].append(off_point)

        if self.drone.at_end and self.drone.stable:
            self.state = States.SCAN

    def _process_move_new_room(self):
        room_objects = []
        if self.room_detections:
            for obj in self.room_detections.keys():
                sum_x, sum_y = 0, 0
                for distances in self.room_detections[obj]:
                    sum_x += distances.x
                    sum_y += distances.y
            length = len(self.room_detections[obj])
            x, y = round(sum_x / length, 2), round(sum_y / length, 2)
            obj.position = Point(x, y)
            room_objects.append(obj)
            self.detector.save_image(object=obj)
            self.logger.info(f'DETECTED: {obj.type} {obj.color} at x={obj.position.x} y={obj.position.y}')
        self.room_detections.clear()
        
        add_obj = []
        if self.all_detections:
            for room_obj in room_objects:
                if all([Utils.dist_p(room_obj.position, glob_obj.position) > self.OFFSET_ERROR for glob_obj in self.all_detections]):
                    add_obj.append(room_obj)
            self.all_detections.extend(add_obj)
        else:
            self.all_detections = room_objects

        self.logger.info(f'Full list: {self.all_detections}')

        if self.target_room_seq:
            next_room_in_path = self.target_room_seq[0]
            gap_to_cross = self.rg.current_room.get_common_gap(next_room_in_path)
            if not gap_to_cross:
                self.logger.error(f"Cannot find common gap between {self.rg.current_room!r} and {next_room_in_path!r}. Aborting.")
                self.target_room_seq = []
                self.state = States.SCAN
                return
            self.current_gap = gap_to_cross
        
        self.state = States.MOVE_TO_GAP

    def _process_move_to_gap(self):
        if self.drone.path is None or self.drone.path.is_empty:
            updated_gap = self._update_gap()
            self.current_gap = updated_gap
            p1, p2 = self.current_gap.find_approach_points(self.GAP_APPROACH_DIST)
            
            approach_point = None
            current_poly = self.rg.current_room.full_poly
            if current_poly and not current_poly.is_empty:
                drone_point = Point(self.drone.info_sens.position.x, self.drone.info_sens.position.y)
                p1_in = current_poly.contains(Point(p1))
                p2_in = current_poly.contains(Point(p2))

                if p1_in and not p2_in: approach_point = p1
                elif p2_in and not p1_in: approach_point = p2
                else: approach_point = p1 if drone_point.distance(Point(p1)) < drone_point.distance(Point(p2)) else p2
            
            if not approach_point:
                drone_pos = (self.drone.info_sens.position.x, self.drone.info_sens.position.y)
                approach_point = p1 if Utils.dist(p1, drone_pos) < Utils.dist(p2, drone_pos) else p2
            
            pathfinder = SafePolygonPlanner(current_poly)
            path_to_gap = pathfinder.find_path(
                start=(self.drone.info_sens.position.x, self.drone.info_sens.position.y),
                goal=approach_point
            )
            
            if not path_to_gap or path_to_gap.is_empty:
                self.logger.error("Failed to build path to gap approach point. Aborting.")
                self.state = States.SCAN
                return
            
            self.drone.path = path_to_gap
            self.logger.info(f"Moving to approach point {approach_point} for gap {self.current_gap.center}")

        if self.drone.at_end and self.drone.stable:
            self.state = States.ADJUST_AT_GAP

    def _process_adjust_at_gap(self):
        if self.drone.at_end:
            position = self.drone.info_sens.position
            updated_gap = self._update_gap()
            self.current_gap = updated_gap
            point1, point2 = updated_gap.find_approach_points(dist_from_center=self.GAP_HOLD_DIST)
            approach_p, _ = self._choose_approach_points(point1, point2)

            point3, point4 = updated_gap.find_approach_points(dist_from_center=self.GAP_APPROACH_DIST)
            _, fartherer_p = self._choose_approach_points(point3, point4)

            self.logger.info(f'Position x={round(position.x, 2)} y={round(position.y, 2)}. Approach x={round(approach_p[0], 2)} y={round(approach_p[1], 2)}')
            pos_error = self.GAP_POS_ERROR
            if position.x + pos_error > approach_p[0] > position.x - pos_error and position.y + pos_error > approach_p[1] > position.y - pos_error:
                self.drone.path = LineString([Point(position.x, position.y), Point(fartherer_p[0], fartherer_p[1])])
                self.state = States.CROSS_GAP
            else:
                self.drone.path = Point(approach_p[0], approach_p[1])

    def _process_cross_gap(self):
        if self.drone.at_end and self.drone.stable:
            next_room = None
            
            if self.target_room_seq:
                next_room = self.target_room_seq.pop(0)  # Берем следующую комнату из пути
            else:
                # Резервная логика, если последовательности нет
                next_room = self.rg.find_room_by_gap(self.current_gap, self.GAP_IN_RANGE, exclude_room=self.rg.current_room)
                if not next_room:
                    next_room = Room()
                    next_room.gaps.append(self.current_gap)
                    self._add_room_to_graph(next_room)

            self.rg.current_room = next_room
            
            if self.is_landing_run:
                # Проверить, достигли ли комнаты посадки
                landing_point = Point(0, 0)
                if next_room.full_poly and next_room.full_poly.contains(landing_point):
                    # Мы в финальной комнате - начать посадку
                    self._start_landing_sequence()
                elif self.target_room_seq:
                    # Продолжить путь к следующей комнате
                    next_next_room = self.target_room_seq[0]
                    next_gap = next_room.get_common_gap(next_next_room)
                    if next_gap:
                        self.current_gap = next_gap
                        self.state = States.MOVE_TO_GAP
                    else:
                        self.logger.error("Missing gap in path to home. Landing in place.")
                        self.state = States.LAND
                else:
                    self.logger.error("Path to home incomplete. Landing in place.")
                    self.state = States.LAND
            else:
                if self.target_room_seq:
                    self.state = States.MOVE_ROOM
                else:
                    self.state = States.SCAN

    def _process_move_land(self):
        if self.drone.at_end and self.drone.stable:
            if self.room_detections:
                for obj in self.room_detections.keys():
                    sum_x, sum_y = 0, 0
                    for distances in self.room_detections[obj]:
                        sum_x += distances.x
                        sum_y += distances.y
                length = len(self.room_detections[obj])
                x, y = round(sum_x / length, 2), round(sum_y / length, 2)
                obj.position = Point(x, y)
                
            self.drone.land_client.land(land_cb)
            self.mission_completed = True
            self.state = None

    def _process_land(self):
        if self.room_detections:
            for obj in self.room_detections.keys():
                sum_x, sum_y = 0, 0
                for distances in self.room_detections[obj]:
                    sum_x += distances.x
                    sum_y += distances.y
            length = len(self.room_detections[obj])
            x, y = round(sum_x / length, 2), round(sum_y / length, 2)
            obj.position = Point(x, y)
            self.detector.save_image(object=obj)
    
        self.drone.land_client.land(land_cb)
        self.mission_completed = True
        self.state = None

    def _add_room_to_graph(self, room_to_add: Room):
        if room_to_add not in self.rg.graph:
            self.rg.graph[room_to_add] = []
        
        for other_room in list(self.rg.graph.keys()):
            if room_to_add == other_room: continue
            if room_to_add.get_common_gap(other_room):
                if other_room not in self.rg.graph[room_to_add]: self.rg.graph[room_to_add].append(other_room)
                if room_to_add not in self.rg.graph[other_room]: self.rg.graph[other_room].append(other_room)

    def _handle_gaps(self, scaned_gaps: list[Gap]):
        current_room = self.rg.current_room
        
        for gap_local in scaned_gaps:
            gap_global = GlobalLocal.gap_to_global(gap_local, self.scan_position.x, self.scan_position.y, self.scan_yaw)
            is_new = all(not g.in_range(gap_global, self.GAP_INTERSECT_RADIUS) for g in current_room.gaps)
            if is_new:
                current_room.gaps.append(gap_global)
                if all([not gap_global.in_range(ag, self.GAP_IN_RANGE) for ag in self.rg.all_gaps]):
                    self.logger.warning(f"Adding gap to general list: x={round(gap_global.center[0], 2)}, y={round(gap_global.center[1], 2)}")
                    self.rg.all_gaps.append(gap_global)
                else:
                    self.logger.warning(f'NOT adding gap to general list! x={round(gap_global.center[0], 2)}, y={round(gap_global.center[1], 2)}')

    def _handle_polygon(self, scaned_polygon: Polygon) -> Polygon:
        rotation_angle = self.scan_yaw if self.drone.yaw_system.lower() == 'enu' else 90.0 - self.scan_yaw
        
        global_polygon = rotate(scaned_polygon, rotation_angle, origin=(0, 0))
        global_polygon = translate(global_polygon, xoff=self.scan_position.x, yoff=self.scan_position.y)

        room = self.rg.current_room
        if room.cur_poly: room.prev_poly = room.cur_poly
        room.cur_poly = global_polygon

        poly_area = global_polygon.area
        self.logger.error(f'Polygon area: {poly_area}')
        
        if room.full_poly:
            combined = unary_union([room.full_poly, global_polygon])
            room.full_poly = combined.buffer(0)
        else:
            room.full_poly = global_polygon

        if not self.rg.map:
            self.rg.map = room.full_poly
        else:
            self.rg.map = unary_union([self.rg.map, room.full_poly])

        return global_polygon

    def _handle_path(self, path: LineString) -> LineString:
        if path.is_empty: 
            return LineString()
        global_path = GlobalLocal.path_to_global(
            path=path, 
            origin_x=self.scan_position.x, 
            origin_y=self.scan_position.y,
            yaw_deg=self.scan_yaw,
            system=self.drone.yaw_system
        )
        room = self.rg.current_room
        oriented = Utils.define_begin_by_old_path(global_path, room.path) if room.path else Utils.define_begin_by_drone(self.drone, global_path)
        if oriented.is_empty: 
            return LineString()
        start_point = oriented.coords[0]
        combined = Utils.combine_paths(self.drone.build_path_to_point(start_point), oriented)

        return self._truncate_path(combined)

    def _truncate_path(self, path: LineString) -> LineString:
        room = self.rg.current_room
        if not room.prev_poly: return path
        
        res_coords = [c for c in path.coords if not room.prev_poly.intersects(Point(c))]
        return LineString(res_coords) if len(res_coords) >= 2 else LineString()

    def _find_next_unexplored_gap(self, target_gap: Gap = None) -> Tuple[List[Room], Optional[Gap], Optional[Room]]:
        current_room = self.rg.current_room

        if target_gap is None:
            unexplored_gaps = [
                g for g in current_room.gaps 
                if self.rg.find_room_by_gap(g, self.GAP_IN_RANGE, exclude_room=current_room) is None
            ]
        else:
            unexplored_gaps = [target_gap]
        
        if unexplored_gaps and current_room.full_poly:
            planner = SafePolygonPlanner(current_room.full_poly)
            gap_paths = []
            for g in unexplored_gaps:
                path = planner.find_path(start=(self.scan_position.x, self.scan_position.y), goal=g.center)
                if path and not path.is_empty:
                    gap_paths.append((g, path.length))
            
            if gap_paths:
                best_gap, _ = min(gap_paths, key=lambda item: item[1])
                return [], best_gap, current_room

        queue = deque([(current_room, [])]) 
        visited_rooms = {current_room}
        while queue:
            room, path = queue.popleft()
            
            if target_gap is None:
                unexplored_gaps_in_room = [
                    g for g in room.gaps 
                    if self.rg.find_room_by_gap(g, self.GAP_IN_RANGE, exclude_room=room) is None
                ]
            else:
                unexplored_gaps = [target_gap]

            if unexplored_gaps_in_room and room != current_room:
                return path, unexplored_gaps_in_room[0], room

            for neighbor in self.rg.graph.get(room, []):
                if neighbor not in visited_rooms:
                    visited_rooms.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        return [], None, None

    def _start_landing_sequence(self):
        self.is_landing_run = True
        landing_point = Point(0, 0)
        
        # Найти комнату с точкой посадки
        landing_room = None
        for room in self.rg.graph.keys():
            if room.full_poly and room.full_poly.contains(landing_point):
                landing_room = room
                break

        if landing_room is None:
            self.logger.error("Landing point (0,0) is outside of any known room. Landing in place.")
            self.state = States.LAND
            return

        # Если уже в комнате посадки
        if self.rg.current_room == landing_room:
            self.logger.info("In landing room. Planning final approach.")
            planner = SafePolygonPlanner(self.rg.current_room.full_poly)
            final_path = planner.find_path(
                start=(self.drone.info_sens.position.x, self.drone.info_sens.position.y), 
                goal=(0, 0)
            )
            if final_path and not final_path.is_empty:
                self.drone.path = final_path
                self.state = States.MOVE_LAND
            else:
                self.state = States.LAND
            return

        # Найти путь через граф комнат
        room_path = self.rg.find_path_between_rooms(self.rg.current_room, landing_room)
        
        if not room_path:
            self.logger.error("No path to landing room found. Landing in place.")
            self.state = States.LAND
            return

        # Взять первую комнату в пути и найти общий гэп
        next_room = room_path[0]
        common_gap = self.rg.current_room.get_common_gap(next_room)
        
        if not common_gap:
            self.logger.error(f"No common gap between current room and next room in path.")
            self.state = States.LAND
            return

        self.logger.info(f"Path to home: {len(room_path)} rooms via gap at {common_gap.center}")
        self.target_room_seq = room_path  # Весь путь до комнаты посадки
        self.current_gap = common_gap
        self.state = States.MOVE_ROOM

    def _choose_approach_points(self, point1: tuple, point2: tuple
        ) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Selects which side of the gap is accessible from current room.

        - If polygon exists, picks the approach point that lies inside.
        - Otherwise defaults to (point1, point2).

        Args:
            point1, point2 (tuple): Candidate entry points.

        Returns:
            tuple: (approach_point, farther_point)
        """
        current_room = self.rg.current_room
        if current_room.cur_poly:
            p1_inside = current_room.cur_poly.contains(Point(point1))
            p2_inside = current_room.cur_poly.contains(Point(point2))

            if p1_inside and not p2_inside:
                return point1, point2
            elif p2_inside and not p1_inside:
                return point2, point1

        return point1, point2
    
    def _update_gap(self) -> Gap:
        gap = self.current_gap
        position = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()
        _, _, fresh_gaps, _, _ = self.drone.lidar.get_room_data()
        updated_gap = gap 
        for g in fresh_gaps:
            global_gap = GlobalLocal.gap_to_global(g, position.x, position.y, yaw)
            if global_gap.in_range(other=gap, radius=1): 
                updated_gap = global_gap
                break
        return updated_gap
    
    def _calculate_offset(self, pts, img_width, img_height, height_m=2.0) -> tuple[float, float]:
        img_cx, img_cy = img_width / 2.0, img_height / 2.0
        qr_cx = np.mean(pts[:, 0])
        qr_cy = np.mean(pts[:, 1])

        offset_x_px = qr_cx - img_cx
        offset_y_px = qr_cy - img_cy

        angle_x = (offset_x_px / (img_width / 2.0)) * math.radians(self.drone.camera_down.hfov / 2.0)
        angle_y = (offset_y_px / (img_height / 2.0)) * math.radians(self.drone.camera_down.vfov / 2.0)

        local_forward = math.tan(angle_y) * height_m
        local_right = math.tan(angle_x) * height_m

        return (local_forward, local_right)
    
    def _offset_path(self, offset: tuple[float, float]) -> Point:
        pos = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()

        global_offset_x, global_offset_y = GlobalLocal.to_global_offset(
            local_forward=offset[0],
            local_right=offset[1],
            yaw_deg=yaw
        )

        target_x = pos.x + global_offset_x
        target_y = pos.y + global_offset_y

        return Point(target_x, target_y)
    
    
class Utils:
    @staticmethod
    def combine_paths(path1: Optional[LineString], path2: Optional[LineString]) -> LineString:
        if not path1 or path1.is_empty: return path2 if path2 else LineString()
        if not path2 or path2.is_empty: return path1
        return LineString(list(path1.coords) + list(path2.coords))

    @staticmethod
    def define_begin_by_drone(drone: Drone, path: LineString) -> LineString:
        if path.is_empty or len(path.coords) < 2: return path
        pos = drone.info_sens.position
        start_dist = math.hypot(path.coords[0][0] - pos.x, path.coords[0][1] - pos.y)
        end_dist = math.hypot(path.coords[-1][0] - pos.x, path.coords[-1][1] - pos.y)
        return LineString(list(reversed(path.coords))) if end_dist < start_dist else path

    @staticmethod
    def define_begin_by_old_path(path: LineString, old_path: Optional[LineString]) -> LineString:
        if path.is_empty or len(path.coords) < 2: return path
        if not old_path or old_path.is_empty: return path
        prev_end = old_path.coords[-1]
        start_dist = math.hypot(path.coords[0][0] - prev_end[0], path.coords[0][1] - prev_end[1])
        end_dist = math.hypot(path.coords[-1][0] - prev_end[0], path.coords[-1][1] - prev_end[1])
        return LineString(list(reversed(path.coords))) if end_dist < start_dist else path

    @staticmethod
    def dist(p1: tuple, p2: tuple) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
    
    @staticmethod
    def dist_p(p1: Point, p2: Point) -> float:
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    
def land_cb(res):
    print('hura!')