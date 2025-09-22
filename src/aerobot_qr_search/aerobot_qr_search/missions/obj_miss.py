from   enum import Enum
import math
from   typing import override, Optional, Tuple, List
from   time import time
from   collections import defaultdict, deque
from   uuid import uuid4

from   shapely.geometry import LineString, Point, Polygon, MultiPolygon
from   shapely.affinity import translate, rotate
from   shapely.ops import unary_union

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.mavros_lidar import Gap
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.pathfinder import SafePolygonPlanner
from   aerobot_qr_search.detector import YOLOShapeDetector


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
        self.pois = [] # points of interest (when lidar max range is reached, but room is longer)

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
    CALIBRATION = 'calibration'
    SCAN = 'scan'
    SEARCH = 'search'
    MOVE_ROOM = 'move_new_room'
    MOVE_TO_GAP = 'move_to_gap'
    ADJUST_AT_GAP = 'adjust_at_gap'
    CROSS_GAP = 'cross_gap'
    MOVE_TO_POI = 'move_to_poi'
    MOVE_LAND = 'move_land'
    LAND = 'land'


class ObjMiss(Mission):
    FLIGHT_HEIGHT = 2
    BOUF_DIST_FROM_WALL = 1.35
    BOUF_STEP = 1
    GAP_INTERSECT_RADIUS = 1.5
    GAP_APPROACH_DIST = 2.09
    POI_MERGE_DISTANCE = 1
    GAP_IN_RANGE = 1.5
    POLY_AREA_LIMIT = 7 # meters square

    def __init__(self, drone: Drone):
        super().__init__(name="ObjMiss Mission :3", drone=drone)
        self.state: Optional[States] = None

        self.scan_position = None
        self.scan_yaw = None

        self.rg = RoomGraph()

        self.target_room_seq: list[Room] = []
        self.current_gap: Optional[Gap] = None

        self.is_landing_run = False

        self.mission_completed = False

        self.detector = YOLOShapeDetector(logger=self.logger)

        self._obj_detection_timer = self.drone.node.create_timer(0.5, self._process_obj_detection)
        self._state_timer = time()

    @override
    def on_mission_start(self):
        self.logger.warning('ObjMiss started!')
        self.drone.safe_speed = True
        self.drone.camera_down.enhance_search = True
        self.state = States.TAKEOFF
        self.drone.height = self.FLIGHT_HEIGHT

    @override
    def on_mission_end(self):
        self.mission_completed = True
        self.logger.warning('ObjMiss ended!')

    @override
    def on_setpoint_callback(self):
        if self.mission_completed:
            return
        self.drone.update_navigation()
        match self.state:
            case States.TAKEOFF: self._process_takeoff()
            case States.CALIBRATION: self._process_calibration()
            case States.SCAN: self._process_scan()
            case States.SEARCH: self._process_search()
            case States.MOVE_ROOM: self._process_move_new_room()
            case States.MOVE_TO_GAP: self._process_move_to_gap()
            case States.ADJUST_AT_GAP: self._process_adjust_at_gap()
            case States.CROSS_GAP: self._process_cross_gap()
            case States.MOVE_TO_POI: self._process_move_to_poi()
            case States.MOVE_LAND: self._process_move_land()
            case States.LAND: self._process_land()

        if time() - self._state_timer > 1:
            pos = self.drone.info_sens.position
            self.logger.info(f'Current state: {self.state}. Position: ({round(pos.x, 2)}, {round(pos.y, 2)}, {round(pos.z, 2)})')
            self._state_timer = time()

    
    def _process_obj_detection(self):
        image = self.drone.camera_down.get_cv_image()
        # if image is None:
        #     return
        
        # position = self.drone.info_sens.position
        # roll, pitch = self.drone.info_sens.roll, self.drone.info_sens.pitch
        # self.detector.hfov = self.drone.camera_down.hfov
        # self.detector.vfov = self.drone.camera_down.vfov
        # if self.detector.process_image(
        #     cv_image=image, drone_position=(position.x, position.y, position.z),
        #     drone_roll=roll, drone_pitch=pitch,
        #     altitude=position.z
        # ): self.logger.warning(f'Object detected!')

    def _process_takeoff(self):
        if self.drone.at_height and self.drone.stable:
            # self.state = States.SCAN
            self.drone.path = Point(1.5, 0)
            self.state = States.CALIBRATION

    def _process_calibration(self):
        if self.drone.rotated and self.drone.at_end:
            self.state = States.SCAN
            return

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

        r, a, gaps, raw_poly, path, poi = self.drone.lidar.get_room_data(
            distance_from_wall=self.BOUF_DIST_FROM_WALL, b_step=self.BOUF_STEP
        )

        poly = self._handle_polygon(raw_poly)
        self._handle_gaps(gaps)
        path = self._handle_path(path)
        self._handle_pois(poi)

        if poly.area < self.POLY_AREA_LIMIT:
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

        if self.rg.current_room.pois and self.rg.current_room.full_poly:
            pos = self.drone.info_sens.position
            pos_xy = (pos.x, pos.y)
            sorted_pois = sorted(self.rg.current_room.pois, key=lambda p: Utils.dist(pos_xy, p))
            safe_poly = self.rg.current_room.full_poly.buffer(-0.5)

            for poi_coords in sorted_pois:
                poi_point = Point(poi_coords)
                
                if not safe_poly.is_empty and safe_poly.contains(poi_point):
                    self.logger.info(f"POI {poi_coords} is inside safe zone, removing.")
                    self.rg.current_room.pois.remove(poi_coords)
                    continue

                self.logger.info(f"Found valid POI to investigate: {poi_coords}")
                path_to_poi = SafePolygonPlanner(self.rg.current_room.full_poly).find_path(
                    start=pos_xy, goal=poi_coords
                )

                if path_to_poi and not path_to_poi.is_empty:
                    final_dist = max(0, path_to_poi.length - 1.0)
                    truncated_point = path_to_poi.interpolate(final_dist)
                    path_coords = list(path_to_poi.coords)
                    truncated_path = LineString(path_coords[:-1] + [truncated_point.coords[0]])
                    
                    self.drone.path = truncated_path
                    self.state = States.MOVE_TO_POI
                    self.rg.current_room.pois.remove(poi_coords)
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
        if self.drone.at_end and self.drone.stable:
            self.state = States.SCAN

    def _process_move_new_room(self):
        if self.target_room_seq:
            next_room_in_path = self.target_room_seq[0]
            gap_to_cross = self.rg.current_room.get_common_gap(next_room_in_path)
            if not gap_to_cross:
                self.logger.error(f"Cannot find common gap between {self.rg.current_room!r} and {next_room_in_path!r}. Aborting.")
                self.target_room_seq = []
                self.state = States.SCAN
                return
            self.current_gap = gap_to_cross
        
        self.drone.path = None
        self.state = States.MOVE_TO_GAP

    def _process_move_to_gap(self):
        if self.drone.path is None or self.drone.path.is_empty:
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
            self.drone.path = None

    def _process_adjust_at_gap(self):
        self.scan_position = self.drone.info_sens.position
        self.scan_yaw = self.drone.info_sens.get_yaw()
        _, _, gaps, _, _, _ = self.drone.lidar.get_room_data()

        updated_gap = None
        for scanned_gap in gaps:
            global_gap = GlobalLocal.gap_to_global(scanned_gap, self.scan_position.x, self.scan_position.y, self.scan_yaw)
            if self.current_gap and global_gap.in_range(self.current_gap, radius=1.0):
                updated_gap = global_gap
                break
        
        if updated_gap: self.current_gap = updated_gap
        
        p1, p2 = self.current_gap.find_approach_points(self.GAP_APPROACH_DIST)
        drone_pos = (self.drone.info_sens.position.x, self.drone.info_sens.position.y)
        crossing_point = p2 if Utils.dist(p1, drone_pos) < Utils.dist(p2, drone_pos) else p1
        
        self.drone.path = LineString([Point(drone_pos), Point(crossing_point)])
        self.state = States.CROSS_GAP

    def _process_cross_gap(self):
        if self.drone.at_end and self.drone.stable:
            next_room = None
            if self.target_room_seq:
                next_room = self.target_room_seq.pop(0)
            else:
                next_room = self.rg.find_room_by_gap(self.current_gap, self.GAP_IN_RANGE, exclude_room=self.rg.current_room)
                if not next_room:
                    next_room = Room()
                    next_room.gaps.append(self.current_gap)
                    self._add_room_to_graph(next_room)

            self.rg.current_room = next_room
            if self.is_landing_run:
                self._start_landing_sequence()
                if self.state in [States.MOVE_LAND, States.LAND]:
                    return
            else:
                if self.target_room_seq:
                    self.state = States.MOVE_ROOM
                else:
                    self.state = States.SCAN
            
            self.drone.path = None

    def _process_move_to_poi(self):
        if self.drone.at_end and self.drone.stable:
            self.logger.info("Arrived at Point of Interest. Rescanning.")
            self.state = States.SCAN

    def _process_move_land(self):
        if self.drone.at_end and self.drone.stable:
            self.drone.height = 0.1
            self.state = States.LAND

    def _process_land(self):
        if self.drone.at_height:
            self.drone.land_client.land()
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

    def _handle_pois(self, local_pois: List[Tuple[float, float]]):
        current_room = self.rg.current_room
        for poi in local_pois:
            global_poi = GlobalLocal.to_global(
                poi[0], poi[1], 
                self.scan_position.x, self.scan_position.y, self.scan_yaw
            )
            
            is_new_poi = True
            for existing_poi in current_room.pois:
                dist = math.hypot(global_poi[0] - existing_poi[0], global_poi[1] - existing_poi[1])
                if dist < self.POI_MERGE_DISTANCE:
                    is_new_poi = False
                    break
            
            if is_new_poi:
                current_room.pois.append(global_poi)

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
        
        # Find the room containing the landing point.
        landing_room = None
        for room in self.rg.graph.keys():
            if room.full_poly and room.full_poly.contains(landing_point):
                landing_room = room
                break

        # Check if a landing point was found
        if landing_room is None:
            self.logger.error("Landing point (0,0) is outside of any known room. Landing in place.")
            self.state = States.LAND
            return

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
                self.logger.error("Failed to plan final path to landing point (0,0). Landing in place now!")
                self.state = States.LAND
        else:
            self.logger.info(f"Traveling to landing room {landing_room.id[:8]}.")
            target_room = self.rg.find_room_by_point(point=Point(0, 0))
            target_gap = None
            min_dist = 1000
            pos = self.drone.info_sens.position
            for gap in target_room.gaps:
                dist = math.hypot(gap.center[0] - pos.x, gap.center[1] - pos.y)
                if dist < min_dist:
                    min_dist = dist
                    target_gap = gap

            path_to_target, target_gap, target_room = self._find_next_unexplored_gap(target_gap=target_gap)
            self.logger.info(f"Next target is a gap in room {target_room!r} at {target_gap.center}")
            self.target_room_seq = path_to_target
            self.current_gap = target_gap
            self.state = States.MOVE_ROOM

    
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

    