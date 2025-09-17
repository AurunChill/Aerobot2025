from   enum import Enum
import math
from   typing import override, Optional, Tuple, List
from   time import time
from   collections import defaultdict, deque
from   uuid import uuid4

from   shapely.geometry import LineString, Point, Polygon, MultiPolygon
from   shapely.ops import unary_union
from   shapely.affinity import translate, rotate

from   aerobot_qr_search.drone import Drone
from   aerobot_qr_search.mavros_lidar import Gap
from   aerobot_qr_search.missions.missions import Mission
from   aerobot_qr_search.global_local import GlobalLocal
from   aerobot_qr_search.pathfinder import SafePolygonPlanner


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
    def __init__(self):
        self.graph = defaultdict(list)
        self.current_room: Optional[Room] = None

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
    MOVE_NEW_ROOM = 'move_new_room'
    MOVE_TO_GAP = 'move_to_gap'
    ADJUST_AT_GAP = 'adjust_at_gap'
    CROSS_GAP = 'cross_gap'
    MOVE_LAND = 'move_land'
    LAND = 'land'


class ObjMiss(Mission):
    FLIGHT_HEIGHT = 2
    BOUF_DIST_FROM_WALL = 1.1
    BOUF_STEP = 1.0
    GAP_INTERSECT_RADIUS = 1.5
    GAP_APPROACH_DIST = 1.2

    def __init__(self, drone: Drone):
        super().__init__(name="ObjMiss Mission :3", drone=drone)
        self.state: Optional[States] = None
        self.scan_position = None
        self.scan_yaw = None
        self.map: Optional[Polygon | MultiPolygon] = None
        self.rg = RoomGraph()
        self.target_room_seq: list[Room] = []
        self.current_gap: Optional[Gap] = None
        self.mission_completed = False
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
            case States.SCAN: self._process_scan()
            case States.SEARCH: self._process_search()
            case States.MOVE_NEW_ROOM: self._process_move_new_room()
            case States.MOVE_TO_GAP: self._process_move_to_gap()
            case States.ADJUST_AT_GAP: self._process_adjust_at_gap()
            case States.CROSS_GAP: self._process_cross_gap()
            case States.MOVE_LAND: self._process_move_land()
            case States.LAND: self._process_land()
        if time() - self._state_timer > 1.5:
            self.logger.info(f'Current state: {self.state}')
            self._state_timer = time()

    def _process_takeoff(self):
        if self.drone.at_height and self.drone.stable:
            self.state = States.SCAN

    def _process_scan(self):
        position = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()
        self.scan_position = position
        self.scan_yaw = yaw

        if self.rg.current_room is None:
            self.logger.info('Setting up initial room')
            self.rg.current_room = Room()
            self._add_room_to_graph(self.rg.current_room)

        r, a, gaps, raw_poly, _ = self.drone.lidar.get_room_data(
            distance_from_wall=self.BOUF_DIST_FROM_WALL, b_step=self.BOUF_STEP
        )

        valid_exploration_poly = self._handle_polygon(raw_poly)
        self._handle_gaps(gaps)
        
        new_path = self.drone.lidar.boustrophedon_path(
            valid_exploration_poly, self.BOUF_STEP,
            safety_margin=self.BOUF_DIST_FROM_WALL,
            corridor_margin=self.BOUF_DIST_FROM_WALL
        )
        path = self._handle_path(new_path)
        
        if self.drone.visualizer:
            self.drone.visualizer.update_lidar(r, a, self.rg.current_room.gaps, self.rg.current_room.full_poly, path)

        if not path.is_empty:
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
            self.logger.info("Exploration complete. No unexplored gaps found. Landing.")
            pathfinder = SafePolygonPlanner(self.map)
            path_to_land = pathfinder.find_path(start=(position.x, position.y), goal=(0, 0))
            self.drone.path = path_to_land
            self.state = States.MOVE_LAND
            return
        
        self.logger.info(f"Next target is a gap in room {target_room!r} at {target_gap.center}")
        self.target_room_seq = path_to_target
        self.current_gap = target_gap
        self.state = States.MOVE_NEW_ROOM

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
        _, _, gaps, _, _ = self.drone.lidar.get_room_data()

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
            if self.target_room_seq:
                self.rg.current_room = self.target_room_seq.pop(0)
                self.state = States.MOVE_NEW_ROOM
            else:
                new_room = Room()
                new_room.gaps.append(self.current_gap)
                self._add_room_to_graph(new_room)
                self.rg.current_room = new_room
                self.state = States.SCAN
            self.drone.path = None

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

    def _handle_polygon(self, scaned_polygon: Polygon) -> Polygon:
        global_polygon = GlobalLocal.poly_to_global(scaned_polygon, self.scan_position.x, self.scan_position.y, self.scan_yaw, self.drone.yaw_system)
        room = self.rg.current_room
        if room.cur_poly: room.prev_poly = room.cur_poly
        room.cur_poly = global_polygon

        area_to_add = global_polygon
        if room.full_poly and not room.full_poly.is_empty:
            newly_discovered_area = global_polygon.difference(room.full_poly)
            if not newly_discovered_area.is_empty and newly_discovered_area.is_valid:
                polygons_to_check = list(newly_discovered_area.geoms) if isinstance(newly_discovered_area, MultiPolygon) else [newly_discovered_area]
                if polygons_to_check:
                    drone_point = Point(self.drone.info_sens.position.x, self.drone.info_sens.position.y)
                    area_to_add = min(polygons_to_check, key=lambda p: drone_point.distance(p))
        
        room.full_poly = unary_union([room.full_poly, area_to_add]) if room.full_poly else area_to_add
        self.map = unary_union([self.map, room.full_poly]) if self.map else room.full_poly
        return area_to_add

    def _handle_path(self, path: LineString) -> LineString:
        if path.is_empty: return LineString()
        room = self.rg.current_room
        oriented = Utils.define_begin_by_old_path(path, room.path) if room.path else Utils.define_begin_by_drone(self.drone, path)
        if oriented.is_empty: return LineString()
        
        start_point = oriented.coords[0]
        combined = Utils.combine_paths(self.drone.build_path_to_point(start_point), oriented)
        return self._truncate_path(combined)

    def _truncate_path(self, path: LineString) -> LineString:
        room = self.rg.current_room
        if not room.prev_poly: return path
        
        res_coords = [c for c in path.coords if not room.prev_poly.intersects(Point(c))]
        return LineString(res_coords) if len(res_coords) >= 2 else LineString()

    def _find_next_unexplored_gap(self) -> Tuple[List[Room], Optional[Gap], Optional[Room]]:
        current_room = self.rg.current_room
        
        unexplored_gaps = [g for g in current_room.gaps if self.rg.find_room_by_gap(g, 0.6, exclude_room=current_room) is None]
        if unexplored_gaps and current_room.full_poly:
            planner = SafePolygonPlanner(current_room.full_poly)
            best_gap = min(unexplored_gaps, key=lambda g: planner.find_path(start=(self.scan_position.x, self.scan_position.y), goal=g.center).length if planner.find_path(start=(self.scan_position.x, self.scan_position.y), goal=g.center) else float('inf'))
            if best_gap:
                return [], best_gap, current_room

        queue = deque([(current_room, [])]) 
        visited = {current_room}
        while queue:
            room, path = queue.popleft()
            
            unexplored_gaps_in_room = [g for g in room.gaps if self.rg.find_room_by_gap(g, 0.6, exclude_room=room) is None]
            if unexplored_gaps_in_room and room != current_room:
                return path, unexplored_gaps_in_room[0], room

            for neighbor in self.rg.graph.get(room, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        return [], None, None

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