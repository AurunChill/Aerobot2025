from   enum import Enum
import math
from   typing import override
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
        path: LineString = None, polygon: Polygon | MultiPolygon = None, gaps: list[Gap] = None
    ):
        self.id = str(uuid4())
        self.checked = False

        self.path = path

        self.gaps: list[Gap] = gaps

        self.cur_poly: Polygon = polygon
        self.prev_poly: Polygon = None
        self.full_poly: Polygon | MultiPolygon= polygon

    def get_common_gap(self, other: 'Room') -> Gap:
        for gp1 in self.gaps:
            for gp2 in other.gaps:
                if gp1.in_range(other=gp2, radius=0.5):
                    return gp1
        return None
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other: 'Room'):
        if not isinstance(other, Room):
            return False
        return self.id == other.id
    
    def __repr__(self):
        return f"Room(id='{self.id[:8]}...')"
    

class RoomGraph:
    def __init__(self):
        self.graph = defaultdict(list)
        self.current_room = None

    def add_room(self, room: Room):
        if room in self.graph:
            return
        
        neighbours = self.get_neighbours(new_room=room)
        for neighbour in neighbours:
            self.graph[neighbour].append(room)
        
        self.graph[room] = neighbours

    def get_neighbours(self, room: Room) -> list[Room]:
        all_existing_rooms = self.graph.keys()
        neighbours = []
        for existing_room in all_existing_rooms:
            if room == existing_room:
                continue

            is_neighbour = False
            for new_room_gap in room.gaps:
                for existing_room_gap in existing_room.gaps:
                    if new_room_gap.in_range(other=existing_room_gap, radius=0.5):
                        neighbours.append(existing_room)
                        is_neighbour = True
                        break
                if is_neighbour:
                    break 
        return neighbours

    def get_next(self) -> list[Room]:
        if not self.current_room:
            return []

        queue = deque([[self.current_room]])
        visited = {self.current_room}

        while queue:
            path = queue.popleft()
            last_room_in_path = path[-1]

            for neighbour in self.graph.get(last_room_in_path, []):
                if neighbour not in visited:
                    new_path = path + [neighbour]
                    
                    if not neighbour.checked:
                        return new_path[1:]
                    
                    visited.add(neighbour)
                    queue.append(new_path)
        return []

    def __str__(self) -> str:
        if not self.graph:
            return "RoomGraph is empty."
        
        output_lines = ["RoomGraph Connections:"]
        for room, neighbours in self.graph.items():
            room_short_id = room.id.split('-')[0]
            output_lines.append(f"  - Room [{room_short_id}] connects to:")
            
            if not neighbours:
                output_lines.append("    -> (None)")
            else:
                for neighbour in neighbours:
                    neighbour_short_id = neighbour.id.split('-')[0]
                    output_lines.append(f"    -> Room [{neighbour_short_id}]")
        return "\n".join(output_lines)


class States(Enum):
    TAKEOFF = 'takeoff'
    SCAN = 'scan'
    SEARCH = 'search'
    MOVE_NEW_ROOM = 'move_new_room'
    MOVE_LAND = 'move_land'
    LAND = 'land'


class ObjMiss(Mission):
    FLIGHT_HEIGHT = 2

    BOUF_DIST_FROM_WALL = 1.1
    BOUF_STEP = 0.8

    GAP_INTERSECT_RADIUS = 1.5
    GAP_APPROACH_DIST = 1

    def __init__(self, drone: Drone):
        super().__init__(name="ObjMiss Mission :3", drone=drone)
        self.state = None

        self.scan_position = None
        self.scan_yaw = None

        self.map: Polygon | MultiPolygon = None
        self.rg = RoomGraph()

        self.mission_completed = False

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
            case States.TAKEOFF:
                self._process_takeoff()
            case States.SCAN:
                self._process_scan()
            case States.SEARCH:
                self._process_search()
            case States.MOVE_NEW_ROOM:
                self._process_move_new_room()
            case States.MOVE_LAND:
                self._process_move_land()
            case States.LAND:
                self._process_land()

    def _process_takeoff(self):
        self.logger.info(f'Height: {self.drone.info_sens.position.z}/{self.drone.height}')
        if self.drone.at_height and self.drone.stable:
            self.state = States.SCAN

    def _process_scan(self):
        position = self.drone.info_sens.position
        yaw = self.drone.info_sens.get_yaw()

        self.scan_position = position
        self.scan_yaw = yaw

        _, _, gaps, poly, path = self.drone.lidar.get_room_data(
            distance_from_wall=self.BOUF_DIST_FROM_WALL,
            b_step=self.BOUF_STEP
        )

        if not self.rg.current_room:
            self.rg.current_room = Room()

        gaps = self._handle_gaps(gaps)
        poly = self._handle_polygon(poly)
        path = self._handle_path(path)

        if not path.is_empty:
            self.drone.path = path
            self.state = States.SEARCH
            return
        
        self.rg.add_room(self.rg.current_room)
    
        next_seq: list[Room] = self.rg.get_next()
        pathfinder = SafePolygonPlanner(self.map)
        target = next_seq[-1]

        if len(next_seq) == 0:
            path = pathfinder.find_path(
                start=Point(position.x, position.y),
                goal=Point(0, 0)
            )
            self.drone.path = path
            self.state = States.MOVE_LAND
            return
        elif len(next_seq) == 1:
            gap = self.rg.current_room.get_common_gap(target)
        else:
            parent = next_seq[-2]
            gap = parent.get_common_gap(target)
        pp1, pp2 = gap.find_approach_points(self.GAP_APPROACH_DIST)
        target_point = pp1 if target.full_poly.contains(pp1) else pp2
        path = pathfinder.find_path(
            start=Point(position.x, position.y),
            goal=Point(target_point[0], target_point[1])
        )
        
        self.drone.path = path
        self.state = States.MOVE_NEW_ROOM

    def _process_search(self):
        if self.drone.at_end and self.drone.stable:
            self.state = States.SCAN

    def _process_move_new_room(self):
        if self.drone.at_end and self.drone.stable:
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

    def _handle_gaps(self, scaned_gaps: list[Gap]) -> bool:
        gaps = []
        room = self.rg.current_room

        for gap in scaned_gaps:
            gaps.append(GlobalLocal.gap_to_global(
                gap, self.scan_position.x, self.scan_position.y, self.scan_yaw
            ))

        new_gaps_found = False
        for gap in gaps:
            if self._is_new_gap(gap):
                self.logger.info(f"New gap detected: {str(gap)}")
                room.gaps.append(gap)
                new_gaps_found = True

        return new_gaps_found

    def _is_new_gap(self, gap: Gap) -> bool:
        room = self.rg.current_room
        for existing_gap in room.gaps:
            if gap.in_range(other=existing_gap, radius=self.GAP_INTERSECT_RADIUS):
                return False

        return True
    
    def _handle_polygon(self, scaned_polygon: Polygon):
        rotation_angle = self.scan_yaw if self.drone.yaw_system.lower() == 'enu' else 90.0 - self.scan_yaw
        
        global_polygon = rotate(scaned_polygon, rotation_angle, origin=(0, 0), use_radians=False)
        global_polygon = translate(global_polygon, xoff=self.scan_position.x, yoff=self.scan_position.y)

        room = self.rg.current_room
        if room.cur_poly:
            room.prev_poly, room.cur_poly = room.cur_poly, global_polygon
        else:
            room.cur_poly = global_polygon

        if room.full_poly is None:
            room.full_poly = global_polygon
        else:
            room.full_poly = unary_union([room.full_poly, global_polygon])

        if self.map is None:
            self.map = global_polygon
        else:
            self.map = unary_union([self.map, global_polygon])

    def _handle_path(self, scaned_path: LineString) -> LineString:
        global_path = GlobalLocal.path_to_global(
            path=scaned_path, yaw_deg=self.scan_yaw,
            origin_x=self.scan_position.x, origin_y=self.scan_position.y
        )
        
        room = self.rg.current_room
        if not room.path:
            global_path = Utils.define_begin_by_drone(self.drone, global_path)
        else:
            global_path = Utils.define_begin_by_old_path(global_path, self.room_path)

        gpx, gpy = global_path.coords[0][0], global_path.coords[0][1]
        global_path = Utils.combine_paths(
            self.drone.build_path_to_point((gpx, gpy)), global_path
        )
        
        if not room.path:
            return global_path
        return self._truncate_path(global_path)

    def _truncate_path(self, path: LineString) -> LineString:
        room = self.rg.current_room
        if not room.prev_poly:
            return path

        res_coords = []
        for coord in path.coords:
            if not room.prev_poly.intersects(Point(coord)):
                res_coords.append(coord)

        return LineString(res_coords)
    

class Utils:
    """
    Utility functions for geometry, path processing, and gap handling.
    """

    @staticmethod
    def combine_paths(path1: LineString, path2: LineString) -> LineString:
        """
        Concatenates two paths into one continuous LineString.

        Args:
            path1 (LineString): First path.
            path2 (LineString): Second path.

        Returns:
            LineString: Combined path.
        """
        if path1.is_empty:
            return path2
        elif path2.is_empty:
            return path1
        p1, p2 = list(path1.coords), list(path2.coords)
        return LineString(p1 + p2)

    @staticmethod
    def define_begin_by_drone(drone: Drone, path: LineString) -> LineString:
        """
        Ensures path starts from the end closest to the drone’s current position.

        Args:
            drone (Drone): Drone object with position sensor.
            path (LineString): Candidate path.

        Returns:
            LineString: Correctly oriented path.
        """
        current_pos = drone.info_sens.position
        start_point = path.coords[0]
        end_point = path.coords[-1]

        # Calculate distances from current position to both ends
        start_dist = math.sqrt(
            (start_point[0] - current_pos.x)**2 +
            (start_point[1] - current_pos.y)**2
        )
        end_dist = math.sqrt(
            (end_point[0] - current_pos.x)**2 +
            (end_point[1] - current_pos.y)**2
        )

        if end_dist < start_dist:
            return path.reverse()
        return path

    @staticmethod
    def define_begin_by_old_path(path: LineString, old_path: LineString) -> LineString:
        """
        Aligns a new path with the direction of a previously scanned path.

        Args:
            path (LineString): New path.
            old_path (LineString): Previous path for continuity.

        Returns:
            LineString: Correctly oriented path.
        """
        if path.is_empty or len(path.coords) < 2:
            return path
    
        start_point = path.coords[0]
        end_point = path.coords[-1]
        prev_end = old_path.coords[-1]

        start_to_prev = math.sqrt(
            (start_point[0] - prev_end[0])**2 +
            (start_point[1] - prev_end[1])**2
        )
        end_to_prev = math.sqrt(
            (end_point[0] - prev_end[0])**2 +
            (end_point[1] - prev_end[1])**2
        )

        if end_to_prev < start_to_prev:
            return path.reverse()
        return path

    @staticmethod
    def dist(p1: tuple, p2: tuple) -> float:
        """Computes Euclidean distance between two points."""
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return math.hypot(dx, dy)

    @staticmethod
    def find_nearest_gap(gaps: list, pos: tuple) -> tuple:
        """
        Finds the gap closest to a given position.

        Args:
            gaps (list[Gap]): Known gaps.
            pos (tuple): (x, y) position.

        Returns:
            tuple: (nearest_gap, distance). If no gaps, (None, inf).
        """
        if not gaps:
            return None, float('inf')
        min_d = float('inf')
        nearest = None
        for g in gaps:
            gx, gy = g.center
            d = Utils.dist((gx, gy), pos)
            if d < min_d:
                min_d = d
                nearest = g
        return nearest, min_d

    @staticmethod
    def extend_point(origin: tuple, target: tuple, extend_distance: float) -> tuple:
        """
        Extends a point along the vector (origin→target) by given distance.

        Args:
            origin (tuple): Starting point.
            target (tuple): Direction point.
            extend_distance (float): Extra distance.

        Returns:
            tuple: New extended point.
        """
        vx = target[0] - origin[0]
        vy = target[1] - origin[1]
        vlen = math.hypot(vx, vy)
        if vlen == 0:
            return origin
        factor = 1.0 + (extend_distance / vlen)
        return (origin[0] + vx * factor, origin[1] + vy * factor)

    @staticmethod
    def point_in_triangle(pt: tuple, a: tuple, b: tuple, c: tuple) -> bool:
        """
        Checks if a point lies inside a triangle (ABC).

        Args:
            pt (tuple): Test point.
            a, b, c (tuple): Triangle vertices.

        Returns:
            bool: True if inside, False otherwise.
        """
        def sign(p, q, r):
            return (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1])
        d1 = sign(pt, a, b)
        d2 = sign(pt, b, c)
        d3 = sign(pt, c, a)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)
