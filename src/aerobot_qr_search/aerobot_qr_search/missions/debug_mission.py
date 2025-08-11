from threading import Thread
import time
from aerobot_qr_search.mavros_lidar import Gap
from aerobot_qr_search.drone import Drone
from aerobot_qr_search.missions.missions import Mission
from aerobot_qr_search.waypoints import WayPoint, path_to_waypoints
from aerobot_qr_search.global_local import GlobalLocal
from aerobot_qr_search.pathfinder import VoronoiPathPlanner
from shapely.geometry import LineString


class DebugMission(Mission):
    """
    Debug mission for testing Voronoi path planning
    """
    
    def __init__(self, drone: Drone):
        super().__init__(name="Debug Voronoi Mission", drone=drone)
        self.scan_data = None
        self.current_path_idx = 0
        self.paths = []
        self.path_names = ["UP", "DOWN", "RIGHT", "LEFT"]
        
    def on_mission_start(self):
        """Setup for debug mission"""
        if self.logger:
            self.logger.info("Debug mission started - testing Voronoi pathfinding")
        # Initial takeoff waypoint - using correct WayPoint structure
        self.add_waypoint(WayPoint(
            x=0, y=0, z=2, 
            relative_yaw_deg=0, 
            hold_time_seconds=3
        ))
        
    def on_setpoint_callback(self):
        """Simple debug logging"""
        pass
        
    def on_waypoint_reached(self, waypoint_index: int):
        """Process waypoints"""
        print(f"Reached waypoint {waypoint_index}")
        
        if waypoint_index == 0:
            # Scan room and build Voronoi paths
            self._scan_and_plan_paths()
        elif waypoint_index < len(self.waypoints) - 1:
            # Continue flying through path
            return
        else:
            # Path completed, try next path
            self._execute_next_path()
            
    def _scan_and_plan_paths(self):
        """Scan room and plan 4 directional paths"""
        self.logger.info("Scanning room...")
        
        # Get current position and orientation
        position = self.drone.loc_pos_sensor.get_position()
        yaw_enu = self.drone.imu_sensor.get_yaw_ENU()
        
        # Scan room
        degree = 0  # Scan in current orientation
        room_scan = self.drone.lidar.get_room_data(
            b_angle=degree, 
            b_step=0.8, 
            scan_height=2, 
            waypoint_spacing=1, 
            distance_from_wall=1.5, 
            hold_time_seconds=0
        )
        distances, angles, scaned_gaps, _, path, waypoints = room_scan
        
        # Save scan data for path planning
        print(distances)
        print()
        print()
        print(angles)
        print('-' * 50)
        self.scan_data = (distances, angles)
        
        # Visualize room scan
        Thread(
            target=self.drone.lidar.visualize_once,
            args=(distances, angles, scaned_gaps, path, waypoints),
            daemon=True
        ).start()
        
        self.logger.info("Planning 4 directional paths with Voronoi...")
        
        # Define 4 target positions (3 meters in each direction)
        targets = [
            ("UP", position.x, position.y + 3),      # Up in Y
            ("DOWN", position.x, position.y - 3),    # Down in Y
            ("RIGHT", position.x + 3, position.y),   # Right in X
            ("LEFT", position.x - 3, position.y)     # Left in X
        ]
        
        # Plan path for each target
        for name, target_x, target_y in targets:
            self._plan_voronoi_path(name, position, target_x, target_y, yaw_enu)
        
        # Start executing first path
        if self.paths:
            self._execute_next_path()
        else:
            self.logger.error("No paths could be planned!")
            
    def _plan_voronoi_path(self, name: str, current_pos, target_x: float, target_y: float, yaw_enu: float):
        """Plan single Voronoi path"""
        if not self.scan_data:
            return
            
        distances, angles = self.scan_data
        
        # Convert global target to local coordinates
        target_local_x, target_local_y = GlobalLocal.global_to_local(
            target_x, target_y,
            current_pos.x, current_pos.y,
            yaw_enu
        )
        
        # Create waypoints with all required parameters
        start_wp = WayPoint(
            x=0, y=0, z=2,
            relative_yaw_deg=0,
            hold_time_seconds=1
        )
        end_wp = WayPoint(
            x=target_local_x, 
            y=target_local_y, 
            z=2,
            relative_yaw_deg=0,
            hold_time_seconds=1
        )
        
        self.logger.info(f"Planning path {name}: local target ({target_local_x:.2f}, {target_local_y:.2f})")
        
        # Find safe path using Voronoi
        data = VoronoiPathPlanner.find_safe_path(
            ranges=distances,
            angles=angles,
            start=start_wp,
            end=end_wp,
            safe_margin=0,
            waypoints_count=6
        )
        if data:
            line, waypoints_local = data
            if line and waypoints_local:
                # Convert local waypoints to global using GlobalLocal
                waypoints_global = []
                for wp in waypoints_local:
                    global_x, global_y = GlobalLocal.local_to_global(
                        wp.x, wp.y, 
                        current_pos.x, current_pos.y,
                        yaw_enu
                    )
                    waypoints_global.append(WayPoint(
                        x=global_x, 
                        y=global_y, 
                        z=2,
                        relative_yaw_deg=0,
                        hold_time_seconds=1.5
                    ))
                
                self.paths.append((name, waypoints_global, line))
                self.logger.info(f"Path {name} planned: {len(waypoints_global)} waypoints, length: {line.length:.2f}m")
                
                # Visualize path in separate thread
                Thread(
                    target=VoronoiPathPlanner.visualize_path,
                    args=(distances, angles, line, waypoints_local, 1.0),
                    daemon=True
                ).start()
                time.sleep(0.5)
            else:
                self.logger.warning(f"Could not plan path {name}")
            
    def _execute_next_path(self):
        """Execute next planned path"""
        if self.current_path_idx >= len(self.paths):
            self.logger.info("All paths completed!")
            # Add final hover waypoint
            position = self.drone.loc_pos_sensor.get_position()
            self.add_waypoint(WayPoint(
                x=position.x, 
                y=position.y, 
                z=2,
                relative_yaw_deg=0,
                hold_time_seconds=3
            ))
            return
            
        name, waypoints, line = self.paths[self.current_path_idx]
        self.logger.info(f"Executing path {self.current_path_idx + 1}/{len(self.paths)}: {name}")
        
        # Clear current waypoints
        self.waypoints = []
        
        # Get start position for return
        start_pos = self.drone.loc_pos_sensor.get_position()
        
        # Add path waypoints
        for wp in waypoints:
            self.add_waypoint(wp)
            
        # Add return to start waypoint
        self.add_waypoint(WayPoint(
            x=start_pos.x,
            y=start_pos.y,
            z=2,
            relative_yaw_deg=0,
            hold_time_seconds=2
        ))
        
        self.current_path_idx += 1
        
    def on_mission_complete(self):
        """Cleanup for debug mission"""
        if self.logger:
            self.logger.info("Debug Voronoi mission completed")
            self.logger.info(f"Tested {len(self.paths)} paths")
        self.drone.land_client.land()