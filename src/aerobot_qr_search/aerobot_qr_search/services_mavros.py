from mavros_msgs.srv import CommandBool, CommandTOL, SetMode

import rclpy
from rclpy.node import Node
from abc import ABC, abstractmethod
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode


class MavrosService(ABC):
    TOPIC: str
    srv_type: type

    def __init__(self, drone_name: str, node: Node):
        self.node = node
        self.drone_name = drone_name
        self.client = node.create_client(self.srv_type, self.drone_name + self.TOPIC)
        self.wait_for_service()

    def wait_for_service(self):
        """Wait for service to become available"""
        self.node.get_logger().info(f'Waiting for {self.drone_name + self.TOPIC} service...')
        self.client.wait_for_service()
        self.node.get_logger().info(f'{self.drone_name + self.TOPIC} service ready!')

    @abstractmethod
    def call_service(self, **kwargs):
        """Abstract method to call the service"""
        pass

    def _execute_service_call(self, request):
        """Execute service call and return response"""
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future)
        
        if future.result() is not None:
            return future.result()
        else:
            self.node.get_logger().error(f'{self.drone_name + self.TOPIC} service call failed')
            return None


class ArmingClient(MavrosService):
    TOPIC = '/mavros/cmd/arming'
    
    def __init__(self, drone_name: str, node: Node):
        self.srv_type = CommandBool
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, arm: bool = True) -> bool:
        """Arm or disarm the drone"""
        request = CommandBool.Request()
        request.value = arm
        
        response = self._execute_service_call(request)
        if response:
            action = "Arming" if arm else "Disarming"
            success = response.success
            self.node.get_logger().info(f'{action}: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def arm(self) -> bool:
        """Arm the drone"""
        return self.call_service(arm=True)

    def disarm(self) -> bool:
        """Disarm the drone"""
        return self.call_service(arm=False)


class TakeoffClient(MavrosService):
    TOPIC = '/mavros/cmd/takeoff'
    
    def __init__(self, drone_name: str, node: Node):
        self.srv_type = CommandTOL
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, altitude: float = 2.5, latitude: float = 0.0, 
                    longitude: float = 0.0, min_pitch: float = 0.0, 
                    yaw: float = 0.0) -> bool:
        """Takeoff to specified altitude"""
        request = CommandTOL.Request()
        request.altitude = float(altitude)
        request.latitude = float(latitude)
        request.longitude = float(longitude)
        request.min_pitch = float(min_pitch)
        request.yaw = float(yaw)
        
        response = self._execute_service_call(request)
        if response:
            success = response.success
            self.node.get_logger().info(f'Takeoff to {altitude}m: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def takeoff(self, altitude: float = 2.5) -> bool:
        """Simple takeoff to specified altitude"""
        return self.call_service(altitude=altitude)


class LandClient(MavrosService):
    TOPIC = '/mavros/cmd/land'
    
    def __init__(self, drone_name: str, node: Node):
        self.srv_type = CommandTOL
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, latitude: float = 0.0, longitude: float = 0.0, 
                    min_pitch: float = 0.0, yaw: float = 0.0) -> bool:
        """Land at specified coordinates"""
        request = CommandTOL.Request()
        request.altitude = 0.0
        request.latitude = latitude
        request.longitude = longitude
        request.min_pitch = min_pitch
        request.yaw = yaw
        
        response = self._execute_service_call(request)
        if response:
            success = response.success
            self.node.get_logger().info(f'Landing: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def land(self) -> bool:
        """Land at current position"""
        return self.call_service()


class SetModeClient(MavrosService):
    TOPIC = '/mavros/set_mode'
    
    def __init__(self, drone_name: str, node: Node):
        self.srv_type = SetMode
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, custom_mode: str, base_mode: int = 0) -> bool:
        """Set flight mode"""
        request = SetMode.Request()
        request.base_mode = base_mode
        request.custom_mode = custom_mode
        
        response = self._execute_service_call(request)
        if response:
            success = response.mode_sent
            self.node.get_logger().info(f'Set mode {custom_mode}: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def set_guided_mode(self) -> bool:
        """Set GUIDED mode"""
        return self.call_service("GUIDED")
    
    def set_offboard_mode(self) -> bool:
        """Set OFFBOARD mode"""
        return self.call_service("OFFBOARD")

    def set_stabilize_mode(self) -> bool:
        """Set STABILIZE mode"""
        return self.call_service("STABILIZE")

    def set_land_mode(self) -> bool:
        """Set LAND mode"""
        return self.call_service("LAND")

    def set_rtl_mode(self) -> bool:
        """Set RTL (Return to Launch) mode"""
        return self.call_service("RTL")
