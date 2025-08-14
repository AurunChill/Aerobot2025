#!/usr/bin/env python3

"""MAVROS service clients.

Provides simple, typed service client wrappers for common MAVROS services
(arming, takeoff/land, and mode switching). Each client is a thin adapter
over an rclpy service client that handles waiting for the service and
synchronous execution of requests.
"""

from   abc import ABC, abstractmethod

from   mavros_msgs.srv import CommandBool, CommandTOL, SetMode
import rclpy
from   rclpy.node import Node


class MavrosService(ABC):
    """Abstract base for a MAVROS service client.

    Subclasses must define TOPIC and srv_type and implement `call_service`.
    This base class encapsulates client creation, waiting for the service,
    and synchronous execution of service requests.
    """
    TOPIC: str
    srv_type: type

    def __init__(self, drone_name: str, node: Node) -> None:
        """Create a service client and wait for it to become available.

        Args:
            drone_name: Namespace or prefix for the drone (topic prefix).
            node: rclpy Node used to create and spin the service client.
        """
        self.node = node
        self.drone_name = drone_name
        self.logger = self.node.get_logger()
        self.client = node.create_client(self.srv_type, self.drone_name + self.TOPIC)
        self.wait_for_service()

    def wait_for_service(self) -> None:
        """Wait until the ROS service is available.

        This method blocks until the service server is reachable.
        """
        self.logger.info(f'Waiting for {self.drone_name + self.TOPIC} service...')
        self.client.wait_for_service()
        self.logger.info(f'{self.drone_name + self.TOPIC} service ready!')

    @abstractmethod
    def call_service(self, **kwargs):
        """Construct and call the service request.

        Subclasses must implement this method to create the appropriate
        request message, call the service, and return a meaningful result.
        """
        raise NotImplementedError

    def _execute_service_call(self, request):
        """Execute a service call synchronously and return the response.

        Args:
            request: A service request message instance.

        Returns:
            The service response on success, or None on failure.
        """
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future)

        if future.result() is not None:
            return future.result()
        else:
            self.logger.error(f'{self.drone_name + self.TOPIC} service call failed')
            return None


class ArmingClient(MavrosService):
    """Client wrapper for the arming service (/mavros/cmd/arming)."""

    TOPIC = '/mavros/cmd/arming'

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize the arming client."""
        self.srv_type = CommandBool
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, arm: bool = True) -> bool:
        """Call arming/disarming service.

        Args:
            arm: True to arm, False to disarm.

        Returns:
            True on success, False otherwise.
        """
        request = CommandBool.Request()
        request.value = arm

        response = self._execute_service_call(request)
        if response:
            action = "Arming" if arm else "Disarming"
            success = response.success
            self.logger.info(f'{action}: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def arm(self) -> bool:
        """Convenience: arm the drone."""
        return self.call_service(arm=True)

    def disarm(self) -> bool:
        """Convenience: disarm the drone."""
        return self.call_service(arm=False)


class TakeoffClient(MavrosService):
    """Client wrapper for the takeoff service (/mavros/cmd/takeoff)."""

    TOPIC = '/mavros/cmd/takeoff'

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize the takeoff client."""
        self.srv_type = CommandTOL
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, altitude: float = 2.5, latitude: float = 0.0,
                     longitude: float = 0.0, min_pitch: float = 0.0,
                     yaw: float = 0.0) -> bool:
        """Request takeoff to a given altitude.

        Args:
            altitude: Target altitude in meters.
            latitude: Latitude to include in the request (optional).
            longitude: Longitude to include in the request (optional).
            min_pitch: Minimum pitch for takeoff.
            yaw: Desired yaw after takeoff.

        Returns:
            True on success, False otherwise.
        """
        request = CommandTOL.Request()
        request.altitude = float(altitude)
        request.latitude = float(latitude)
        request.longitude = float(longitude)
        request.min_pitch = float(min_pitch)
        request.yaw = float(yaw)

        response = self._execute_service_call(request)
        if response:
            success = response.success
            self.logger.info(f'Takeoff to {altitude}m: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def takeoff(self, altitude: float = 2.5) -> bool:
        """Convenience: take off to the specified altitude."""
        return self.call_service(altitude=altitude)


class LandClient(MavrosService):
    """Client wrapper for the land service (/mavros/cmd/land)."""

    TOPIC = '/mavros/cmd/land'

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize the land client."""
        self.srv_type = CommandTOL
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, latitude: float = 0.0, longitude: float = 0.0,
                     min_pitch: float = 0.0, yaw: float = 0.0) -> bool:
        """Request landing at the given coordinates.

        Args:
            latitude: Latitude to include in the request (optional).
            longitude: Longitude to include in the request (optional).
            min_pitch: Minimum pitch for landing.
            yaw: Desired yaw on landing.

        Returns:
            True on success, False otherwise.
        """
        request = CommandTOL.Request()
        request.altitude = 0.0
        request.latitude = latitude
        request.longitude = longitude
        request.min_pitch = min_pitch
        request.yaw = yaw

        response = self._execute_service_call(request)
        if response:
            success = response.success
            self.logger.info(f'Landing: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def land(self) -> bool:
        """Convenience: land at the current position."""
        return self.call_service()


class SetModeClient(MavrosService):
    """Client wrapper for the set_mode service (/mavros/set_mode)."""

    TOPIC = '/mavros/set_mode'

    def __init__(self, drone_name: str, node: Node) -> None:
        """Initialize the set_mode client."""
        self.srv_type = SetMode
        super().__init__(drone_name=drone_name, node=node)

    def call_service(self, custom_mode: str, base_mode: int = 0) -> bool:
        """Request a flight mode change.

        Args:
            custom_mode: Mode name string (e.g. "OFFBOARD", "GUIDED").
            base_mode: Integer base mode value (default 0).

        Returns:
            True on success, False otherwise.
        """
        request = SetMode.Request()
        request.base_mode = base_mode
        request.custom_mode = custom_mode

        response = self._execute_service_call(request)
        if response:
            success = response.mode_sent
            self.logger.info(f'Set mode {custom_mode}: {"SUCCESS" if success else "FAILED"}')
            return success
        return False

    def set_guided_mode(self) -> bool:
        """Convenience: set GUIDED mode."""
        return self.call_service("GUIDED")

    def set_offboard_mode(self) -> bool:
        """Convenience: set OFFBOARD mode."""
        return self.call_service("OFFBOARD")

    def set_stabilize_mode(self) -> bool:
        """Convenience: set STABILIZE mode."""
        return self.call_service("STABILIZE")

    def set_land_mode(self) -> bool:
        """Convenience: set LAND mode."""
        return self.call_service("LAND")

    def set_rtl_mode(self) -> bool:
        """Convenience: set RTL (Return to Launch) mode."""
        return self.call_service("RTL")
