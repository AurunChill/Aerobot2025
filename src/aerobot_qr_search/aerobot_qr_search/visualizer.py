#!/usr/bin/env python3

"""
Unified visualization system for drone sensors and planning systems.

This module provides a multi-process visualization system that safely displays
camera feeds, depth data, lidar maps and paths in a single matplotlib window.
The visualization runs in a separate process to avoid GUI thread conflicts.
"""

import queue
import threading
import time
from   typing import Any, Optional

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import multiprocessing as mp
import numpy as np


# Constants
DEFAULT_QUEUE_SIZE = 2
PATH_QUEUE_SIZE = 5
MAX_PATHS_STORED = 5
FORWARD_INTERVAL = 0.02  # 50 Hz
DRAW_INTERVAL = 0.03     # ~30 FPS
GUI_SLEEP_INTERVAL = 0.01
FORWARDER_SLEEP_INTERVAL = 0.001

# QR Detection colors
QR_COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]


class Visualizer:
    """Unified visualization for all drone sensors and planning systems.
    
    Shows cameras, depth, lidar map and paths in single window using a
    multi-process architecture for thread-safe GUI operations.
    
    The Visualizer maintains thread-local queues so existing code that calls
    update_camera/update_lidar etc does not change. A background forwarder 
    thread reads those local queues and forwards messages into a 
    multiprocessing.Queue consumed by a separate GUI process which runs
    matplotlib safely in its main thread.
    
    Attributes:
        running (bool): Whether the visualizer is currently active.
        camera_image (np.ndarray): Current front camera image.
        camera_down_image (np.ndarray): Current bottom camera image.
        depth_image (np.ndarray): Current depth camera image.
        lidar_data (dict): Current lidar scan data.
        paths (list): list of paths to visualize.
    """

    def __init__(self):
        """Initialize the visualizer with default settings."""
        # Process control
        self.running = False
        self.viz_thread = None
        self._viz_proc = None
        self._proc_queue = None

        # Thread-safe data queues
        self._setup_data_queues()
        
        # Current data storage
        self._initialize_data_storage()
        
        # Matplotlib setup (not used in main process)
        self.fig = None
        self.axes = {}
        self.lidar_artists = {}

        # Process control
        self._forwarder_thread = None
        self._forward_interval = FORWARD_INTERVAL
        self._mp_ctx = mp.get_context('spawn')

    def _setup_data_queues(self) -> None:
        """Initialize all thread-safe data queues."""
        self.camera_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.camera_down_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.depth_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.lidar_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.path_queue = queue.Queue(maxsize=PATH_QUEUE_SIZE)

    def _initialize_data_storage(self) -> None:
        """Initialize data storage for current sensor readings."""
        self.camera_image = None
        self.camera_down_image = None
        self.depth_image = None
        self.lidar_data = None
        self.paths = []

    # -------------------------
    # Lifecycle Management
    # -------------------------
    
    def start(self) -> None:
        """Start visualization: spawn GUI process and forwarder thread."""
        if self.running:
            return
            
        self.running = True
        self._start_gui_process()
        self._start_forwarder_thread()
        print(f"Visualizer started (gui pid={self._viz_proc.pid if self._viz_proc else 'N/A'})")

    def _start_gui_process(self) -> None:
        """Start the GUI process for matplotlib visualization."""
        self._proc_queue = self._mp_ctx.Queue(maxsize=10)
        self._viz_proc = self._mp_ctx.Process(
            target=_viz_process_main,
            args=(self._proc_queue,),
            daemon=True
        )
        self._viz_proc.start()

    def _start_forwarder_thread(self) -> None:
        """Start the forwarder thread that sends data to GUI process."""
        self._forwarder_thread = threading.Thread(
            target=self._forward_queues, 
            daemon=True
        )
        self._forwarder_thread.start()

    def stop(self) -> None:
        """Stop visualization: stop forwarder and terminate GUI process cleanly."""
        if not self.running:
            return
            
        self.running = False
        self._stop_forwarder_thread()
        self._stop_gui_process()
        self._cleanup_resources()
        print("Visualizer stopped")

    def _stop_forwarder_thread(self) -> None:
        """Stop the forwarder thread safely."""
        if self._forwarder_thread:
            self._forwarder_thread.join(timeout=1.0)

    def _stop_gui_process(self) -> None:
        """Stop the GUI process safely."""
        self._send_exit_command()
        self._wait_for_process_termination()

    def _send_exit_command(self) -> None:
        """Send exit command to GUI process."""
        if not self._proc_queue:
            return
            
        try:
            self._proc_queue.put_nowait({'cmd': 'exit'})
        except Exception:
            try:
                self._proc_queue.put({'cmd': 'exit'}, timeout=0.5)
            except Exception:
                pass

    def _wait_for_process_termination(self) -> None:
        """Wait for GUI process to terminate, force if necessary."""
        if not self._viz_proc:
            return
            
        try:
            self._viz_proc.join(timeout=1.0)
            if self._viz_proc.is_alive():
                self._viz_proc.terminate()
        except Exception:
            pass

    def _cleanup_resources(self) -> None:
        """Clean up any remaining resources."""
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        if self.fig:
            try:
                plt.close(self.fig)
            except Exception:
                pass

    # -------------------------
    # Camera Updates
    # -------------------------
    
    def update_camera(self, image: np.ndarray, qr_detections: list = None) -> None:
        """Update front camera view with optional QR detections.
        
        Args:
            image (np.ndarray): Camera image in BGR format.
            qr_detections (list, optional): list of QR detection tuples 
                                          (data, points, additional_info).
        """
        if image is None:
            return

        processed_image = self._process_camera_image(image, qr_detections)
        self.camera_image = processed_image
        self._queue_camera_update(processed_image, self.camera_queue)

    def update_camera_down(self, image: np.ndarray, qr_detections: list = None) -> None:
        """Update bottom camera view with optional QR detections.
        
        Args:
            image (np.ndarray): Camera image in BGR format.
            qr_detections (list, optional): list of QR detection tuples 
                                          (data, points, additional_info).
        """
        if image is None:
            return

        processed_image = self._process_camera_down_image(image, qr_detections)
        self.camera_down_image = processed_image
        self._queue_camera_update(processed_image, self.camera_down_queue)

    def _process_camera_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        """Process front camera image with QR detections overlay.
        
        Args:
            image (np.ndarray): Original camera image.
            qr_detections (list): QR detection data.
            
        Returns:
            np.ndarray: Processed image with QR overlays.
        """
        if not qr_detections:
            return image

        for data, points, _ in qr_detections:
            if points is not None:
                self._draw_qr_detection(image, data, points, (0, 255, 0))
        return image

    def _process_camera_down_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        """Process bottom camera image with multi-colored QR detections.
        
        Args:
            image (np.ndarray): Original camera image.
            qr_detections (list): QR detection data.
            
        Returns:
            np.ndarray: Processed image with colored QR overlays.
        """
        if not qr_detections:
            return image

        for i, (data, points, _) in enumerate(qr_detections):
            if points is not None:
                color = QR_COLORS[i % len(QR_COLORS)]
                self._draw_qr_detection(image, f"QR: {data}", points, color)
        return image

    def _draw_qr_detection(self, image: np.ndarray, text: str, points: list, color: tuple[int, int, int]) -> None:
        """Draw QR detection overlay on image.
        
        Args:
            image (np.ndarray): Image to draw on (modified in place).
            text (str): Text to display.
            points (list): QR code corner points.
            color (tuple): RGB color for the overlay.
        """
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [pts], True, color, 3)
        
        if pts.shape[0] > 0:
            x0, y0 = pts[0, 0]
            cv2.putText(image, text, (int(x0), int(y0) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def _queue_camera_update(self, image: np.ndarray, target_queue: queue.Queue) -> None:
        """Queue camera image update, dropping oldest if full.
        
        Args:
            image (np.ndarray): Image to queue.
            target_queue (queue.Queue): Queue to add image to.
        """
        try:
            target_queue.put_nowait(image)
        except queue.Full:
            try:
                target_queue.get_nowait()
                target_queue.put_nowait(image)
            except Exception:
                pass

    # -------------------------
    # Depth Camera Updates
    # -------------------------
    
    def update_depth(self, depth_image: np.ndarray) -> None:
        """Update depth camera view with colorized depth data.
        
        Args:
            depth_image (np.ndarray): Raw depth image with distance values.
        """
        if depth_image is None:
            return

        depth_colormap = self._create_depth_colormap(depth_image)
        self.depth_image = depth_colormap
        self._queue_camera_update(depth_colormap, self.depth_queue)

    def _create_depth_colormap(self, depth_image: np.ndarray) -> np.ndarray:
        """Convert depth image to colorized visualization.
        
        Args:
            depth_image (np.ndarray): Raw depth data.
            
        Returns:
            np.ndarray: Colorized depth image.
        """
        valid_mask = np.isfinite(depth_image) & (depth_image > 0)
        
        if not np.any(valid_mask):
            return self._create_no_depth_image(depth_image.shape)

        valid_depths = depth_image[valid_mask]
        min_depth = np.min(valid_depths)
        max_depth = np.max(valid_depths)

        depth_normalized = self._normalize_depth_values(depth_image, valid_mask, min_depth, max_depth)
        depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        depth_colormap[~valid_mask] = [0, 0, 0]
        
        self._add_depth_range_text(depth_colormap, min_depth, max_depth)
        return depth_colormap

    def _normalize_depth_values(self, depth_clean: np.ndarray, valid_mask: np.ndarray, 
                               min_depth: float, max_depth: float) -> np.ndarray:
        """Normalize depth values to 0-255 range.
        
        Args:
            depth_clean (np.ndarray): Cleaned depth data.
            valid_mask (np.ndarray): Mask of valid depth pixels.
            min_depth (float): Minimum valid depth value.
            max_depth (float): Maximum valid depth value.
            
        Returns:
            np.ndarray: Normalized depth values as uint8.
        """
        depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)
        
        if max_depth > min_depth:
            depth_normalized[valid_mask] = (
                (depth_clean[valid_mask] - min_depth) / (max_depth - min_depth) * 255
            ).astype(np.uint8)
            
        return depth_normalized

    def _create_no_depth_image(self, shape: tuple[int, int]) -> np.ndarray:
        """Create placeholder image when no depth data is available.
        
        Args:
            shape (tuple): Shape of the output image (height, width).
            
        Returns:
            np.ndarray: Black image with "No valid depth data" text.
        """
        no_depth_image = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
        cv2.putText(no_depth_image, "No valid depth data", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return no_depth_image

    def _add_depth_range_text(self, image: np.ndarray, min_depth: float, max_depth: float) -> None:
        """Add depth range information to the depth image.
        
        Args:
            image (np.ndarray): Image to add text to (modified in place).
            min_depth (float): Minimum depth value.
            max_depth (float): Maximum depth value.
        """
        cv2.putText(image, f"Range: {min_depth:.1f}-{max_depth:.1f}m",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # -------------------------
    # Lidar Updates
    # -------------------------
    
    def update_lidar(self, ranges: list[float], angles: list[float], gaps: list = None,
                     room_polygon=None, scan_path=None, waypoints: list = None) -> None:
        """Update lidar map visualization with scan data and navigation info.
        
        Args:
            ranges (list): list of distance measurements.
            angles (list): list of corresponding angles for each range.
            gaps (list, optional): list of detected gaps in the environment.
            room_polygon (object, optional): Polygon representing detected room boundaries.
            scan_path (object, optional): Path for scanning operations.
            waypoints (list, optional): list of navigation waypoints.
        """
        if not ranges or not angles:
            return

        lidar_data = self._create_lidar_data_dict(ranges, angles, gaps, room_polygon, scan_path, waypoints)
        self.lidar_data = lidar_data
        self._queue_lidar_update(lidar_data)

    def _create_lidar_data_dict(self, ranges: list[float], angles: list[float], gaps: list,
                               room_polygon, scan_path, waypoints: list) -> dict[str, Any]:
        """Create standardized lidar data dictionary.
        
        Args:
            ranges (list): Distance measurements.
            angles (list): Angle measurements.
            gaps (list): Detected gaps.
            room_polygon: Room boundary polygon.
            scan_path: Scanning path.
            waypoints (list): Navigation waypoints.
            
        Returns:
            dict: Standardized lidar data structure.
        """
        return {
            'ranges': ranges,
            'angles': angles,
            'gaps': gaps or [],
            'room_polygon': room_polygon,
            'scan_path': scan_path,
            'waypoints': waypoints or []
        }

    def _queue_lidar_update(self, lidar_data: dict[str, Any]) -> None:
        """Queue lidar data update, dropping oldest if full.
        
        Args:
            lidar_data (dict): Lidar data to queue.
        """
        try:
            self.lidar_queue.put_nowait(lidar_data)
        except queue.Full:
            try:
                self.lidar_queue.get_nowait()
                self.lidar_queue.put_nowait(lidar_data)
            except Exception:
                pass

    # -------------------------
    # Path Management
    # -------------------------
    
    def add_path(self, path: list, waypoints: list = None,
                 title: str = "Path", color: str = 'green') -> None:
        """Add a path to be visualized on lidar map.
        
        Args:
            path (list): list of path coordinates.
            waypoints (list, optional): Associated waypoints for the path.
            title (str): Display title for the path.
            color (str): Color for path visualization.
        """
        if not path:
            return

        path_data = (path, waypoints or [], title, color)
        self._store_path_data(path_data)
        self._queue_path_update(path_data)

    def _store_path_data(self, path_data: tuple) -> None:
        """Store path data in local memory with size limit.
        
        Args:
            path_data (tuple): Path data tuple to store.
        """
        self.paths.append(path_data)
        if len(self.paths) > MAX_PATHS_STORED:
            self.paths.pop(0)

    def _queue_path_update(self, path_data: tuple) -> None:
        """Queue path update, dropping oldest if full.
        
        Args:
            path_data (tuple): Path data to queue.
        """
        try:
            self.path_queue.put_nowait(path_data)
        except queue.Full:
            try:
                self.path_queue.get_nowait()
                self.path_queue.put_nowait(path_data)
            except Exception:
                pass

    def clear_paths(self) -> None:
        """Clear all visualized paths from memory and queue."""
        self.paths = []
        while not self.path_queue.empty():
            try:
                self.path_queue.get_nowait()
            except Exception:
                break
        if self.running and self._proc_queue:
            try:
                self._proc_queue.put_nowait({'cmd': 'clear_paths'})
            except queue.Full:
                pass

    # -------------------------
    # Forwarder Thread
    # -------------------------
    
    def _forward_queues(self) -> None:
        """Forward items from local thread queues to the GUI process.
        
        Converts queue items into message dictionaries and sends them via
        multiprocessing.Queue to minimize overhead and ensure thread safety.
        """
        if self._proc_queue is None:
            return

        while self.running:
            sent_any = self._process_all_queue_updates()
            self._throttle_forwarder_loop(sent_any)

    def _process_all_queue_updates(self) -> bool:
        """Process updates from all local queues.
        
        Returns:
            bool: True if any updates were sent.
        """
        sent_any = False
        try:
            sent_any |= self._forward_camera_updates()
            sent_any |= self._forward_depth_updates()
            sent_any |= self._forward_lidar_updates()
            sent_any |= self._forward_path_updates()
        except Exception:
            # Swallow exceptions to avoid crashing main mission loop
            pass
        return sent_any

    def _forward_camera_updates(self) -> bool:
        """Forward camera updates to GUI process.
        
        Returns:
            bool: True if any updates were sent.
        """
        sent_any = False
        
        # Front camera
        try:
            img = self.camera_queue.get_nowait()
            self._proc_queue.put_nowait({
                'cmd': 'camera', 
                'img': cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            })
            sent_any = True
        except (queue.Empty, Exception):
            pass

        # Bottom camera
        try:
            img2 = self.camera_down_queue.get_nowait()
            self._proc_queue.put_nowait({
                'cmd': 'camera_down', 
                'img': cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
            })
            sent_any = True
        except (queue.Empty, Exception):
            pass

        return sent_any

    def _forward_depth_updates(self) -> bool:
        """Forward depth updates to GUI process.
        
        Returns:
            bool: True if any updates were sent.
        """
        try:
            depth_img = self.depth_queue.get_nowait()
            self._proc_queue.put_nowait({'cmd': 'depth', 'img': depth_img})
            return True
        except (queue.Empty, Exception):
            return False

    def _forward_lidar_updates(self) -> bool:
        """Forward lidar updates to GUI process.
        
        Returns:
            bool: True if any updates were sent.
        """
        try:
            lidar_data = self.lidar_queue.get_nowait()
            self._proc_queue.put_nowait({'cmd': 'lidar', 'data': lidar_data})
            return True
        except (queue.Empty, Exception):
            return False

    def _forward_path_updates(self) -> bool:
        """Forward path updates to GUI process.
        
        Returns:
            bool: True if any updates were sent.
        """
        sent_any = False
        try:
            while True:
                path_data = self.path_queue.get_nowait()
                self._proc_queue.put_nowait({'cmd': 'path', 'data': path_data})
                sent_any = True
        except (queue.Empty, Exception):
            pass
        return sent_any

    def _throttle_forwarder_loop(self, sent_any: bool) -> None:
        """Throttle the forwarder loop to avoid busy-waiting.
        
        Args:
            sent_any (bool): Whether any updates were sent in this iteration.
        """
        if not sent_any:
            time.sleep(self._forward_interval)
        else:
            time.sleep(FORWARDER_SLEEP_INTERVAL)


# -------------------------
# GUI Process Functions
# -------------------------

def _viz_process_main(cmd_queue: mp.Queue) -> None:
    """Main function for the GUI visualization process.
    
    This function runs in a separate process and receives dict messages from
    the main process to draw the unified visualization using matplotlib in
    its own main thread.
    
    Args:
        cmd_queue (mp.Queue): Queue for receiving visualization commands.
        
    Accepted message formats:
        {'cmd':'camera', 'img': numpy_rgb_array}
        {'cmd':'camera_down', 'img': numpy_rgb_array}
        {'cmd':'depth', 'img': numpy_bgr_array}
        {'cmd':'lidar', 'data': lidar_data_dict}
        {'cmd':'path', 'data': path_tuple}
        {'cmd':'exit'}
    """
    # Import GUI toolkit in child process
    try:
        plt.ion()
    except Exception:
        pass

    # Initialize GUI state
    gui_state = _initialize_gui_state()
    fig, axes = _setup_matplotlib_figure()
    
    # Main GUI loop
    _run_gui_main_loop(cmd_queue, gui_state, fig, axes)
    
    # Cleanup
    _cleanup_gui_resources(fig)


def _initialize_gui_state() -> dict[str, Any]:
    """Initialize the GUI state dictionary.
    
    Returns:
        dict: Initial GUI state with all data buffers set to None.
    """
    return {
        'camera_image': None,
        'camera_down_image': None,
        'depth_image': None,
        'lidar_data': None,
        'paths': []
    }


def _setup_matplotlib_figure() -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Set up the matplotlib figure with all required axes.
    
    Returns:
        tuple: (figure, axes_dict) containing the main figure and axis objects.
    """
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Drone Sensor Visualization', fontsize=16)
    gs = gridspec.GridSpec(2, 3, figure=fig)

    axes = {
        'camera': fig.add_subplot(gs[0, 0]),
        'camera_down': fig.add_subplot(gs[0, 1]),
        'depth': fig.add_subplot(gs[0, 2]),
        'lidar': fig.add_subplot(gs[1, :])
    }

    # Configure camera axes
    for ax_name in ['camera', 'camera_down', 'depth']:
        axes[ax_name].set_title(ax_name.replace('_', ' ').title())
        axes[ax_name].axis('off')

    # Configure lidar axis
    axes['lidar'].set_title('Lidar Map & Path Planning')
    axes['lidar'].set_xlabel('X (m)')
    axes['lidar'].set_ylabel('Y (m)')
    axes['lidar'].set_aspect('equal')
    axes['lidar'].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, axes


def _run_gui_main_loop(cmd_queue: mp.Queue, gui_state: dict[str, Any], 
                      fig: plt.Figure, axes: dict[str, plt.Axes]) -> None:
    """Run the main GUI event loop.
    
    Args:
        cmd_queue (mp.Queue): Command queue from main process.
        gui_state (dict): GUI state dictionary.
        fig (plt.Figure): Matplotlib figure.
        axes (dict): Dictionary of matplotlib axes.
    """
    running = True
    last_draw = 0.0

    while running:
        updated = _process_gui_commands(cmd_queue, gui_state)
        
        if updated:
            running = _check_exit_condition(gui_state)
            
        # Redraw if updated or periodically for responsiveness
        now = time.time()
        if updated or (now - last_draw) >= DRAW_INTERVAL:
            _update_visualization(gui_state, fig, axes)
            last_draw = now

        time.sleep(GUI_SLEEP_INTERVAL)


def _process_gui_commands(cmd_queue: mp.Queue, gui_state: dict[str, Any]) -> bool:
    """Process all available commands from the command queue.
    
    Args:
        cmd_queue (mp.Queue): Command queue to process.
        gui_state (dict): GUI state to update.
        
    Returns:
        bool: True if any updates were processed.
    """
    updated = False
    
    try:
        while True:
            msg = _get_queue_message(cmd_queue)
            if not msg:
                break
                
            command = msg.get('cmd')
            if command == 'exit':
                gui_state['exit_requested'] = True
                updated = True
                break
            elif command in ['camera', 'camera_down', 'depth']:
                gui_state[f'{command}_image'] = msg.get('img')
                updated = True
            elif command == 'lidar':
                gui_state['lidar_data'] = msg.get('data')
                updated = True
            elif command == 'path':
                gui_state['paths'].append(msg.get('data'))
                if len(gui_state['paths']) > MAX_PATHS_STORED:
                    gui_state['paths'].pop(0)
                updated = True
            elif command == 'clear_paths':
                gui_state['paths'] = []
                updated = True
    except Exception:
        # Ignore queue polling errors for robustness
        pass
        
    return updated


def _get_queue_message(cmd_queue: mp.Queue) -> Optional[dict[str, Any]]:
    """Get a message from the command queue with fallback timeout.
    
    Args:
        cmd_queue (mp.Queue): Queue to get message from.
        
    Returns:
        dict or None: Message dictionary or None if no message available.
    """
    try:
        return cmd_queue.get_nowait()
    except Exception:
        try:
            return cmd_queue.get(timeout=0.01)
        except Exception:
            return None


def _check_exit_condition(gui_state: dict[str, Any]) -> bool:
    """Check if exit has been requested.
    
    Args:
        gui_state (dict): GUI state dictionary.
        
    Returns:
        bool: False if exit requested, True to continue running.
    """
    return not gui_state.get('exit_requested', False)


def _update_visualization(gui_state: dict[str, Any], fig: plt.Figure, axes: dict[str, plt.Axes]) -> None:
    """Update all visualization components.
    
    Args:
        gui_state (dict): Current GUI state with data.
        fig (plt.Figure): Matplotlib figure.
        axes (dict): Dictionary of matplotlib axes.
    """
    try:
        _update_camera_displays(gui_state, axes)
        _update_lidar_display(gui_state, axes['lidar'])
        
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
    except Exception as e:
        print(f"[viz proc] draw error: {e}")


def _update_camera_displays(gui_state: dict[str, Any], axes: dict[str, plt.Axes]) -> None:
    """Update all camera display axes.
    
    Args:
        gui_state (dict): GUI state with image data.
        axes (dict): Matplotlib axes dictionary.
    """
    camera_types = ['camera', 'camera_down', 'depth']
    
    for cam_type in camera_types:
        image_data = gui_state.get(f'{cam_type}_image')
        if image_data is not None:
            ax = axes[cam_type]
            ax.clear()
            ax.imshow(image_data)
            ax.set_title(cam_type.replace('_', ' ').title())
            ax.axis('off')


def _update_lidar_display(gui_state: dict[str, Any], lidar_ax: plt.Axes) -> None:
    """Update the lidar map display with all components.
    
    Args:
        gui_state (dict): GUI state with lidar data.
        lidar_ax (plt.Axes): Lidar map axis.
    """
    lidar_ax.clear()
    
    lidar_data = gui_state.get('lidar_data')
    if lidar_data:
        _draw_lidar_scan(lidar_ax, lidar_data)
        _draw_lidar_features(lidar_ax, lidar_data)
    
    _draw_paths(lidar_ax, gui_state.get('paths', []))
    _draw_drone_position(lidar_ax)
    _configure_lidar_axis(lidar_ax)


def _draw_lidar_scan(lidar_ax: plt.Axes, lidar_data: dict[str, Any]) -> None:
    """Draw the basic lidar scan points.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        lidar_data (dict): Lidar scan data.
    """
    try:
        ranges = lidar_data.get('ranges', [])
        angles = lidar_data.get('angles', [])
        
        if ranges and angles and len(ranges) == len(angles):
            xs = [r * np.cos(a) for r, a in zip(ranges, angles)]
            ys = [r * np.sin(a) for r, a in zip(ranges, angles)]
            lidar_ax.scatter(xs, ys, c='lightgray', s=2, alpha=0.5, label='Lidar scan')
    except Exception:
        pass


def _draw_lidar_features(lidar_ax: plt.Axes, lidar_data: dict[str, Any]) -> None:
    """Draw additional lidar features like room polygon and gaps.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        lidar_data (dict): Lidar feature data.
    """
    _draw_room_polygon(lidar_ax, lidar_data.get('room_polygon'))
    _draw_gaps(lidar_ax, lidar_data.get('gaps', []))
    _draw_scan_path(lidar_ax, lidar_data.get('scan_path'))
    _draw_lidar_waypoints(lidar_ax, lidar_data.get('waypoints', []))


def _draw_room_polygon(lidar_ax: plt.Axes, room_polygon) -> None:
    """Draw room boundary polygon if available.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        room_polygon: Room polygon object with exterior property.
    """
    if room_polygon is None:
        return
        
    try:
        if not getattr(room_polygon, 'is_empty', True):
            px, py = room_polygon.exterior.xy
            lidar_ax.fill(px, py, alpha=0.1, color='gray')
            lidar_ax.plot(px, py, 'k-', linewidth=1, alpha=0.5)
    except Exception:
        pass


def _draw_gaps(lidar_ax: plt.Axes, gaps: list) -> None:
    """Draw detected gaps in the environment.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        gaps (list): list of gap objects with center property.
    """
    try:
        for i, gap in enumerate(gaps):
            cx, cy = gap.center
            # центр гэпа
            lidar_ax.scatter(
                cx, cy, c='orange', s=20, marker='s',
                edgecolors='red', linewidths=1.5,
                label='Gap' if i == 0 else ''
            )

            # пробуем построить approach points
            try:
                p1, p2 = gap.find_approach_points(dist_from_center=2)
                lidar_ax.scatter(
                    [p1[0], p2[0]], [p1[1], p2[1]],
                    c='purple', s=20, marker='o',
                    edgecolors='black', linewidths=1.5,
                    label='Approach' if i == 0 else ''
                )
            except Exception as e:
                print(f"[WARN] Не удалось построить approach points для гэпа {i}: {e}")
    except Exception as e:
        print(f"[ERROR] Ошибка в _draw_gaps: {e}")


def _draw_scan_path(lidar_ax: plt.Axes, scan_path) -> None:
    """Draw the scanning path if available.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        scan_path: Path object with xy property.
    """
    if scan_path is None:
        return
        
    try:
        if not getattr(scan_path, 'is_empty', False):
            px, py = scan_path.xy
            lidar_ax.plot(px, py, 'b--', linewidth=1, alpha=0.5, label='Scan path')
    except Exception:
        pass


def _draw_lidar_waypoints(lidar_ax: plt.Axes, waypoints: list) -> None:
    """Draw waypoints associated with lidar data.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        waypoints (list): list of waypoint objects with x, y properties.
    """
    if not waypoints:
        return
        
    try:
        wx = [wp.x for wp in waypoints]
        wy = [wp.y for wp in waypoints]
        lidar_ax.scatter(wx, wy, c='cyan', s=30, marker='o', alpha=0.7)
    except Exception:
        pass


def _draw_paths(lidar_ax: plt.Axes, paths: list) -> None:
    """Draw all stored paths on the lidar map.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        paths (list): list of path tuples (path, waypoints, title, color).
    """
    try:
        for (path, wps, title, color) in paths:
            _draw_single_path(lidar_ax, path, wps, title, color)
    except Exception:
        pass


def _draw_single_path(lidar_ax: plt.Axes, path: list, waypoints: list, 
                     title: str, color: str) -> None:
    """Draw a single path with its waypoints.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        path (list): Path coordinates.
        waypoints (list): Associated waypoints.
        title (str): Path title for legend.
        color (str): Path color.
    """
    if path:
        parr = np.array(path)
        if parr.size:
            lidar_ax.plot(parr[:, 0], parr[:, 1], color=color, linewidth=2, 
                         label=title, alpha=0.8)
            _draw_path_markers(lidar_ax, parr, color)
    
    if waypoints:
        _draw_path_waypoints(lidar_ax, waypoints, color)


def _draw_path_markers(lidar_ax: plt.Axes, path_array: np.ndarray, color: str) -> None:
    """Draw start and end markers for a path.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        path_array (np.ndarray): Path coordinates as numpy array.
        color (str): Marker color.
    """
    # Start marker
    lidar_ax.scatter(path_array[0, 0], path_array[0, 1], c=color, s=100, 
                    marker='o', edgecolors='black', linewidths=2)
    # End marker
    lidar_ax.scatter(path_array[-1, 0], path_array[-1, 1], c=color, s=100, 
                    marker='*', edgecolors='black', linewidths=2)


def _draw_path_waypoints(lidar_ax: plt.Axes, waypoints: list, color: str) -> None:
    """Draw waypoints for a path with fallback for different waypoint formats.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
        waypoints (list): Waypoint objects or dictionaries.
        color (str): Waypoint color.
    """
    try:
        # Try waypoint objects first
        wpx = [wp.x for wp in waypoints]
        wpy = [wp.y for wp in waypoints]
        lidar_ax.scatter(wpx, wpy, c=color, s=40, marker='.', alpha=0.6)
    except Exception:
        try:
            # Fallback to dictionary format
            wpx = [w['x'] for w in waypoints]
            wpy = [w['y'] for w in waypoints]
            lidar_ax.scatter(wpx, wpy, c=color, s=40, marker='.', alpha=0.6)
        except Exception:
            pass


def _draw_drone_position(lidar_ax: plt.Axes) -> None:
    """Draw the drone position at origin.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to draw on.
    """
    lidar_ax.scatter(0, 0, c='blue', s=150, marker='^', label='Drone', zorder=10)


def _configure_lidar_axis(lidar_ax: plt.Axes) -> None:
    """Configure the lidar axis with proper settings and legend.
    
    Args:
        lidar_ax (plt.Axes): Lidar axis to configure.
    """
    lidar_ax.set_aspect('equal')
    lidar_ax.grid(True, alpha=0.3)
    lidar_ax.set_xlabel('X (m)')
    lidar_ax.set_ylabel('Y (m)')
    lidar_ax.set_title('Lidar Map & Path Planning')

    # Add legend if there are labeled items
    handles, labels = lidar_ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        lidar_ax.legend(by_label.values(), by_label.keys(), 
                       loc='upper right', fontsize=8)


def _cleanup_gui_resources(fig: plt.Figure) -> None:
    """Clean up GUI resources.
    
    Args:
        fig (plt.Figure): Figure to close.
    """
    try:
        plt.close(fig)
    except Exception:
        pass