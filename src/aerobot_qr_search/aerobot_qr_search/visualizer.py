#!/usr/bin/env python3

import atexit
import signal
import threading
import weakref
from datetime import datetime
from pathlib import Path
import queue
import time
from typing import Any, Optional

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import multiprocessing as mp
import numpy as np

DEFAULT_QUEUE_SIZE = 2
PATH_QUEUE_SIZE = 5
MAX_PATHS_STORED = 5
FORWARD_INTERVAL = 0.02
DRAW_INTERVAL = 0.03
GUI_SLEEP_INTERVAL = 0.01
FORWARDER_SLEEP_INTERVAL = 0.001

QR_COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]


class Visualizer:
    def __init__(self):
        self.recording = False
        self.record_dir = None
        self.video_writers = {}
        self.fps = 10.0
        self.frame_size = (640, 480)
        self._recording_lock = threading.Lock()
        self._frame_count = {}

        self.running = False
        self.viz_thread = None
        self._viz_proc = None
        self._proc_queue = None

        self._setup_data_queues()
        self._initialize_data_storage()
        
        self.fig = None
        self.axes = {}
        self.lidar_artists = {}

        self._forwarder_thread = None
        self._forward_interval = FORWARD_INTERVAL
        self._mp_ctx = mp.get_context('spawn')

        atexit.register(self._cleanup_recording)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        Visualizer._instances = getattr(Visualizer, '_instances', [])
        Visualizer._instances.append(weakref.ref(self))

    def _signal_handler(self, signum, frame):
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [INFO] Received signal {signum}, cleaning up...")
        self._cleanup_recording()

    def _cleanup_recording(self):
        with self._recording_lock:
            if self.recording and self.video_writers:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [INFO] Emergency recording cleanup...")
                try:
                    for name, writer in self.video_writers.items():
                        if writer is not None:
                            print(f"[INFO] Closing video writer: {name}")
                            writer.release()
                    self.video_writers.clear()
                    self.recording = False
                    print(f"[INFO] Recording saved to: {self.record_dir}")
                except Exception as e:
                    print(f"[ERROR] Cleanup error: {e}")

    def _setup_data_queues(self) -> None:
        self.camera_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.camera_down_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.depth_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.lidar_queue = queue.Queue(maxsize=DEFAULT_QUEUE_SIZE)
        self.path_queue = queue.Queue(maxsize=PATH_QUEUE_SIZE)

    def _initialize_data_storage(self) -> None:
        self.camera_image = None
        self.camera_down_image = None
        self.depth_image = None
        self.lidar_data = None
        self.paths = []

    def toggle_recording(self) -> bool:
        if self.recording:
            return not self.stop_recording()
        else:
            return self.start_recording()

    def is_recording(self) -> bool:
        return self.recording

    def start_recording(self, fps: float = 30.0) -> bool:
        with self._recording_lock:
            if self.recording:
                print("Recording already in progress")
                return False
        
            try:
                # Find aerobot_qr_search package directory
                current_path = Path(__file__).resolve()
                
                # Look for src/aerobot_qr_search in the path hierarchy
                package_dir = None
                for parent in current_path.parents:
                    potential_package = parent / "src" / "aerobot_qr_search"
                    if potential_package.exists() and potential_package.is_dir():
                        package_dir = potential_package
                        break
                
                # Fallback: try to find it differently
                if package_dir is None:
                    for parent in current_path.parents:
                        if parent.name == "aerobot_qr_search" and (parent.parent.name == "src" or "aerobot_qr_search" in str(parent)):
                            package_dir = parent
                            break
                
                # Final fallback to current directory
                if package_dir is None:
                    package_dir = Path.cwd()
                    print(f"[WARN] Could not find aerobot_qr_search package, using: {package_dir}")
                
                # Create replay directory in package
                replay_dir = package_dir / "replay"
                replay_dir.mkdir(exist_ok=True)
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.record_dir = replay_dir / timestamp
                self.record_dir.mkdir(exist_ok=True)
                
                self.fps = fps
                self.recording = True
                self._frame_count = {}
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [INFO] Recording started: {self.record_dir}")
                return True
                
            except Exception as e:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [ERROR] Failed to start recording: {e}")
                return False

    def stop_recording(self) -> bool:
        with self._recording_lock:
            if not self.recording:
                print("No recording in progress")
                return False
        
            try:
                for name, writer in self.video_writers.items():
                    if writer is not None:
                        print(f"[INFO] Closing video writer: {name}")
                        writer.release()
                
                self.video_writers.clear()
                self.recording = False
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [INFO] Recording stopped: {self.record_dir}")
                return True
                
            except Exception as e:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [ERROR] Failed to stop recording: {e}")
                return False

    def _get_video_writer(self, name: str, frame_shape: tuple) -> cv2.VideoWriter:
        if name not in self.video_writers:
            if not self.recording or not self.record_dir:
                return None
                
            video_path = self.record_dir / f"{name}.mp4"
            height, width = frame_shape[:2]
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                str(video_path), 
                fourcc, 
                self.fps, 
                (width, height)
            )
            
            if not writer.isOpened():
                print(f"[ERROR] Failed to create video writer for {name}")
                return None
                
            self.video_writers[name] = writer
            print(f"[INFO] Created video writer: {video_path}")
        
        return self.video_writers[name]

    def _record_frame(self, name: str, frame: np.ndarray) -> None:
        if not self.recording or frame is None:
            return
        
        with self._recording_lock:
            if not self.recording:
                return
                
            try:
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    record_frame = frame.copy()
                    
                    if name in ['depth', 'lidar']:
                        record_frame = cv2.cvtColor(record_frame, cv2.COLOR_RGB2BGR)
                else:
                    print(f"[WARN] Invalid frame format for {name}: {frame.shape}")
                    return
                
                writer = self._get_video_writer(name, record_frame.shape)
                if writer is not None:
                    writer.write(record_frame)
                    
                    if not hasattr(self, '_frame_count'):
                        self._frame_count = {}
                    self._frame_count[name] = self._frame_count.get(name, 0) + 1
                    
                    if self._frame_count[name] % 60 == 0:
                        print(f"[DEBUG] Flushing {name} video after {self._frame_count[name]} frames")
                        old_writer = self.video_writers[name]
                        old_writer.release()
                        
                        video_path = self.record_dir / f"{name}.mp4"
                        height, width = record_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        
                        new_writer = cv2.VideoWriter(
                            str(video_path), 
                            fourcc, 
                            self.fps, 
                            (width, height),
                            isColor=True
                        )
                        
                        if new_writer.isOpened():
                            self.video_writers[name] = new_writer
                        else:
                            print(f"[ERROR] Failed to reopen video writer for {name}")
                            del self.video_writers[name]
                    
            except Exception as e:
                print(f"[ERROR] Failed to record frame for {name}: {e}")

    def start(self) -> None:
        if self.running:
            return
            
        self.running = True
        self._start_gui_process()
        self._start_forwarder_thread()
        print(f"Visualizer started (gui pid={self._viz_proc.pid if self._viz_proc else 'N/A'})")

    def _start_gui_process(self) -> None:
        self._proc_queue = self._mp_ctx.Queue(maxsize=10)
        self._viz_proc = self._mp_ctx.Process(
            target=_viz_process_main,
            args=(self._proc_queue,),
            daemon=True
        )
        self._viz_proc.start()

    def _start_forwarder_thread(self) -> None:
        self._forwarder_thread = threading.Thread(
            target=self._forward_queues, 
            daemon=True
        )
        self._forwarder_thread.start()

    def stop(self) -> None:
        if not self.running:
            return
            
        self.running = False
        self._stop_forwarder_thread()
        self._stop_gui_process()
        self._cleanup_resources()
        print("Visualizer stopped")

    def _stop_forwarder_thread(self) -> None:
        if self._forwarder_thread:
            self._forwarder_thread.join(timeout=1.0)

    def _stop_gui_process(self) -> None:
        self._send_exit_command()
        self._wait_for_process_termination()

    def _send_exit_command(self) -> None:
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
        if not self._viz_proc:
            return
            
        try:
            self._viz_proc.join(timeout=1.0)
            if self._viz_proc.is_alive():
                self._viz_proc.terminate()
        except Exception:
            pass

    def _cleanup_resources(self) -> None:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        if self.fig:
            try:
                plt.close(self.fig)
            except Exception:
                pass

    def update_camera(self, image: np.ndarray, qr_detections: list = None) -> None:
        if image is None:
            return

        processed_image = self._process_camera_image(image, qr_detections)
        self.camera_image = processed_image
        self._queue_camera_update(processed_image, self.camera_queue)

    def update_camera_down(self, image: np.ndarray, qr_detections: list = None) -> None:
        if image is None:
            return

        processed_image = self._process_camera_down_image(image, qr_detections)
        self.camera_down_image = processed_image
        self._queue_camera_update(processed_image, self.camera_down_queue)

    def _process_camera_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        if not qr_detections:
            processed = image.copy()
        else:
            processed = image.copy()
            for data, points, _ in qr_detections:
                if points is not None:
                    self._draw_qr_detection(processed, data, points, (0, 255, 0))
        
        self._record_frame('camera', processed)
        return processed
    
    def _process_camera_down_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        if not qr_detections:
            processed = image.copy()
        else:
            processed = image.copy()
            for i, (data, points, _) in enumerate(qr_detections):
                if points is not None:
                    color = QR_COLORS[i % len(QR_COLORS)]
                    self._draw_qr_detection(processed, f"QR: {data}", points, color)
        
        self._record_frame('camera_down', processed)
        return processed

    def _draw_qr_detection(self, image: np.ndarray, text: str, points: list, color: tuple[int, int, int]) -> None:
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [pts], True, color, 3)
        
        if pts.shape[0] > 0:
            x0, y0 = pts[0, 0]
            cv2.putText(image, text, (int(x0), int(y0) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def _queue_camera_update(self, image: np.ndarray, target_queue: queue.Queue) -> None:
        try:
            target_queue.put_nowait(image)
        except queue.Full:
            try:
                target_queue.get_nowait()
                target_queue.put_nowait(image)
            except Exception:
                pass

    def update_depth(self, depth_image: np.ndarray) -> None:
        if depth_image is None:
            return

        depth_colormap = self._create_depth_colormap(depth_image)
        self.depth_image = depth_colormap
        self._queue_camera_update(depth_colormap, self.depth_queue)

    def _create_depth_colormap(self, depth_image: np.ndarray) -> np.ndarray:
        valid_mask = np.isfinite(depth_image) & (depth_image > 0)
        
        if not np.any(valid_mask):
            processed = self._create_no_depth_image(depth_image.shape)
        else:
            valid_depths = depth_image[valid_mask]
            min_depth = np.min(valid_depths)
            max_depth = np.max(valid_depths)

            depth_normalized = self._normalize_depth_values(depth_image, valid_mask, min_depth, max_depth)
            processed = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            processed[~valid_mask] = [0, 0, 0]
            
            self._add_depth_range_text(processed, min_depth, max_depth)
        
        self._record_frame('depth', processed)
        return processed

    def _normalize_depth_values(self, depth_clean: np.ndarray, valid_mask: np.ndarray, 
                               min_depth: float, max_depth: float) -> np.ndarray:
        depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)
        
        if max_depth > min_depth:
            depth_normalized[valid_mask] = (
                (depth_clean[valid_mask] - min_depth) / (max_depth - min_depth) * 255
            ).astype(np.uint8)
            
        return depth_normalized

    def _create_no_depth_image(self, shape: tuple[int, int]) -> np.ndarray:
        no_depth_image = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
        cv2.putText(no_depth_image, "No valid depth data", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return no_depth_image

    def _add_depth_range_text(self, image: np.ndarray, min_depth: float, max_depth: float) -> None:
        cv2.putText(image, f"Range: {min_depth:.1f}-{max_depth:.1f}m",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def update_lidar(self, ranges: list[float], angles: list[float], gaps: list = None,
                     room_polygon=None, scan_path=None) -> None:
        if not ranges or not angles:
            return

        lidar_data = self._create_lidar_data_dict(ranges, angles, gaps, room_polygon, scan_path)
        self.lidar_data = lidar_data
        self._queue_lidar_update(lidar_data)

    def _create_lidar_data_dict(self, ranges: list[float], angles: list[float], gaps: list,
                               room_polygon, scan_path) -> dict[str, Any]:
        return {
            'ranges': ranges,
            'angles': angles,
            'gaps': gaps or [],
            'room_polygon': room_polygon,
            'scan_path': scan_path,
        }

    def _queue_lidar_update(self, lidar_data: dict[str, Any]) -> None:
        try:
            self.lidar_queue.put_nowait(lidar_data)
        except queue.Full:
            try:
                self.lidar_queue.get_nowait()
                self.lidar_queue.put_nowait(lidar_data)
            except Exception:
                pass

    def add_path(self, path: list, title: str = "Path", color: str = 'green') -> None:
        if not path:
            return

        path_data = (path, title, color)
        self._store_path_data(path_data)
        self._queue_path_update(path_data)

    def _store_path_data(self, path_data: tuple) -> None:
        self.paths.append(path_data)
        if len(self.paths) > MAX_PATHS_STORED:
            self.paths.pop(0)

    def _queue_path_update(self, path_data: tuple) -> None:
        try:
            self.path_queue.put_nowait(path_data)
        except queue.Full:
            try:
                self.path_queue.get_nowait()
                self.path_queue.put_nowait(path_data)
            except Exception:
                pass

    def clear_paths(self) -> None:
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

    def _forward_queues(self) -> None:
        if self._proc_queue is None:
            return

        while self.running:
            sent_any = self._process_all_queue_updates()
            self._throttle_forwarder_loop(sent_any)

    def _process_all_queue_updates(self) -> bool:
        sent_any = False
        try:
            sent_any |= self._forward_camera_updates()
            sent_any |= self._forward_depth_updates()
            sent_any |= self._forward_lidar_updates()
            sent_any |= self._forward_path_updates()
        except Exception:
            pass
        return sent_any

    def _forward_camera_updates(self) -> bool:
        sent_any = False
        
        try:
            img = self.camera_queue.get_nowait()
            self._proc_queue.put_nowait({
                'cmd': 'camera', 
                'img': cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            })
            sent_any = True
        except (queue.Empty, Exception):
            pass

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
        try:
            depth_img = self.depth_queue.get_nowait()
            self._proc_queue.put_nowait({'cmd': 'depth', 'img': depth_img})
            return True
        except (queue.Empty, Exception):
            return False

    def _forward_lidar_updates(self) -> bool:
        try:
            lidar_data = self.lidar_queue.get_nowait()
            self._proc_queue.put_nowait({'cmd': 'lidar', 'data': lidar_data})
            return True
        except (queue.Empty, Exception):
            return False

    def _forward_path_updates(self) -> bool:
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
        if not sent_any:
            time.sleep(self._forward_interval)
        else:
            time.sleep(FORWARDER_SLEEP_INTERVAL)

    def __del__(self):
        try:
            self._cleanup_recording()
        except:
            pass


def _viz_process_main(cmd_queue: mp.Queue) -> None:
    try:
        plt.ion()
    except Exception:
        pass

    gui_state = _initialize_gui_state()
    fig, axes = _setup_matplotlib_figure()
    
    _run_gui_main_loop(cmd_queue, gui_state, fig, axes)
    
    _cleanup_gui_resources(fig)


def _initialize_gui_state() -> dict[str, Any]:
    return {
        'camera_image': None,
        'camera_down_image': None,
        'depth_image': None,
        'lidar_data': None,
        'paths': []
    }


def _setup_matplotlib_figure() -> tuple[plt.Figure, dict[str, plt.Axes]]:
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Drone Sensor Visualization', fontsize=16)
    gs = gridspec.GridSpec(2, 3, figure=fig)

    axes = {
        'camera': fig.add_subplot(gs[0, 0]),
        'camera_down': fig.add_subplot(gs[0, 1]),
        'depth': fig.add_subplot(gs[0, 2]),
        'lidar': fig.add_subplot(gs[1, :])
    }

    for ax_name in ['camera', 'camera_down', 'depth']:
        axes[ax_name].set_title(ax_name.replace('_', ' ').title())
        axes[ax_name].axis('off')

    axes['lidar'].set_title('Lidar Map & Path Planning')
    axes['lidar'].set_xlabel('X (m)')
    axes['lidar'].set_ylabel('Y (m)')
    axes['lidar'].set_aspect('equal')
    axes['lidar'].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, axes


def _run_gui_main_loop(cmd_queue: mp.Queue, gui_state: dict[str, Any], 
                      fig: plt.Figure, axes: dict[str, plt.Axes]) -> None:
    running = True
    last_draw = 0.0

    while running:
        updated = _process_gui_commands(cmd_queue, gui_state)
        
        if updated:
            running = _check_exit_condition(gui_state)
            
        now = time.time()
        if updated or (now - last_draw) >= DRAW_INTERVAL:
            _update_visualization(gui_state, fig, axes)
            last_draw = now

        time.sleep(GUI_SLEEP_INTERVAL)


def _process_gui_commands(cmd_queue: mp.Queue, gui_state: dict[str, Any]) -> bool:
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
        pass
        
    return updated


def _get_queue_message(cmd_queue: mp.Queue) -> Optional[dict[str, Any]]:
    try:
        return cmd_queue.get_nowait()
    except Exception:
        try:
            return cmd_queue.get(timeout=0.01)
        except Exception:
            return None


def _check_exit_condition(gui_state: dict[str, Any]) -> bool:
    return not gui_state.get('exit_requested', False)


def _update_visualization(gui_state: dict[str, Any], fig: plt.Figure, axes: dict[str, plt.Axes]) -> None:
    try:
        _update_camera_displays(gui_state, axes)
        _update_lidar_display(gui_state, axes['lidar'])
        
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
    except Exception as e:
        print(f"[viz proc] draw error: {e}")


def _update_camera_displays(gui_state: dict[str, Any], axes: dict[str, plt.Axes]) -> None:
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
    lidar_ax.clear()
    
    lidar_data = gui_state.get('lidar_data')
    if lidar_data:
        _draw_lidar_scan(lidar_ax, lidar_data)
        _draw_lidar_features(lidar_ax, lidar_data)
    
    _draw_paths(lidar_ax, gui_state.get('paths', []))
    _draw_drone_position(lidar_ax)
    _configure_lidar_axis(lidar_ax)


def _draw_lidar_scan(lidar_ax: plt.Axes, lidar_data: dict[str, Any]) -> None:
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
    _draw_room_polygon(lidar_ax, lidar_data.get('room_polygon'))
    _draw_gaps(lidar_ax, lidar_data.get('gaps', []))
    _draw_scan_path(lidar_ax, lidar_data.get('scan_path'))


def _draw_room_polygon(lidar_ax: plt.Axes, room_polygon) -> None:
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
    try:
        for i, gap in enumerate(gaps):
            cx, cy = gap.center
            lidar_ax.scatter(
                cx, cy, c='orange', s=20, marker='s',
                edgecolors='red', linewidths=1.5,
                label='Gap' if i == 0 else ''
            )

            try:
                p1, p2 = gap.find_approach_points(dist_from_center=2)
                lidar_ax.scatter(
                    [p1[0], p2[0]], [p1[1], p2[1]],
                    c='purple', s=20, marker='o',
                    edgecolors='black', linewidths=1.5,
                    label='Approach' if i == 0 else ''
                )
            except Exception:
                pass
    except Exception:
        pass


def _draw_scan_path(lidar_ax: plt.Axes, scan_path) -> None:
    if scan_path is None:
        return
        
    try:
        if not getattr(scan_path, 'is_empty', False):
            px, py = scan_path.xy
            lidar_ax.plot(px, py, 'b--', linewidth=1, alpha=0.5, label='Scan path')
    except Exception:
        pass


def _draw_paths(lidar_ax: plt.Axes, paths: list) -> None:
    try:
        for (path, title, color) in paths:
            _draw_single_path(lidar_ax, path, title, color)
    except Exception:
        pass


def _draw_single_path(lidar_ax: plt.Axes, path: list, title: str, color: str) -> None:
    if path:
        parr = np.array(path)
        if parr.size:
            lidar_ax.plot(parr[:, 0], parr[:, 1], color=color, linewidth=2, 
                         label=title, alpha=0.8)
            _draw_path_markers(lidar_ax, parr, color)


def _draw_path_markers(lidar_ax: plt.Axes, path_array: np.ndarray, color: str) -> None:
    lidar_ax.scatter(path_array[0, 0], path_array[0, 1], c=color, s=100, 
                    marker='o', edgecolors='black', linewidths=2)
    lidar_ax.scatter(path_array[-1, 0], path_array[-1, 1], c=color, s=100, 
                    marker='*', edgecolors='black', linewidths=2)


def _draw_drone_position(lidar_ax: plt.Axes) -> None:
    lidar_ax.scatter(0, 0, c='blue', s=150, marker='^', label='Drone', zorder=10)


def _configure_lidar_axis(lidar_ax: plt.Axes) -> None:
    lidar_ax.set_aspect('equal')
    lidar_ax.grid(True, alpha=0.3)
    lidar_ax.set_xlabel('X (m)')
    lidar_ax.set_ylabel('Y (m)')
    lidar_ax.set_title('Lidar Map & Path Planning')

    handles, labels = lidar_ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        lidar_ax.legend(by_label.values(), by_label.keys(), 
                       loc='upper right', fontsize=8)


def _cleanup_gui_resources(fig: plt.Figure) -> None:
    try:
        plt.close(fig)
    except Exception:
        pass