#!/usr/bin/env python3

import threading
import time
import queue
from typing import Any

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

QR_COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]


class Visualizer:
    def __init__(self):
        self.running = False
        self._viz_proc = None
        self._proc_queue = None
        self._forwarder_thread = None
        self._mp_ctx = mp.get_context('spawn')
        
        self._setup_data_queues()
        self._initialize_data_storage()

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
        self._forwarder_thread = threading.Thread(target=self._forward_queues, daemon=True)
        self._forwarder_thread.start()

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        
        if self._forwarder_thread:
            self._forwarder_thread.join(timeout=1.0)
        
        if self._proc_queue:
            try:
                self._proc_queue.put_nowait({'cmd': 'exit'})
            except Exception:
                pass
        
        if self._viz_proc:
            try:
                self._viz_proc.join(timeout=1.0)
                if self._viz_proc.is_alive():
                    self._viz_proc.terminate()
            except Exception:
                pass
        
        print("Visualizer stopped")

    def update_camera(self, image: np.ndarray, qr_detections: list = None) -> None:
        if image is None:
            return
        processed = self._process_camera_image(image, qr_detections)
        self.camera_image = processed
        self._queue_update(processed, self.camera_queue)

    def update_camera_down(self, image: np.ndarray, qr_detections: list = None) -> None:
        if image is None:
            return
        processed = self._process_camera_down_image(image, qr_detections)
        self.camera_down_image = processed
        self._queue_update(processed, self.camera_down_queue)

    def update_depth(self, depth_image: np.ndarray) -> None:
        if depth_image is None:
            return
        depth_colormap = self._create_depth_colormap(depth_image)
        self.depth_image = depth_colormap
        self._queue_update(depth_colormap, self.depth_queue)

    def update_lidar(self, ranges: list[float], angles: list[float], gaps: list = None,
                     room_polygon=None, scan_path=None) -> None:
        if not ranges or not angles:
            return

        lidar_data = {
            'ranges': ranges,
            'angles': angles,
            'gaps': gaps or [],
            'room_polygon': room_polygon,
            'scan_path': scan_path,
        }
        self.lidar_data = lidar_data
        self._queue_update(lidar_data, self.lidar_queue)

    def add_path(self, path: list, title: str = "Path", color: str = 'green') -> None:
        if not path:
            return

        path_data = (path, title, color)
        self.paths.append(path_data)
        if len(self.paths) > MAX_PATHS_STORED:
            self.paths.pop(0)
        
        self._queue_update(path_data, self.path_queue)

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

    def _process_camera_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        processed = image.copy()
        if qr_detections:
            for data, points, _ in qr_detections:
                if points is not None:
                    self._draw_qr_detection(processed, data, points, (0, 255, 0))
        return processed
    
    def _process_camera_down_image(self, image: np.ndarray, qr_detections: list) -> np.ndarray:
        processed = image.copy()
        if qr_detections:
            for i, (data, points, _) in enumerate(qr_detections):
                if points is not None:
                    color = QR_COLORS[i % len(QR_COLORS)]
                    self._draw_qr_detection(processed, f"QR: {data}", points, color)
        return processed

    def _draw_qr_detection(self, image: np.ndarray, text: str, points: list, color: tuple[int, int, int]) -> None:
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [pts], True, color, 3)
        if pts.shape[0] > 0:
            x0, y0 = pts[0, 0]
            cv2.putText(image, text, (int(x0), int(y0) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
    def _create_depth_colormap(self, depth_image: np.ndarray) -> np.ndarray:
        valid_mask = np.isfinite(depth_image) & (depth_image > 0)
        
        if not np.any(valid_mask):
            processed = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
            cv2.putText(processed, "No valid depth data", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            return processed

        valid_depths = depth_image[valid_mask]
        min_depth, max_depth = np.min(valid_depths), np.max(valid_depths)

        depth_normalized = np.zeros_like(depth_image, dtype=np.uint8)
        if max_depth > min_depth:
            depth_normalized[valid_mask] = (
                (depth_image[valid_mask] - min_depth) / (max_depth - min_depth) * 255
            ).astype(np.uint8)
            
        processed = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        processed[~valid_mask] = [0, 0, 0]
        
        cv2.putText(processed, f"Range: {min_depth:.1f}-{max_depth:.1f}m",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return processed

    def _queue_update(self, data: Any, target_queue: queue.Queue) -> None:
        try:
            target_queue.put_nowait(data)
        except queue.Full:
            try:
                target_queue.get_nowait()
                target_queue.put_nowait(data)
            except Exception:
                pass

    def _forward_queues(self) -> None:
        while self.running:
            if not self._proc_queue:
                time.sleep(FORWARD_INTERVAL)
                continue
                
            sent_any = False
            
            # Forward camera updates
            try:
                img = self.camera_queue.get_nowait()
                self._proc_queue.put_nowait({'cmd': 'camera', 'img': cv2.cvtColor(img, cv2.COLOR_BGR2RGB)})
                sent_any = True
            except (queue.Empty, Exception):
                pass

            try:
                img2 = self.camera_down_queue.get_nowait()
                self._proc_queue.put_nowait({'cmd': 'camera_down', 'img': cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)})
                sent_any = True
            except (queue.Empty, Exception):
                pass

            # Forward depth updates
            try:
                depth_img = self.depth_queue.get_nowait()
                self._proc_queue.put_nowait({'cmd': 'depth', 'img': depth_img})
                sent_any = True
            except (queue.Empty, Exception):
                pass

            # Forward lidar updates
            try:
                lidar_data = self.lidar_queue.get_nowait()
                self._proc_queue.put_nowait({'cmd': 'lidar', 'data': lidar_data})
                sent_any = True
            except (queue.Empty, Exception):
                pass

            # Forward path updates
            try:
                while True:
                    path_data = self.path_queue.get_nowait()
                    self._proc_queue.put_nowait({'cmd': 'path', 'data': path_data})
                    sent_any = True
            except (queue.Empty, Exception):
                pass

            time.sleep(0.001 if sent_any else FORWARD_INTERVAL)

def _viz_process_main(cmd_queue: mp.Queue) -> None:
    try:
        plt.ion()
    except Exception:
        pass

    gui_state = {
        'camera_image': None,
        'camera_down_image': None,
        'depth_image': None,
        'lidar_data': None,
        'paths': []
    }
    
    fig, axes = _setup_figure()
    
    running = True
    last_draw = 0.0

    while running:
        updated = False
        
        # Process commands
        try:
            while True:
                try:
                    msg = cmd_queue.get_nowait()
                except:
                    try:
                        msg = cmd_queue.get(timeout=0.01)
                    except:
                        break
                
                cmd = msg.get('cmd')
                if cmd == 'exit':
                    running = False
                    break
                elif cmd in ['camera', 'camera_down', 'depth']:
                    gui_state[f'{cmd}_image'] = msg.get('img')
                    updated = True
                elif cmd == 'lidar':
                    gui_state['lidar_data'] = msg.get('data')
                    updated = True
                elif cmd == 'path':
                    gui_state['paths'].append(msg.get('data'))
                    if len(gui_state['paths']) > MAX_PATHS_STORED:
                        gui_state['paths'].pop(0)
                    updated = True
                elif cmd == 'clear_paths':
                    gui_state['paths'] = []
                    updated = True
        except Exception:
            pass
        
        # Update visualization
        now = time.time()
        if updated or (now - last_draw) >= DRAW_INTERVAL:
            _update_display(gui_state, fig, axes)
            last_draw = now

        time.sleep(GUI_SLEEP_INTERVAL)
    
    try:
        plt.close(fig)
    except Exception:
        pass


def _setup_figure():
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


def _update_display(gui_state, fig, axes):
    try:
        # Update camera displays
        for cam_type in ['camera', 'camera_down', 'depth']:
            image_data = gui_state.get(f'{cam_type}_image')
            if image_data is not None:
                ax = axes[cam_type]
                ax.clear()
                ax.imshow(image_data)
                ax.set_title(cam_type.replace('_', ' ').title())
                ax.axis('off')

        # Update lidar display
        lidar_ax = axes['lidar']
        lidar_ax.clear()
        
        lidar_data = gui_state.get('lidar_data')
        if lidar_data:
            # Draw lidar scan
            ranges = lidar_data.get('ranges', [])
            angles = lidar_data.get('angles', [])
            
            if ranges and angles and len(ranges) == len(angles):
                xs = [r * np.cos(a) for r, a in zip(ranges, angles)]
                ys = [r * np.sin(a) for r, a in zip(ranges, angles)]
                lidar_ax.scatter(xs, ys, c='lightgray', s=2, alpha=0.5, label='Lidar scan')

            # Draw room polygon
            room_polygon = lidar_data.get('room_polygon')
            if room_polygon and not getattr(room_polygon, 'is_empty', True):
                try:
                    px, py = room_polygon.exterior.xy
                    lidar_ax.fill(px, py, alpha=0.1, color='gray')
                    lidar_ax.plot(px, py, 'k-', linewidth=1, alpha=0.5)
                except Exception:
                    pass

            # Draw gaps
            gaps = lidar_data.get('gaps', [])
            for i, gap in enumerate(gaps):
                try:
                    cx, cy = gap.center
                    lidar_ax.scatter(cx, cy, c='orange', s=20, marker='s',
                                   edgecolors='red', linewidths=1.5,
                                   label='Gap' if i == 0 else '')
                    
                    # Draw approach points
                    try:
                        p1, p2 = gap.find_approach_points(dist_from_center=2)
                        lidar_ax.scatter([p1[0], p2[0]], [p1[1], p2[1]],
                                       c='purple', s=20, marker='o',
                                       edgecolors='black', linewidths=1.5,
                                       label='Approach' if i == 0 else '')
                    except Exception:
                        pass
                except Exception:
                    pass

            # Draw scan path
            scan_path = lidar_data.get('scan_path')
            if scan_path and not getattr(scan_path, 'is_empty', False):
                try:
                    px, py = scan_path.xy
                    lidar_ax.plot(px, py, 'b--', linewidth=1, alpha=0.5, label='Scan path')
                except Exception:
                    pass
        
        # Draw paths
        for (path, title, color) in gui_state.get('paths', []):
            if path:
                parr = np.array(path)
                if parr.size:
                    lidar_ax.plot(parr[:, 0], parr[:, 1], color=color, linewidth=2, 
                                 label=title, alpha=0.8)
                    # Start and end markers
                    lidar_ax.scatter(parr[0, 0], parr[0, 1], c=color, s=100, 
                                   marker='o', edgecolors='black', linewidths=2)
                    lidar_ax.scatter(parr[-1, 0], parr[-1, 1], c=color, s=100, 
                                   marker='*', edgecolors='black', linewidths=2)

        # Draw drone position
        lidar_ax.scatter(0, 0, c='blue', s=150, marker='^', label='Drone', zorder=10)

        # Configure axis
        lidar_ax.set_aspect('equal')
        lidar_ax.grid(True, alpha=0.3)
        lidar_ax.set_xlabel('X (m)')
        lidar_ax.set_ylabel('Y (m)')
        lidar_ax.set_title('Lidar Map & Path Planning')

        # Add legend
        handles, labels = lidar_ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            lidar_ax.legend(by_label.values(), by_label.keys(), 
                           loc='upper right', fontsize=8)
        
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
    except Exception as e:
        print(f"[viz proc] draw error: {e}")