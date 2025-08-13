#!/usr/bin/env python3
"""
Unified visualization system for drone sensors and planning

Modified to run GUI in a separate process to avoid Tk/Tcl timers conflicts
when the Visualizer is used from a multi-threaded program (like a drone loop).
"""

import threading
import queue
import time

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import multiprocessing as mp


class Visualizer:
    """
    Unified visualization for all drone sensors and planning systems.
    Shows cameras, depth, lidar map and paths in single window.

    Implementation detail:
    - The Visualizer maintains thread-local queues (queue.Queue) so existing code
      that calls update_camera/update_lidar etc does not change.
    - A background forwarder thread reads those local queues and forwards messages
      into a multiprocessing.Queue consumed by a separate GUI process which runs
      matplotlib (GUI) safely in its main thread.
    """

    def __init__(self):
        self.running = False
        self.viz_thread = None  # forwarding thread (in main process)
        self._viz_proc = None   # process running the GUI
        self._proc_queue = None

        # Data queues for thread-safe updates (thread-local; cheap, non-blocking)
        self.camera_queue = queue.Queue(maxsize=2)
        self.camera_down_queue = queue.Queue(maxsize=2)
        self.depth_queue = queue.Queue(maxsize=2)
        self.lidar_queue = queue.Queue(maxsize=2)
        self.path_queue = queue.Queue(maxsize=5)

        # Current data (kept in main process for possible sync / queries)
        self.camera_image = None
        self.camera_down_image = None
        self.depth_image = None
        self.lidar_data = None
        self.paths = []  # List of (path, waypoints, title, color)

        # Matplotlib setup (not used in main process now)
        self.fig = None
        self.axes = {}
        self.lidar_artists = {}

        # Forwarder control
        self._forwarder_thread = None
        self._forward_interval = 0.02  # 50 Hz forward attempt
        self._mp_ctx = mp.get_context('spawn')  # safer for GUI libs

    # -------------------------
    # Lifecycle
    # -------------------------
    def start(self):
        """Start visualization: spawn GUI process and forwarder thread"""
        if self.running:
            return
        self.running = True

        # create multiprocessing queue for communication to GUI proc
        self._proc_queue = self._mp_ctx.Queue(maxsize=10)

        # spawn GUI process
        self._viz_proc = self._mp_ctx.Process(
            target=_viz_process_main,
            args=(self._proc_queue,),
            daemon=True
        )
        self._viz_proc.start()

        # start forwarder thread (reads local thread queues and puts into proc queue)
        self._forwarder_thread = threading.Thread(target=self._forward_queues, daemon=True)
        self._forwarder_thread.start()

        print(f"Visualizer started (gui pid={self._viz_proc.pid if self._viz_proc else 'N/A'})")

    def stop(self):
        """Stop visualization: stop forwarder and terminate GUI process cleanly"""
        if not self.running:
            return
        self.running = False

        # wait forwarder to finish
        if self._forwarder_thread:
            self._forwarder_thread.join(timeout=1.0)

        # send exit command to GUI process and wait
        try:
            if self._proc_queue:
                # best-effort: do not block if queue full
                try:
                    self._proc_queue.put_nowait({'cmd': 'exit'})
                except Exception:
                    try:
                        self._proc_queue.put({'cmd': 'exit'}, timeout=0.5)
                    except Exception:
                        pass
            if self._viz_proc:
                self._viz_proc.join(timeout=1.0)
                if self._viz_proc.is_alive():
                    try:
                        self._viz_proc.terminate()
                    except Exception:
                        pass
        except Exception:
            pass

        # cleanup local windows (if any)
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        # keep API: close any local fig if created earlier (usually none)
        if self.fig:
            try:
                plt.close(self.fig)
            except Exception:
                pass

        print("Visualizer stopped")

    # -------------------------
    # Data API (unchanged)
    # -------------------------
    def update_camera(self, image: np.ndarray, qr_detections: list = None):
        """Update front camera view with optional QR detections"""
        if image is None:
            return

        # Draw QR detections if provided (in main process) — original behaviour
        if qr_detections:
            image = image.copy()
            for data, points, _ in qr_detections:
                if points is not None:
                    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(image, [pts], True, (0, 255, 0), 3)
                    if pts.shape[0] > 0:
                        x0, y0 = pts[0, 0]
                        cv2.putText(image, data, (int(x0), int(y0) - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # keep local reference (so main process can still query)
        self.camera_image = image

        # push into thread-local queue (non-blocking, drop oldest if full)
        try:
            self.camera_queue.put_nowait(image)
        except queue.Full:
            try:
                self.camera_queue.get_nowait()
                self.camera_queue.put_nowait(image)
            except Exception:
                pass

    def update_camera_down(self, image: np.ndarray, qr_detections: list = None):
        """Update bottom camera view with optional QR detections"""
        if image is None:
            return

        if qr_detections:
            image = image.copy()
            colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]
            for i, (data, points, _) in enumerate(qr_detections):
                if points is not None:
                    color = colors[i % len(colors)]
                    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(image, [pts], True, color, 3)
                    if pts.shape[0] > 0:
                        x0, y0 = pts[0, 0]
                        cv2.putText(image, f"QR: {data}", (int(x0), int(y0) - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        self.camera_down_image = image
        try:
            self.camera_down_queue.put_nowait(image)
        except queue.Full:
            try:
                self.camera_down_queue.get_nowait()
                self.camera_down_queue.put_nowait(image)
            except Exception:
                pass

    def update_depth(self, depth_image: np.ndarray):
        """Update depth camera view"""
        if depth_image is None:
            return

        # Convert depth to colormap (same logic as before)
        valid_mask = np.isfinite(depth_image) & (depth_image > 0)
        if np.any(valid_mask):
            depth_clean = depth_image.copy()
            depth_clean[~valid_mask] = 0

            valid_depths = depth_image[valid_mask]
            min_depth = np.min(valid_depths)
            max_depth = np.max(valid_depths)

            if max_depth > min_depth:
                depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)
                depth_normalized[valid_mask] = ((depth_clean[valid_mask] - min_depth) /
                                                (max_depth - min_depth) * 255).astype(np.uint8)
            else:
                depth_normalized = np.zeros_like(depth_clean, dtype=np.uint8)

            depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            depth_colormap[~valid_mask] = [0, 0, 0]
            cv2.putText(depth_colormap, f"Range: {min_depth:.1f}-{max_depth:.1f}m",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            depth_colormap = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
            cv2.putText(depth_colormap, "No valid depth data", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        self.depth_image = depth_colormap
        try:
            self.depth_queue.put_nowait(depth_colormap)
        except queue.Full:
            try:
                self.depth_queue.get_nowait()
                self.depth_queue.put_nowait(depth_colormap)
            except Exception:
                pass

    def update_lidar(self, ranges: list, angles: list, gaps: list = None,
                     room_polygon=None, scan_path=None, waypoints: list = None):
        """Update lidar map visualization"""
        if not ranges or not angles:
            return

        lidar_data = {
            'ranges': ranges,
            'angles': angles,
            'gaps': gaps or [],
            'room_polygon': room_polygon,
            'scan_path': scan_path,
            'waypoints': waypoints or []
        }

        self.lidar_data = lidar_data
        try:
            self.lidar_queue.put_nowait(lidar_data)
        except queue.Full:
            try:
                self.lidar_queue.get_nowait()
                self.lidar_queue.put_nowait(lidar_data)
            except Exception:
                pass

    def add_path(self, path: list, waypoints: list = None,
                 title: str = "Path", color: str = 'green'):
        """Add a path to be visualized on lidar map"""
        if not path:
            return

        path_data = (path, waypoints or [], title, color)
        self.paths.append(path_data)
        # keep only last 5 in main process memory
        if len(self.paths) > 5:
            self.paths.pop(0)

        try:
            self.path_queue.put_nowait(path_data)
        except queue.Full:
            try:
                self.path_queue.get_nowait()
                self.path_queue.put_nowait(path_data)
            except Exception:
                pass

    def clear_paths(self):
        """Clear all visualized paths"""
        self.paths = []
        while not self.path_queue.empty():
            try:
                self.path_queue.get_nowait()
            except Exception:
                break

    # -------------------------
    # Forwarder thread (main process): sends updates to GUI process
    # -------------------------
    def _forward_queues(self):
        """
        Forward items from local thread queues to the GUI process via multiprocessing.Queue.
        We convert them into a small message dict to minimize overhead.
        """
        if self._proc_queue is None:
            return

        last_send = 0.0
        # simple loop - keep running while self.running is True
        while self.running:
            sent_any = False
            try:
                # camera (prefer latest image)
                try:
                    img = self.camera_queue.get_nowait()
                    # convert to RGB for matplotlib display (child process will expect RGB)
                    self._proc_queue.put_nowait({'cmd': 'camera', 'img': cv2.cvtColor(img, cv2.COLOR_BGR2RGB)})
                    sent_any = True
                except queue.Empty:
                    pass
                except Exception:
                    pass

                # camera_down
                try:
                    img2 = self.camera_down_queue.get_nowait()
                    self._proc_queue.put_nowait({'cmd': 'camera_down', 'img': cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)})
                    sent_any = True
                except queue.Empty:
                    pass
                except Exception:
                    pass

                # depth
                try:
                    d = self.depth_queue.get_nowait()
                    # depth already converted to color image earlier
                    self._proc_queue.put_nowait({'cmd': 'depth', 'img': d})
                    sent_any = True
                except queue.Empty:
                    pass
                except Exception:
                    pass

                # lidar
                try:
                    ld = self.lidar_queue.get_nowait()
                    self._proc_queue.put_nowait({'cmd': 'lidar', 'data': ld})
                    sent_any = True
                except queue.Empty:
                    pass
                except Exception:
                    pass

                # paths (may contain WayPoint objects) - forward as-is (pickle must succeed)
                try:
                    while True:
                        p = self.path_queue.get_nowait()
                        self._proc_queue.put_nowait({'cmd': 'path', 'data': p})
                        sent_any = True
                except queue.Empty:
                    pass
                except Exception:
                    pass

            except Exception:
                # swallow — do not crash main mission loop due to visualizer
                pass

            # throttle loop a bit to avoid busy-waiting
            if not sent_any:
                time.sleep(self._forward_interval)
            else:
                # give small breathing to queue consumers
                time.sleep(0.001)

    # -------------------------------------------------------------------------
    # NOTE: original _viz_loop/_setup_figure/_update_* methods are intentionally
    # kept in the GUI process (see _viz_process_main below) — we don't run them
    # in the main thread anymore.
    # -------------------------------------------------------------------------


# -------------------------
# GUI process entry point
# -------------------------
def _viz_process_main(cmd_queue: mp.Queue):
    """
    This function runs in a separate process. It receives dict messages from the main
    process and draws the unified visualization using matplotlib in its own main thread.
    Accepted messages:
      {'cmd':'camera', 'img': numpy_rgb_array}
      {'cmd':'camera_down', 'img': numpy_rgb_array}
      {'cmd':'depth', 'img': numpy_bgr_array}
      {'cmd':'lidar', 'data': lidar_data_dict}
      {'cmd':'path', 'data': path_tuple}
      {'cmd':'exit'}
    """
    # Import GUI toolkit here (in child process). Avoid setting Agg backend.
    # matplotlib.use(...) can be set here if desired.
    try:
        plt.ion()
    except Exception:
        pass

    # internal buffers
    camera_image = None
    camera_down_image = None
    depth_image = None
    lidar_data = None
    paths = []

    # Setup figure and axes (same layout as original)
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Drone Sensor Visualization', fontsize=16)
    gs = gridspec.GridSpec(2, 3, figure=fig)

    ax_camera = fig.add_subplot(gs[0, 0])
    ax_camera.set_title('Front Camera')
    ax_camera.axis('off')

    ax_camera_down = fig.add_subplot(gs[0, 1])
    ax_camera_down.set_title('Bottom Camera')
    ax_camera_down.axis('off')

    ax_depth = fig.add_subplot(gs[0, 2])
    ax_depth.set_title('Depth Camera')
    ax_depth.axis('off')

    ax_lidar = fig.add_subplot(gs[1, :])
    ax_lidar.set_title('Lidar Map & Path Planning')
    ax_lidar.set_xlabel('X (m)')
    ax_lidar.set_ylabel('Y (m)')
    ax_lidar.set_aspect('equal')
    ax_lidar.grid(True, alpha=0.3)

    plt.tight_layout()

    running = True
    last_draw = 0.0
    draw_interval = 0.05  # aim ~20 FPS (depending on incoming updates)

    while running:
        updated = False
        # collect all available commands quickly (non-blocking style)
        try:
            while True:
                try:
                    msg = cmd_queue.get_nowait()
                except Exception:
                    # If mp.Queue raises, try small timeout get
                    try:
                        msg = cmd_queue.get(timeout=0.01)
                    except Exception:
                        msg = None

                if not msg:
                    break

                c = msg.get('cmd')
                if c == 'exit':
                    running = False
                    break
                elif c == 'camera':
                    camera_image = msg.get('img')  # expected RGB
                    updated = True
                elif c == 'camera_down':
                    camera_down_image = msg.get('img')
                    updated = True
                elif c == 'depth':
                    depth_image = msg.get('img')
                    updated = True
                elif c == 'lidar':
                    lidar_data = msg.get('data')
                    updated = True
                elif c == 'path':
                    paths.append(msg.get('data'))
                    # keep last 5
                    if len(paths) > 5:
                        paths.pop(0)
                    updated = True
                else:
                    # ignore unknown
                    pass
        except Exception:
            # ignore queue polling errors (robustness)
            pass

        # redraw if updated or periodically to keep GUI responsive
        now = time.time()
        if updated or (now - last_draw) >= draw_interval:
            try:
                # --- Cameras ---
                if camera_image is not None:
                    ax_camera.clear()
                    ax_camera.imshow(camera_image)
                    ax_camera.set_title('Front Camera')
                    ax_camera.axis('off')

                if camera_down_image is not None:
                    ax_camera_down.clear()
                    ax_camera_down.imshow(camera_down_image)
                    ax_camera_down.set_title('Bottom Camera')
                    ax_camera_down.axis('off')

                if depth_image is not None:
                    ax_depth.clear()
                    ax_depth.imshow(depth_image)
                    ax_depth.set_title('Depth Camera')
                    ax_depth.axis('off')

                # --- LIDAR / Paths ---
                ax_lidar.clear()
                # draw lidar scan
                if lidar_data:
                    try:
                        ranges = lidar_data.get('ranges', [])
                        angles = lidar_data.get('angles', [])
                        if ranges and angles and len(ranges) == len(angles):
                            xs = [r * np.cos(a) for r, a in zip(ranges, angles)]
                            ys = [r * np.sin(a) for r, a in zip(ranges, angles)]
                            ax_lidar.scatter(xs, ys, c='lightgray', s=2, alpha=0.5, label='Lidar scan')
                    except Exception:
                        pass

                    # room polygon
                    room_poly = lidar_data.get('room_polygon')
                    if room_poly is not None:
                        try:
                            if not room_poly.is_empty:
                                px, py = room_poly.exterior.xy
                                ax_lidar.fill(px, py, alpha=0.1, color='gray')
                                ax_lidar.plot(px, py, 'k-', linewidth=1, alpha=0.5)
                        except Exception:
                            pass

                    # gaps
                    gaps = lidar_data.get('gaps', [])
                    try:
                        for i, gap in enumerate(gaps):
                            cx, cy = gap.center
                            ax_lidar.scatter(cx, cy, c='orange', s=100, marker='s',
                                             edgecolors='red', linewidths=2, label='Gap' if i == 0 else '')
                    except Exception:
                        pass

                    # scan_path
                    scan_path = lidar_data.get('scan_path')
                    try:
                        if scan_path is not None and not getattr(scan_path, 'is_empty', False):
                            px, py = scan_path.xy
                            ax_lidar.plot(px, py, 'b--', linewidth=1, alpha=0.5, label='Scan path')
                    except Exception:
                        pass

                    # waypoints from lidar update
                    try:
                        waypoints = lidar_data.get('waypoints', [])
                        if waypoints:
                            wx = [wp.x for wp in waypoints]
                            wy = [wp.y for wp in waypoints]
                            ax_lidar.scatter(wx, wy, c='cyan', s=30, marker='o', alpha=0.7)
                    except Exception:
                        pass

                # draw additional paths forwarded from main process
                try:
                    for (path, wps, title, color) in paths:
                        if path:
                            parr = np.array(path)
                            if parr.size:
                                ax_lidar.plot(parr[:, 0], parr[:, 1], color=color, linewidth=2, label=title, alpha=0.8)
                                ax_lidar.scatter(parr[0, 0], parr[0, 1], c=color, s=100, marker='o', edgecolors='black', linewidths=2)
                                ax_lidar.scatter(parr[-1, 0], parr[-1, 1], c=color, s=100, marker='*', edgecolors='black', linewidths=2)
                        if wps:
                            try:
                                wpx = [wp.x for wp in wps]
                                wpy = [wp.y for wp in wps]
                                ax_lidar.scatter(wpx, wpy, c=color, s=40, marker='.', alpha=0.6)
                            except Exception:
                                # fallback: if wps are already simple dicts
                                try:
                                    wpx = [w['x'] for w in wps]
                                    wpy = [w['y'] for w in wps]
                                    ax_lidar.scatter(wpx, wpy, c=color, s=40, marker='.', alpha=0.6)
                                except Exception:
                                    pass
                except Exception:
                    pass

                # draw drone origin
                ax_lidar.scatter(0, 0, c='blue', s=150, marker='^', label='Drone', zorder=10)

                # axes config
                ax_lidar.set_aspect('equal')
                ax_lidar.grid(True, alpha=0.3)
                ax_lidar.set_xlabel('X (m)')
                ax_lidar.set_ylabel('Y (m)')
                ax_lidar.set_title('Lidar Map & Path Planning')

                handles, labels = ax_lidar.get_legend_handles_labels()
                by_label = dict(zip(labels, handles))
                if by_label:
                    ax_lidar.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=8)

                fig.canvas.draw_idle()
                fig.canvas.flush_events()
            except Exception as e:
                # non-fatal drawing exception: print and continue
                print(f"[viz proc] draw error: {e}")

            last_draw = now

        # small sleep to keep CPU reasonable and GUI responsive
        time.sleep(0.01)

    # cleanup
    try:
        plt.close(fig)
    except Exception:
        pass
