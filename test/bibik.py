#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enhanced_qr_detector_optimized.py

Enhanced QR detector with benchmarking and optimization:
- Benchmark mode to test pyzbar alone vs filters
- Performance analysis for filter combinations
- Automatic filter selection based on speed/accuracy tradeoff
"""

import cv2
import numpy as np
import math
import glob
import argparse
import csv
import time
import json
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import multiprocessing as mp
from functools import partial

# External decoder
try:
    from pyzbar.pyzbar import decode as zbar_decode
    HAS_PYZBAR = True
except ImportError:
    HAS_PYZBAR = False
    print("Warning: pyzbar not available. Using OpenCV only.")

# -------------------------
# Enhanced Detection Functions
# -------------------------

def validate_qr_shape(pts):
    """Check if detected shape is roughly square"""
    if len(pts) < 4:
        return False
    
    pts = np.array(pts).reshape(-1, 2)
    
    # Calculate side lengths
    sides = []
    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i+1)%4]
        sides.append(np.linalg.norm(p2 - p1))
    
    # Check if all sides are roughly equal (within 60% tolerance for drone conditions)
    avg_side = np.mean(sides)
    if avg_side < 10:  # Too small to be valid
        return False
    
    for s in sides:
        if abs(s - avg_side) / avg_side > 0.6:
            return False
    
    # Check angles are roughly 90 degrees
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i+1)%4]
        p2 = pts[(i+2)%4]
        
        v1 = p1 - p0
        v2 = p2 - p1
        
        # Normalize vectors
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-6 or norm2 < 1e-6:
            return False
            
        v1 = v1 / norm1
        v2 = v2 / norm2
        
        # Dot product should be close to 0 for perpendicular
        dot = abs(np.dot(v1, v2))
        if dot > 0.7:  # cos(45°) = 0.7, allow up to 45° deviation
            return False
    
    return True

def get_accurate_center(pts):
    """Get accurate center using multiple methods and averaging"""
    pts = np.array(pts).reshape(-1, 2)
    
    # Method 1: Simple average
    center1 = np.mean(pts, axis=0)
    
    # Method 2: Intersection of diagonals
    try:
        # Line from pt0 to pt2
        p1, p2 = pts[0], pts[2]
        # Line from pt1 to pt3
        p3, p4 = pts[1], pts[3]
        
        # Calculate intersection
        denom = (p1[0]-p2[0])*(p3[1]-p4[1]) - (p1[1]-p2[1])*(p3[0]-p4[0])
        if abs(denom) > 1e-6:
            t = ((p1[0]-p3[0])*(p3[1]-p4[1]) - (p1[1]-p3[1])*(p3[0]-p4[0])) / denom
            center2 = p1 + t * (p2 - p1)
        else:
            center2 = center1
    except:
        center2 = center1
    
    # Method 3: Using moments (most accurate but requires mask)
    try:
        # Create a small mask
        min_pt = pts.min(axis=0)
        max_pt = pts.max(axis=0)
        size = (max_pt - min_pt).astype(int) + 10
        
        if size[0] > 0 and size[1] > 0 and size[0] < 1000 and size[1] < 1000:
            mask = np.zeros((size[1], size[0]), dtype=np.uint8)
            pts_local = (pts - min_pt + 5).astype(np.int32)
            cv2.fillPoly(mask, [pts_local], 255)
            
            M = cv2.moments(mask)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"] + min_pt[0] - 5
                cy = M["m01"] / M["m00"] + min_pt[1] - 5
                center3 = np.array([cx, cy])
            else:
                center3 = center1
        else:
            center3 = center1
    except:
        center3 = center1
    
    # Average all methods
    centers = [center1, center2, center3]
    final_center = np.mean(centers, axis=0)
    
    return tuple(final_center)

# -------------------------
# Detection Methods
# -------------------------

def detect_pyzbar_simple(img):
    """Simple pyzbar detection without any preprocessing"""
    if not HAS_PYZBAR:
        return []
    
    dets = []
    
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    try:
        z = zbar_decode(gray)
        for obj in z:
            pts = []
            if hasattr(obj, 'polygon') and obj.polygon:
                for p in obj.polygon:
                    pts.append([p.x, p.y])
            else:
                r = obj.rect
                pts = [[r.left, r.top], 
                      [r.left + r.width, r.top],
                      [r.left + r.width, r.top + r.height],
                      [r.left, r.top + r.height]]
            
            center = get_accurate_center(pts)
            dets.append({
                'data': obj.data.decode('utf-8') if obj.data else '',
                'pts': pts,
                'center': center,
                'confidence': 1.0
            })
    except:
        pass
    
    return dets

def detect_pyzbar_enhanced(img):
    """Enhanced pyzbar detection with validation"""
    if not HAS_PYZBAR:
        return []
    
    dets = []
    
    # Try both color and grayscale
    for test_img in [img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img]:
        try:
            z = zbar_decode(test_img)
            for obj in z:
                pts = []
                if hasattr(obj, 'polygon') and obj.polygon:
                    for p in obj.polygon:
                        pts.append([p.x, p.y])
                else:
                    r = obj.rect
                    pts = [[r.left, r.top], 
                          [r.left + r.width, r.top],
                          [r.left + r.width, r.top + r.height],
                          [r.left, r.top + r.height]]
                
                # Validate shape
                if validate_qr_shape(pts):
                    center = get_accurate_center(pts)
                    dets.append({
                        'data': obj.data.decode('utf-8') if obj.data else '',
                        'pts': pts,
                        'center': center,
                        'confidence': 1.0
                    })
        except:
            pass
    
    return dets

def detect_opencv_enhanced(img):
    """Enhanced OpenCV detection with validation"""
    detector = cv2.QRCodeDetector()
    dets = []
    
    # Try multi detection
    try:
        ok, decoded_infos, points, _ = detector.detectAndDecodeMulti(img)
        if ok and points is not None:
            for txt, pts in zip(decoded_infos, points):
                if validate_qr_shape(pts):
                    center = get_accurate_center(pts)
                    dets.append({
                        'data': txt or '',
                        'pts': pts.tolist(),
                        'center': center,
                        'confidence': 0.8
                    })
    except:
        pass
    
    # Try single detection as fallback
    if not dets:
        try:
            txt, pts, _ = detector.detectAndDecode(img)
            if pts is not None and validate_qr_shape(pts):
                center = get_accurate_center(pts)
                dets.append({
                    'data': txt or '',
                    'pts': pts.tolist(),
                    'center': center,
                    'confidence': 0.7
                })
        except:
            pass
    
    return dets

# -------------------------
# Optimized Filter Set
# -------------------------

def make_fast_filters():
    """Minimal set of fast, effective filters"""
    filters = []
    
    # 1. Original - always include for baseline
    filters.append(("original", lambda img: (img.copy(), 1.0), 0.001))  # ~1ms
    
    # 2. Fast sharpen
    def f_fast_sharpen(img):
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(img, -1, kernel), 1.0
    filters.append(("fast_sharpen", f_fast_sharpen, 0.005))  # ~5ms
    
    # 3. Fast CLAHE
    def f_fast_clahe(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), 1.0
    filters.append(("fast_clahe", f_fast_clahe, 0.010))  # ~10ms
    
    # 4. Fast threshold
    def f_fast_threshold(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), 1.0
    filters.append(("fast_threshold", f_fast_threshold, 0.003))  # ~3ms
    
    # 5. Fast gamma
    def f_fast_gamma(img):
        table = np.array([min(255, int((i / 255.0) ** 0.5 * 255)) for i in range(256)]).astype("uint8")
        return cv2.LUT(img, table), 1.0
    filters.append(("fast_gamma", f_fast_gamma, 0.002))  # ~2ms
    
    return filters

def make_all_filters():
    """Complete set of filters for comprehensive testing"""
    filters = []
    
    # Fast filters
    filters.extend(make_fast_filters())
    
    # Additional slower but effective filters
    
    # White balance
    def f_white_balance(img):
        result = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        avg_a = np.average(result[:, :, 1])
        avg_b = np.average(result[:, :, 2])
        result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
        result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
        result = np.clip(result, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
        return result, 1.0
    filters.append(("white_balance", f_white_balance, 0.015))
    
    # Bilateral filter
    filters.append(("bilateral", lambda img: (cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75), 1.0), 0.030))
    
    # Unsharp mask
    def f_unsharp(img):
        gaussian = cv2.GaussianBlur(img, (0,0), 3.0)
        return cv2.addWeighted(img, 1.5, gaussian, -0.5, 0), 1.0
    filters.append(("unsharp", f_unsharp, 0.008))
    
    # Adaptive threshold
    def f_adaptive(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 10)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), 1.0
    filters.append(("adaptive", f_adaptive, 0.012))
    
    # MSR Retinex (slower but effective)
    def f_msr_retinex(img, scales=[15, 50]):
        weights = [1.0/len(scales)] * len(scales)
        img_f = img.astype(np.float32) + 1.0
        msr = np.zeros_like(img_f)
        for sigma, w in zip(scales, weights):
            k = int(max(3, min(2 * round(3 * sigma) + 1, 101)))
            blur = cv2.GaussianBlur(img_f, (k,k), sigmaX=sigma, sigmaY=sigma)
            msr += w * (np.log(img_f) - np.log(blur + 1.0))
        out = np.zeros_like(msr)
        for c in range(3):
            ch = msr[:,:,c]
            mn, mx = ch.min(), ch.max()
            if mx - mn > 1e-6:
                out[:,:,c] = (ch - mn) / (mx - mn) * 255.0
            else:
                out[:,:,c] = np.clip(ch, 0, 255)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out, 1.0
    filters.append(("msr_retinex", f_msr_retinex, 0.050))
    
    return filters

# -------------------------
# Benchmark Functions
# -------------------------

def benchmark_pyzbar_only(img):
    """Test pyzbar without any filters"""
    start = time.time()
    detections = detect_pyzbar_simple(img)
    elapsed = time.time() - start
    
    return {
        'method': 'pyzbar_only',
        'detections': len(detections),
        'time': elapsed,
        'data': [d['data'] for d in detections]
    }

def benchmark_filter(img, filter_func, filter_name):
    """Benchmark a single filter"""
    start = time.time()
    
    # Apply filter
    filtered, scale = filter_func(img)
    filter_time = time.time() - start
    
    # Detect
    detect_start = time.time()
    detections = detect_pyzbar_enhanced(filtered)
    detect_time = time.time() - detect_start
    
    total_time = time.time() - start
    
    return {
        'filter': filter_name,
        'filter_time': filter_time,
        'detect_time': detect_time,
        'total_time': total_time,
        'detections': len(detections),
        'data': [d['data'] for d in detections]
    }

def find_optimal_filters(img, all_filters, target_detections, max_time=0.1):
    """Find optimal filter combination for speed/accuracy"""
    
    # Test each filter individually
    filter_results = []
    for fname, ffunc, expected_time in all_filters:
        result = benchmark_filter(img, ffunc, fname)
        result['expected_time'] = expected_time
        filter_results.append(result)
    
    # Sort by effectiveness (detections found) and speed
    effective_filters = [f for f in filter_results if f['detections'] >= target_detections]
    effective_filters.sort(key=lambda x: x['total_time'])
    
    # Find minimal set that covers all detections
    all_detected = set()
    minimal_set = []
    total_time = 0
    
    for f in effective_filters:
        new_detections = set(f['data']) - all_detected
        if new_detections:
            minimal_set.append(f['filter'])
            all_detected.update(f['data'])
            total_time += f['total_time']
            
            if total_time > max_time:
                break
    
    return minimal_set, total_time

# -------------------------
# Optimized Ensemble Detection
# -------------------------

def detect_ensemble_fast(img, filter_names=None):
    """Fast ensemble detection with only necessary filters"""
    if filter_names is None:
        filters = make_fast_filters()
    else:
        all_filters = dict([(f[0], f) for f in make_all_filters()])
        filters = [all_filters[name] for name in filter_names if name in all_filters]
    
    all_detections = defaultdict(list)
    
    for fname, ffunc, _ in filters:
        try:
            filtered, scale = ffunc(img)
            detections = detect_pyzbar_enhanced(filtered)
            
            for det in detections:
                pts_orig = np.array(det['pts']) / scale
                center_orig = (det['center'][0] / scale, det['center'][1] / scale)
                
                key = det['data'] if det['data'] else f"pos_{int(center_orig[0])}_{int(center_orig[1])}"
                
                all_detections[key].append({
                    'pts': pts_orig.tolist(),
                    'center': center_orig,
                    'filter': fname,
                    'data': det['data']
                })
        except:
            continue
    
    # Simple consensus - at least 1 detection
    final_results = []
    for key, detections in all_detections.items():
        centers = [d['center'] for d in detections]
        avg_center = (
            np.mean([c[0] for c in centers]),
            np.mean([c[1] for c in centers])
        )
        
        best_det = min(detections, 
                      key=lambda d: np.linalg.norm(np.array(d['center']) - np.array(avg_center)))
        
        final_results.append({
            'data': best_det['data'],
            'center': avg_center,
            'pts': best_det['pts'],
            'confidence': len(detections) / len(filters),
            'filters': list(set([d['filter'] for d in detections]))
        })
    
    return final_results

# -------------------------
# Main Processing with Benchmarks
# -------------------------

def process_image_with_benchmark(path, hfov_deg, vfov_deg, height_m, out_base="output", 
                                 benchmark=False, optimize=False):
    """Process image with optional benchmarking and optimization"""
    img = cv2.imread(path)
    if img is None:
        print(f"[!] Can't read {path}")
        return None
    
    h, w = img.shape[:2]
    img_cx, img_cy = w/2.0, h/2.0
    
    # Setup output
    out_dir = Path(out_base) / Path(path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Processing {path} ({w}x{h})")
    print(f"{'='*60}")
    
    results = {}
    
    # 1. Benchmark pyzbar alone
    if benchmark:
        print("\n--- BENCHMARK: Pyzbar Only (No Filters) ---")
        pyzbar_result = benchmark_pyzbar_only(img)
        print(f"Time: {pyzbar_result['time']*1000:.2f}ms")
        print(f"Detections: {pyzbar_result['detections']}")
        print(f"QR Codes: {pyzbar_result['data']}")
        results['pyzbar_only'] = pyzbar_result
    
    # 2. Test all filters
    if benchmark:
        print("\n--- BENCHMARK: Individual Filters ---")
        all_filters = make_all_filters()
        filter_benchmarks = []
        
        for fname, ffunc, expected in all_filters:
            bench = benchmark_filter(img, ffunc, fname)
            filter_benchmarks.append(bench)
            print(f"{fname:20s}: {bench['total_time']*1000:6.2f}ms, "
                  f"detections: {bench['detections']}, data: {bench['data']}")
        
        results['filters'] = filter_benchmarks
    
    # 3. Find optimal filter set
    if optimize:
        print("\n--- OPTIMIZATION: Finding Best Filter Combination ---")
        all_filters = make_all_filters()
        
        # Determine target (max detections from any single method)
        max_detections = max([benchmark_filter(img, f[1], f[0])['detections'] 
                             for f in all_filters[:3]])  # Quick test with first 3
        
        optimal_filters, total_time = find_optimal_filters(
            img, all_filters, max_detections, max_time=0.05
        )
        
        print(f"Optimal filters: {optimal_filters}")
        print(f"Total time: {total_time*1000:.2f}ms")
        results['optimal_filters'] = optimal_filters
    
    # 4. Compare methods
    print("\n--- COMPARISON: Detection Methods ---")
    
    # Method 1: Fast filters only
    start = time.time()
    fast_detections = detect_ensemble_fast(img)
    fast_time = time.time() - start
    print(f"Fast ensemble: {fast_time*1000:.2f}ms, {len(fast_detections)} detections")
    
    # Method 2: Optimal filters (if found)
    if optimize and 'optimal_filters' in results:
        start = time.time()
        optimal_detections = detect_ensemble_fast(img, results['optimal_filters'])
        optimal_time = time.time() - start
        print(f"Optimal ensemble: {optimal_time*1000:.2f}ms, {len(optimal_detections)} detections")
        detections = optimal_detections
        method_used = "optimal"
    else:
        detections = fast_detections
        method_used = "fast"
    
    # Calculate drone offsets
    final_results = []
    for det in detections:
        cx, cy = det['center']
        dx_px = cx - img_cx
        dy_px = cy - img_cy
        
        ax, ay = angle_from_pixel_offset(dx_px, dy_px, w, h, hfov_deg, vfov_deg)
        lateral_x = lateral_from_angle(ax, height_m)
        lateral_y = lateral_from_angle(ay, height_m)
        drone_dx, drone_dy = map_to_drone_axes(lateral_x, lateral_y)
        
        det['pixel_offset'] = (dx_px, dy_px)
        det['drone_offset'] = (drone_dx, drone_dy)
        det['lateral_offset'] = (lateral_x, lateral_y)
        
        final_results.append(det)
    
    # Save results
    print(f"\n--- RESULTS ---")
    print(f"Method: {method_used}")
    print(f"QR codes found: {len(final_results)}")
    for det in final_results:
        print(f"  '{det['data']}': center=({det['center'][0]:.1f},{det['center'][1]:.1f}), "
              f"offset=({det['drone_offset'][0]:.2f}m,{det['drone_offset'][1]:.2f}m)")
    
    # Save annotated image
    annotate_image(img, final_results, str(out_dir / "detected.png"), 
                  title=f"{Path(path).name} - {method_used} - {len(final_results)} QR")
    
    # Save benchmark results
    if benchmark:
        with open(out_dir / "benchmark.json", 'w') as f:
            json.dump(results, f, indent=2)
    
    return {
        'image': path,
        'detections': final_results,
        'benchmarks': results if benchmark else None,
        'method': method_used,
        'out_dir': str(out_dir)
    }

# -------------------------
# Geometry calculations
# -------------------------

def angle_from_pixel_offset(dx_pixels, dy_pixels, img_w, img_h, hfov_deg, vfov_deg):
    hw = max(1.0, img_w / 2.0)
    hh = max(1.0, img_h / 2.0)
    hfov_rad = math.radians(hfov_deg)
    vfov_rad = math.radians(vfov_deg)
    prop_x = max(-1.0, min(1.0, dx_pixels / hw))
    prop_y = max(-1.0, min(1.0, dy_pixels / hh))
    angle_x = prop_x * (hfov_rad / 2.0)
    angle_y = prop_y * (vfov_rad / 2.0)
    return angle_x, angle_y

def lateral_from_angle(angle_rad, height_m):
    return math.tan(angle_rad) * height_m

def map_to_drone_axes(delta_x_m, delta_y_m):
    return -delta_x_m, -delta_y_m

# -------------------------
# Annotation
# -------------------------

def annotate_image(img, detections, out_path, title=""):
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w//2, h//2
    
    # Draw center cross
    cv2.drawMarker(out, (cx, cy), (200,200,200), cv2.MARKER_CROSS, markerSize=20, thickness=1)
    
    for det in detections:
        try:
            # Draw polygon
            pts = np.array(det['pts'], dtype=np.int32).reshape((-1,2))
            cv2.polylines(out, [pts], True, (0,255,0), 2)
            
            # Draw center
            acx = int(round(det['center'][0]))
            acy = int(round(det['center'][1]))
            cv2.circle(out, (acx, acy), 6, (0,0,255), -1)
            
            # Draw arrow from image center
            cv2.arrowedLine(out, (cx, cy), (acx, acy), (255,0,0), 2, tipLength=0.15)
            
            # Text annotations
            txt1 = f"{det.get('data', '<no-data>')}"
            txt2 = f"offset: ({det['drone_offset'][0]:.2f}m, {det['drone_offset'][1]:.2f}m)"
            txt3 = f"filters: {', '.join(det.get('filters', []))}"
            
            cv2.putText(out, txt1, (acx+8, acy-28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(out, txt2, (acx+8, acy-12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA)
            cv2.putText(out, txt3, (acx+8, acy+4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,255,180), 1, cv2.LINE_AA)
        except:
            continue
    
    if title:
        cv2.putText(out, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    
    cv2.imwrite(out_path, out)

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Optimized QR detector with benchmarking")
    parser.add_argument('--images', required=True, help='Glob pattern for images')
    parser.add_argument('--hfov', type=float, required=True, help='Horizontal FOV in degrees')
    parser.add_argument('--vfov', type=float, required=True, help='Vertical FOV in degrees')
    parser.add_argument('--height', type=float, default=2.0, help='Drone height in meters')
    parser.add_argument('--out', default='output', help='Output directory')
    parser.add_argument('--benchmark', action='store_true', 
                       help='Run benchmarks to compare methods')
    parser.add_argument('--optimize', action='store_true',
                       help='Find optimal filter combination')
    parser.add_argument('--fast', action='store_true',
                       help='Use only fast filters (default: auto-select)')
    
    args = parser.parse_args()
    
    # Find images
    image_paths = sorted(glob.glob(args.images))
    if not image_paths:
        print("[!] No images found")
        return
    
    print(f"Found {len(image_paths)} images")
    
    # Process each image
    all_results = []
    total_time = 0
    
    for path in image_paths:
        start = time.time()
        result = process_image_with_benchmark(
            path,
            hfov_deg=args.hfov,
            vfov_deg=args.vfov,
            height_m=args.height,
            out_base=args.out,
            benchmark=args.benchmark,
            optimize=args.optimize
        )
        elapsed = time.time() - start
        total_time += elapsed
        
        if result:
            all_results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Processed {len(all_results)} images in {total_time:.2f}s")
    print(f"Average time per image: {total_time/len(all_results):.2f}s")
    
    total_detections = sum(len(r['detections']) for r in all_results)
    print(f"Total QR codes detected: {total_detections}")
    
    if args.benchmark:
        # Compare methods
        pyzbar_only_total = sum(r['benchmarks']['pyzbar_only']['detections'] 
                               for r in all_results if r['benchmarks'])
        print(f"\nPyzbar only (no filters): {pyzbar_only_total} detections")
        print(f"With filters: {total_detections} detections")
        print(f"Improvement: {((total_detections/pyzbar_only_total - 1) * 100):.1f}%")
        
        # Best filters
        filter_scores = defaultdict(lambda: {'detections': 0, 'time': 0, 'count': 0})
        for r in all_results:
            if r['benchmarks'] and 'filters' in r['benchmarks']:
                for f in r['benchmarks']['filters']:
                    filter_scores[f['filter']]['detections'] += f['detections']
                    filter_scores[f['filter']]['time'] += f['total_time']
                    filter_scores[f['filter']]['count'] += 1
        
        print("\nFilter Performance Ranking:")
        sorted_filters = sorted(filter_scores.items(), 
                               key=lambda x: x[1]['detections']/x[1]['count'], 
                               reverse=True)
        
        for fname, stats in sorted_filters[:5]:
            avg_detections = stats['detections'] / stats['count']
            avg_time = stats['time'] / stats['count']
            print(f"  {fname:20s}: {avg_detections:.1f} detections, {avg_time*1000:.2f}ms")
    
    # Save CSV summary
    csv_path = Path(args.out) / "summary.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'method', 'qr_data', 'center_x', 
                                               'center_y', 'drone_dx', 'drone_dy'])
        writer.writeheader()
        for result in all_results:
            for det in result['detections']:
                writer.writerow({
                    'image': Path(result['image']).name,
                    'method': result['method'],
                    'qr_data': det['data'],
                    'center_x': det['center'][0],
                    'center_y': det['center'][1],
                    'drone_dx': det['drone_offset'][0],
                    'drone_dy': det['drone_offset'][1]
                })
    
    print(f"\nResults saved to {args.out}/")

if __name__ == "__main__":
    main()