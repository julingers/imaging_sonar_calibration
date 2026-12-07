#!/usr/bin/env python3
"""Offline ROS1 message_filters synchronization; one matched pair per video frame."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor/usr/lib/python3/dist-packages'))

import cv2
import numpy as np
import message_filters
import rosbag
import rospy

SOURCE = Path('/jl/data/sonar_camera_20261203')
OUT = SOURCE / 'sync_35ms'
OUT.mkdir(parents=True, exist_ok=True)
CAM = '/usb_cam/image_raw'
SON = '/sonar_oculus_node/image'

def stamp(msg):
    return f'{msg.header.stamp.secs}.{msg.header.stamp.nsecs:09d}'

def decode(msg):
    channels = {'rgb8': 3, 'bgr8': 3, 'mono8': 1, '8UC1': 1}[msg.encoding]
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    a = a[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 1:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else a

def panel(msg, title):
    canvas = np.zeros((560, 800, 3), np.uint8)
    img = decode(msg)
    scale = min(800 / img.shape[1], 480 / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1]*scale), round(img.shape[0]*scale)))
    x = (800-img.shape[1])//2
    y = 80+(480-img.shape[0])//2
    canvas[y:y+img.shape[0], x:x+img.shape[1]] = img
    cv2.putText(canvas, title, (16,27), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'ROS stamp: '+stamp(msg), (16,58), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,255,255), 1, cv2.LINE_AA)
    return canvas

def export(path):
    target = OUT / (path.stem + '.mp4')
    tmp = OUT / (path.stem + '.partial.mp4')
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
           '-pixel_format', 'bgr24', '-video_size', '1600x560', '-framerate', '10',
           '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    filters = [message_filters.SimpleFilter(), message_filters.SimpleFilter()]
    sync = message_filters.ApproximateTimeSynchronizer(
        filters, queue_size=100, slop=.035, allow_headerless=False)
    deltas = []
    counts = {CAM: 0, SON: 0}

    def paired(cam, son):
        dt = (cam.header.stamp - son.header.stamp).to_sec() * 1000
        assert abs(dt) < 35
        frame = np.hstack((panel(cam, 'CAMERA'), panel(son, 'SONAR')))
        cv2.putText(frame, f'dt(cam-son): {dt:+.3f} ms | pair {len(deltas)}',
                    (820, 550), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1, cv2.LINE_AA)
        encoder.stdin.write(frame.tobytes())
        deltas.append(dt)

    sync.registerCallback(paired)
    try:
        with rosbag.Bag(str(path)) as bag:
            for topic, msg, _ in bag.read_messages(topics=[CAM, SON]):
                counts[topic] += 1
                filters[0 if topic == CAM else 1].signalMessage(msg)
    finally:
        encoder.stdin.close()
        status = encoder.wait()

    if status or not deltas:
        raise RuntimeError(f'Export failed: {path}, ffmpeg={status}, pairs={len(deltas)}')
    tmp.replace(target)
    report = dict(bag=path.name, video=target.name, input_frames=counts,
                  matched_pairs=len(deltas), max_abs_dt_ms=float(np.max(np.abs(deltas))),
                  mean_abs_dt_ms=float(np.mean(np.abs(deltas))), fps=10, slop_ms=35)
    print(json.dumps(report), flush=True)
    return report

if __name__ == '__main__':
    # Initializes offline wall-clock support without requiring roscore.
    rospy.rostime.set_rostime_initialized(True)
    reports = [export(p) for p in sorted(SOURCE.glob('*.bag'))]
    (OUT/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
