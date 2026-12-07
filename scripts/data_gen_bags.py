#!/usr/bin/env python3
"""Convert Oculus ROS bags into calibrated, timestamp-paired legacy GUI bags."""

import argparse
import bisect
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import rosbag
import rospy
import yaml
from marine_acoustic_msgs.msg import SonarImage
from sensor_msgs.msg import CameraInfo


GUI_CAMERA = '/usb_cam/image_raw'
GUI_INFO = '/usb_cam/camera_info'
GUI_SONAR = '/oculus/sonar_image'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_calibration(path):
    with path.open() as stream:
        cal = yaml.safe_load(stream)
    require(isinstance(cal, dict), 'Camera YAML must contain a mapping')
    for dimension in ('image_width', 'image_height'):
        require(type(cal.get(dimension)) is int and cal[dimension] > 0,
                'Camera YAML needs a positive integer ' + dimension)
    require(cal.get('distortion_model') == 'plumb_bob',
            'Only the five-coefficient plumb_bob model is supported')
    for name, rows, cols in [('camera_matrix', 3, 3),
                             ('distortion_coefficients', 1, 5),
                             ('rectification_matrix', 3, 3),
                             ('projection_matrix', 3, 4)]:
        item = cal.get(name, {})
        values = np.asarray(item.get('data', []), dtype=float)
        require(item.get('rows') == rows and item.get('cols') == cols
                and values.shape == (rows * cols,)
                and np.all(np.isfinite(values)),
                'Invalid calibration matrix: ' + name)
    require(cal['camera_matrix']['data'][0] > 0
            and cal['camera_matrix']['data'][4] > 0,
            'Camera focal lengths must be positive')
    return cal


def make_camera_info(camera, cal):
    require((camera.width, camera.height) == (cal['image_width'], cal['image_height']),
            'Image resolution does not match the camera calibration')
    info = CameraInfo()
    info.header = copy.deepcopy(camera.header)
    info.width, info.height = camera.width, camera.height
    info.distortion_model = cal['distortion_model']
    info.K = cal['camera_matrix']['data']
    info.D = cal['distortion_coefficients']['data']
    info.R = cal['rectification_matrix']['data']
    info.P = cal['projection_matrix']['data']
    return info


def convert_ping(ping):
    ranges, beams = ping.num_ranges, ping.num_beams
    require(ranges >= 2 and beams >= 2, 'GUI needs at least two ranges and beams')
    require(ping.ping.encoding in ('8UC1', 'mono8'),
            'Only single-byte Oculus intensity data are supported')
    require(math.isfinite(ping.range_resolution) and ping.range_resolution > 0,
            'Invalid Oculus range resolution')
    raw = bytes(ping.ping.data)
    require(len(raw) == ranges * beams and len(ping.bearings) == beams,
            'Oculus data length does not match its dimensions')
    angles = np.asarray(ping.bearings, dtype=float) * np.pi / 18000
    require(np.all(np.isfinite(angles)) and np.all(np.diff(angles) > 0),
            'Oculus bearings must be finite and strictly increasing')
    require(math.isfinite(ping.frequency) and math.isfinite(ping.speed_of_sound),
            'Invalid Oculus frequency or sound speed')
    # The recorded driver has an incorrect embedded Image.step. Decode using
    # Oculus dimensions, not cv_bridge: packed source data are range-major.
    matrix = np.frombuffer(raw, dtype=np.uint8).reshape(ranges, beams)
    sonar = SonarImage()
    sonar.header = copy.deepcopy(ping.header)
    sonar.frequency = ping.frequency
    sonar.sound_speed = ping.speed_of_sound
    # Beam widths are unknown; do not assume an Oculus model.
    sonar.azimuth_angles = angles.tolist()
    sonar.ranges = ((np.arange(ranges) + 0.5) * ping.range_resolution).tolist()
    sonar.data_size = 1
    sonar.is_bigendian = False
    # Official legacy SonarImage stores all ranges of each beam consecutively.
    sonar.intensities = matrix.T.copy().tobytes()
    return sonar


def match_frames(cameras, pings, slop_ns):
    """Greedy chronological sonar -> nearest unused camera; ties use earlier time."""
    stamps = [frame[0] for frame in cameras]
    used, pairs = set(), []
    for ping in pings:
        lower = bisect.bisect_left(stamps, ping[0] - slop_ns)
        upper = bisect.bisect_right(stamps, ping[0] + slop_ns)
        candidates = [i for i in range(lower, upper) if i not in used]
        if candidates:
            index = min(candidates, key=lambda i: (abs(stamps[i] - ping[0]), stamps[i]))
            used.add(index)
            pairs.append((ping, cameras[index]))
    return pairs


def verify_bag(path, pairs, cal, slop_ns):
    # Exercise the same pairing generator used by the GUI. Import lazily so
    # command-line help does not load the entire calibration/vision stack.
    from imaging_sonar_calibration import generate_sensor_pairs

    count = 0
    for sonar, info, camera in generate_sensor_pairs(
            str(path), GUI_INFO, GUI_CAMERA, GUI_SONAR):
        require(count < len(pairs), 'Unexpected extra pair in output bag')
        (sn, ping, _), (cn, original, _) = pairs[count]
        require(sonar.header.stamp.to_nsec() == sn
                and camera.header.stamp.to_nsec() == cn and abs(cn - sn) <= slop_ns,
                'Output acquisition timestamp or pairing changed')
        require(bytes(camera.data) == bytes(original.data)
                and all(getattr(camera, key) == getattr(original, key)
                        for key in ('width', 'height', 'encoding', 'step', 'is_bigendian')),
                'Output camera image changed')
        require(info.header.stamp.to_nsec() == cn
                and info.header.frame_id == camera.header.frame_id
                and info.header.seq == camera.header.seq,
                'CameraInfo header does not match its image')
        for field, name in [('K', 'camera_matrix'), ('D', 'distortion_coefficients'),
                            ('R', 'rectification_matrix'), ('P', 'projection_matrix')]:
            require(np.array_equal(getattr(info, field), cal[name]['data']),
                    'Output calibration changed: ' + field)
        expected = convert_ping(ping)
        require(bytes(sonar.intensities) == bytes(expected.intensities)
                and sonar.data_size == 1
                and np.allclose(sonar.ranges, expected.ranges)
                and np.allclose(sonar.azimuth_angles, expected.azimuth_angles),
                'Output sonar data or geometry changed')
        count += 1
    require(count == len(pairs), 'Output GUI pair count does not match input matches')


def process_bag(path, target, cal, slop_ns, camera_topic, ping_topic):
    cameras, pings = [], []
    with rosbag.Bag(str(path)) as bag:
        topics = bag.get_type_and_topic_info().topics
        require(camera_topic in topics and ping_topic in topics,
                'Required camera/ping topic missing from ' + str(path))
        require(topics[camera_topic].msg_type == 'sensor_msgs/Image'
                and topics[ping_topic].msg_type == 'sonar_oculus/OculusPing',
                'Expected sensor_msgs/Image and sonar_oculus/OculusPing')
        for topic, message, record_time in bag.read_messages(topics=[camera_topic, ping_topic]):
            frame = (message.header.stamp.to_nsec(), message, record_time.to_nsec())
            require(frame[0] > 0, 'Input contains an unset acquisition timestamp')
            (cameras if topic == camera_topic else pings).append(frame)
    cameras.sort(key=lambda frame: frame[0])
    pings.sort(key=lambda frame: frame[0])
    pairs = match_frames(cameras, pings, slop_ns)
    require(pairs, 'No matched frames within threshold: ' + str(path))
    partial = target.with_suffix('.partial.bag')
    # Exclusive creation protects partial results as well as final bags.
    with partial.open('xb+') as stream:
        with rosbag.Bag(stream, 'w', compression=rosbag.Compression.LZ4) as bag:
            for index, ((sn, ping, _), (_, camera, _)) in enumerate(pairs):
                require(index == 0 or sn > pairs[index - 1][0][0] + 2,
                        'Sonar timestamps cannot form distinct GUI triplets')
                sonar, info = convert_ping(ping), make_camera_info(camera, cal)
                # Change bag RECORD order only; retain both original header stamps.
                for topic, message, offset in [(GUI_SONAR, sonar, 0),
                                                (GUI_INFO, info, 1),
                                                (GUI_CAMERA, camera, 2)]:
                    seconds, nanoseconds = divmod(sn + offset, 10**9)
                    bag.write(topic, message, rospy.Time(seconds, nanoseconds))
    verify_bag(partial, pairs, cal, slop_ns)
    require(not target.exists(), 'Output already exists: ' + str(target))
    partial.rename(target)
    deltas = np.asarray([abs(camera[0] - ping[0]) / 1e6 for ping, camera in pairs])
    report = dict(source=str(path), output=target.name, camera_frames=len(cameras),
                  sonar_frames=len(pings), matched_pairs=len(pairs),
                  dropped_sonar=len(pings) - len(pairs), unused_camera=len(cameras) - len(pairs),
                  mean_abs_dt_ms=float(deltas.mean()), max_abs_dt_ms=float(deltas.max()),
                  p95_abs_dt_ms=float(np.percentile(deltas, 95)),
                  output_bytes=target.stat().st_size, gui_generator_verified=True)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path, help='Input bag files or directories; non-recursive')
    parser.add_argument('--camera-info', type=Path, required=True, help='ROS camera calibration YAML')
    parser.add_argument('--output-dir', type=Path, required=True, help='New output directory')
    parser.add_argument('--slop-ms', type=float, default=35.0, help='Maximum absolute time difference (default: 35 ms)')
    parser.add_argument('--camera-topic', default='/usb_cam/image_raw')
    parser.add_argument('--ping-topic', default='/sonar_oculus_node/ping')
    args = parser.parse_args()
    require(math.isfinite(args.slop_ms) and 0 <= args.slop_ms <= 1e12,
            '--slop-ms must be finite and between 0 and 1e12')
    slop_ns = round(args.slop_ms * 1e6)
    require(args.slop_ms == 0 or slop_ns > 0, 'Threshold is smaller than one nanosecond')
    require(args.camera_topic != args.ping_topic, 'Input topics must be different')
    paths = set()
    for item in args.inputs:
        if item.is_dir():
            paths.update(p.resolve() for p in item.glob('*.bag') if p.is_file())
        else:
            require(item.is_file() and item.suffix == '.bag', 'Invalid input: ' + str(item))
            paths.add(item.resolve())
    paths = sorted(paths)
    require(paths, 'No input bags found')
    require(len({p.stem for p in paths}) == len(paths), 'Input bag names must be unique')
    cal = load_calibration(args.camera_info)
    label = ('%.6f' % (slop_ns / 1e6)).rstrip('0').rstrip('.')
    targets = [args.output_dir / (p.stem + '_gui_' + label + 'ms.bag') for p in paths]
    summary_path = args.output_dir / 'summary.json'
    # Check the complete batch before starting any conversion.
    for target in targets:
        for output in (target, target.with_suffix('.partial.bag')):
            require(not output.exists(), 'Output already exists: ' + str(output))
        require(target.resolve() not in paths, 'Output would overwrite an input bag')
    require(not summary_path.exists(), 'Summary already exists; choose a new output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = [process_bag(path, target, cal, slop_ns, args.camera_topic, args.ping_topic)
               for path, target in zip(paths, targets)]
    summary = dict(slop_ms=slop_ns / 1e6,
                   matching='chronological sonar, nearest unused camera; inclusive threshold',
                   timestamp_source='OculusPing.header.stamp and Image.header.stamp; preserved',
                   bag_record_times='sonar header stamp; CameraInfo +1 ns; image +2 ns',
                   image_processing='original image bytes; no undistortion',
                   sonar_type=SonarImage._type, sonar_md5=SonarImage._md5sum,
                   sonar_layout='azimuth-major',
                   bearing_conversion='bearings * pi / 18000; positive starboard/NED',
                   range_convention='(index + 0.5) * range_resolution; no measured offset correction',
                   camera_info_source=str(args.camera_info.resolve()), calibration=cal,
                   input_topics=[args.ping_topic, args.camera_topic],
                   output_topics=[GUI_SONAR, GUI_INFO, GUI_CAMERA], bags=reports)
    with summary_path.open('x') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    print('TOTAL PAIRS:', sum(report['matched_pairs'] for report in reports), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, rosbag.ROSBagException) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        sys.exit(1)
