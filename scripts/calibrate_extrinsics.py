#!/usr/bin/env python3
"""Jointly fit camera-to-sonar extrinsics from GUI Good frames using the existing solver."""

import argparse
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
import yaml
from marine_acoustic_msgs.msg import SonarImage
import imaging_sonar_calibration.calibration as isc


def load_frames(directories):
    frames, skipped = [], []
    for directory in directories:
        with (directory / 'calibration_labels.pkl').open('rb') as stream:
            labels = pickle.load(stream)
        with (directory / 'camera_poses.pkl').open('rb') as stream:
            poses = pickle.load(stream)
        for timestamp in sorted(labels['good_timestamps']):
            identity = dict(directory=str(directory), timestamp=float(timestamp))
            try:
                points = labels['sonar_labels'].get(timestamp)
                pose = poses.get(timestamp)
                if not points or pose is None or any(value is None for value in pose):
                    raise ValueError('Missing labels or camera board pose')
                sonar = SonarImage()
                sonar.deserialize((directory / '{}_sonar.bin'.format(timestamp)).read_bytes())
                if (len(sonar.ranges) < 2 or len(sonar.azimuth_angles) < 2
                        or not np.all(np.diff(sonar.ranges) > 0)
                        or not np.all(np.diff(sonar.azimuth_angles) > 0)):
                    raise ValueError('Invalid sonar range/angle axes')
                resolution = isc.get_sonar_resolution(sonar)
                if not np.all(np.isfinite(resolution)):
                    raise ValueError('Non-finite sonar resolution')
                sp, board_points = isc.get_sonar_target_correspondences(points)
                rvec = np.asarray(pose[0], dtype=float).reshape(3, 1)
                tvec = np.asarray(pose[1], dtype=float).reshape(3, 1)
                if not all(np.all(np.isfinite(value)) for value in (sp, rvec, tvec)):
                    raise ValueError('Non-finite labels or pose')
                if not np.all(sp[1] > 0):
                    raise ValueError('Sonar ranges must be positive')
                rotation, _ = cv2.Rodrigues(rvec)
                cp = tvec + rotation @ board_points
                frames.append(dict(identity, sonar_points=sp, camera_points=cp,
                                   resolution=resolution))
            except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
                skipped.append(dict(identity, reason=str(error)))
                print('Skipping {} / {}: {}'.format(directory, timestamp, error), file=sys.stderr)
    return frames, skipped


def residual_metrics(sonar_points, camera_points, rotation, translation):
    predicted = isc.image_from_sonar3d(rotation @ camera_points + translation.reshape(3, 1))
    range_error = predicted[1] - sonar_points[1]
    difference = predicted[0] - sonar_points[0]
    angle_error_deg = np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))
    return dict(range_rmse_m=float(np.sqrt(np.mean(range_error ** 2))),
                range_mae_m=float(np.mean(np.abs(range_error))),
                angle_rmse_deg=float(np.sqrt(np.mean(angle_error_deg ** 2))),
                angle_mae_deg=float(np.mean(np.abs(angle_error_deg))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label_dirs', nargs='+', type=Path,
                        help='GUI output directories containing labels, camera poses and sonar .bin files')
    parser.add_argument('--output', type=Path,
                        help='Output YAML; defaults to LABEL_DIR/extrinsics.yaml for one directory')
    parser.add_argument('--init-rvec', nargs=3, type=float, default=(1.2092, 1.2092, 1.2092),
                        metavar=('RX', 'RY', 'RZ'), help='Initial Rodrigues vector in radians')
    parser.add_argument('--init-tvec', nargs=3, type=float, default=(0, -0.06, 0.095),
                        metavar=('TX', 'TY', 'TZ'), help='Initial camera-to-sonar translation in meters')
    args = parser.parse_args()
    directories = sorted({directory.resolve() for directory in args.label_dirs})
    if args.output is None and len(directories) != 1:
        parser.error('--output is required when combining multiple directories')
    output = args.output or directories[0] / 'extrinsics.yaml'
    if output.exists():
        parser.error('Output already exists: ' + str(output))
    if not np.all(np.isfinite([args.init_rvec, args.init_tvec])):
        parser.error('Initial transform must contain finite values')
    frames, skipped = load_frames(directories)
    if len(frames) < 3:
        raise ValueError('Need at least three valid Good frames; found {}'.format(len(frames)))
    resolution = frames[0]['resolution']
    if not all(np.allclose(frame['resolution'], resolution, rtol=1e-4, atol=1e-8)
               for frame in frames):
        raise ValueError('Sonar resolutions differ; the existing solver uses one common residual scale')
    sp = np.concatenate([frame['sonar_points'] for frame in frames], axis=1)
    cp = np.concatenate([frame['camera_points'] for frame in frames], axis=1)
    if sp.shape[1] < 6:
        raise ValueError('Need at least six labeled correspondences in total')
    print('Fitting {} Good frames / {} points; skipped {} frames'.format(
        len(frames), sp.shape[1], len(skipped)), flush=True)
    objective, rvec, tvec = isc.calibrate_sonar(
        sp, cp, *resolution, init_rvec=args.init_rvec, init_tvec=args.init_tvec)
    if not all(np.all(np.isfinite(value)) for value in (objective, rvec, tvec)):
        raise ValueError('Solver returned non-finite results')
    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.asarray(tvec).reshape(3)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    metrics = residual_metrics(sp, cp, rotation, translation)
    per_frame = [dict(directory=frame['directory'], timestamp=frame['timestamp'],
                      points=int(frame['sonar_points'].shape[1]),
                      **residual_metrics(frame['sonar_points'], frame['camera_points'],
                                         rotation, translation)) for frame in frames]
    _, _, target_coordinates = isc.init_charuco_sonar()
    result = dict(
        transform='camera_to_sonar', equation='P_sonar = R * P_camera + t',
        rotation_matrix=rotation.tolist(), translation_m=translation.tolist(),
        rodrigues_vector_rad=np.asarray(rvec).reshape(3).tolist(),
        transform_matrix=transform.tolist(),
        initial_rodrigues_vector_rad=list(args.init_rvec), initial_translation_m=list(args.init_tvec),
        training_frames=len(frames), training_points=int(sp.shape[1]),
        optimization_objective=float(objective),
        objective_definition='sum of per-point normalized angle/range residual norms; not pixel RMS',
        convergence_status='not exposed by the existing calibrate_sonar API',
        range_resolution_m=float(resolution[0]), angle_resolution_rad=float(resolution[1]),
        training_residuals=metrics, per_frame=per_frame, skipped_frames=skipped,
        board_target_coordinates_m={name: [float(x), float(y), 0.0]
                                    for name, (x, y) in target_coordinates.items()},
        validation='All valid Good frames used for fitting; no independent holdout validation')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        yaml.safe_dump(result, stream, sort_keys=False)
    print('R (camera -> sonar):\n', rotation)
    print('t (meters):', translation)
    print('Training residuals:', metrics)
    print('Saved:', output)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        sys.exit(1)
