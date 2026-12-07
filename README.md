# Imaging Sonar Calibration

This package provides utilities for performing extrinsic calibration between
an imaging sonar and a camera.

### Target


### Data Collection


### Labeling


### Calibration

`rosrun imaging_sonar_calibration sonar_calibration_gui.py my_calibration raven_2021-04-02-00-43-16.bag`

### Generate GUI bags from Oculus data

Build and source the containing ROS Noetic catkin workspace, then run:

```bash
rosrun imaging_sonar_calibration data_gen_bags.py /path/to/raw_bags \
  --camera-info "$(rospack find imaging_sonar_calibration)/config/camera_640x480_underwater.yaml" \
  --output-dir /path/to/new_gui_bags \
  --slop-ms 35
```

Inputs may be bag files or directories (non-recursive). The default topics are
`/usb_cam/image_raw` and `/sonar_oculus_node/ping`; override them with
`--camera-topic` and `--ping-topic`. Camera calibration must match image resolution.
The included YAML is specific to the recorded underwater 640x480 camera.

Each sonar frame is paired with the nearest unused camera within the inclusive
time threshold. Raw image bytes and acquisition header timestamps are preserved;
CameraInfo is filled from YAML. No image undistortion is performed. Oculus data
are converted to the legacy `marine_acoustic_msgs/SonarImage`, using the original
bearings and bin-center ranges, with intensities in azimuth-major order.

Outputs contain the GUI's default `/raven/stereo/left/image_raw`,
`/raven/stereo/left/camera_info`, and `/raven/oculus/sonar_image` topics. Bag record
times group each sonar/info/image triplet at sonar time, +1 ns, and +2 ns, while
the acquisition stamps remain unchanged.

The script creates a bag per input plus a batch `summary.json`, verifies
each output through the GUI pairing reader, and refuses to overwrite results.
Failures leave `.partial.bag` files; use a fresh output directory after diagnosis.
Messages are loaded one bag at a time, so memory use scales with bag length.
