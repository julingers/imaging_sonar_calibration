"""
Utilities for calibrating the imaging sonar
"""

import cv2
import rosbag


def generate_sensor_pairs(bagfile):
    """
    Yield tuples of corresponding sensor data:
    sonar image, drawn sonar, camera info, image mono

    Does not do any sort of message timestamp checking to ensure that
    we've optimally paired messages ... the other three are matched to
    the sonar imaged based on the order that they were recorded.
    """
    bag = rosbag.Bag(bagfile)
    sonar_image = None
    drawn_sonar = None
    image_mono = None
    camera_info = None


    camera_info_topic = "/camera/camera_info"  # sensor_msgs/CameraInfo
    image_mono_topic = "/camera/image_mono"  # sensor_msgs/Image
    drawn_sonar_topic = "/oculus/drawn_sonar"  # sensor_msgs/Image
    sonar_image_topic = "/oculus/sonar_image"  # imaging_sonar_msgs/SonarImage

    # None of the timestamps match up perfectly (even the ones that should ....)
    # So we're just going to grab the first of each other type that comes after
    # the sonar_image.
    for topic, msg, tt in bag.read_messages():
        if topic == sonar_image_topic:
            # Check if we have a valid tuple; if so, yield it. Otherwise, discard

            if sonar_image is not None:
                if drawn_sonar is not None and image_mono is not None and camera_info is not None:
                    yield(sonar_image, drawn_sonar, camera_info, image_mono)
            # Re-initialize new set of data
            sonar_image = msg
            drawn_sonar, camera_info, image_mono = None, None, None
        elif topic == drawn_sonar_topic:
            if sonar_image is not None and drawn_sonar is None:
                drawn_sonar = msg
        elif topic == camera_info_topic:
            if sonar_image is not None and camera_info is None:
                camera_info = msg
        elif topic == image_mono_topic:
            if sonar_image is not None and image_mono is None:
                image_mono = msg

    # Handle potential last set in the bagfile
    if sonar_image is not None:
        if drawn_sonar is not None and image_mono is not None and camera_info is not None:
            yield(sonar_image, drawn_sonar, camera_info, image_mono)


def get_black_squares(board):
    """
    Return coordinates (in meters) of the center of every black square on the input charuco board

    Assumes that top-left square is an aruco tag
    Black squares are numbered in row-major order, starting with 0

    """
    ncols, nrows = board.getChessboardSize()
    ss = board.getSquareLength()
    ii = 0
    xs = []
    ys = []
    ids = []
    centers = {}
    for row in range(nrows):
        if row % 2 == 0:
            cols = range(1, ncols, 2)
        else:
            cols = range(0, ncols, 2)
        for col in cols:
            xx = (col + 0.5) * ss
            yy = nrows*ss - (row + 0.5) * ss
            centers[ii] = (xx, yy)
            ii += 1

    return centers
