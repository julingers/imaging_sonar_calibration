"""
Utilities for calibrating the imaging sonar
"""

import cv2
import rosbag

import numpy as np
import scipy
import scipy.optimize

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

def image_from_sonar3d(points):
    """
    Project 3D points in the sonar's frame to the R, theta data returned by the sensor.

    Input parameters:
    points -- (xx, yy, zz) Coordinates of point to be transformed; ndarray with shape (3,N)

    Output:
    angles, ranges -- Polar coordinates of point in the sonar image; ndarray with shape (2,N)
    """
    xx = points[0,:]
    yy = points[1,:]
    zz = points[2,:]
    ranges = np.sqrt(xx*xx + yy*yy + zz*zz)
    angles = np.arctan2(yy, xx)
    return np.array([angles, ranges])

def estimateTargetPose(target_points, sonar_points):
    # Initialize the rotation s.t. the target's frame is aligned
    # with the sonar's frame; this helps avoid falling into a local
    # minimum with the target normal pointed away from the sonar
    # TODO: However, it would be better to actually put constraints on the optimization to enforce valid bounds on the rotation vector (magnitude <= 2pi, normal must be pointing towards the sonar.
    # #1 is probably best done by after-the-fact normalization (bounds would just create local extrema along the bounds)
    # #2 is
    initial = (1.2, 1.2, -1.2, 0.0, 0.0, 0.0)
    err0 = calc_projection_error(target_points, sonar_points, initial)
    print("Initial error: {}".format(err0))
    res = scipy.optimize.minimize(lambda x: calc_projection_error(target_points, sonar_points, x),
                              initial, method='Nelder-Mead' )
    #print(res)
    errN = calc_projection_error(target_points, sonar_points, res.x)
    print("Final error: {}".format(errN))

    rvec = np.reshape(res.x[0:3], (3,1))
    tvec = np.reshape(res.x[3:6], (3,1))
    return errN, rvec, tvec


def calc_projection_error(target_points, sonar_points, transform,
        range_resolution = 0.0028, angle_resolution=0.0045):
    """
    Calculate the sum-squared reprojection error between corresponding points in the
    target frame and in the sonar image, given the input transform.

    Returns sum-squared error in pixels, using range/angle resolution to convert.

    Input parameters:
    target_points -- (3,N) np.ndarray. points in the target's frame (will usually be planar, but not required!)
    sonar_points -- (2,N) np.ndarray. Corresponding points in the sonar image.
                   1st column angles, 2nd is ranges. (in radians, meters, NOT pixels)
    transform -- rotation and transformation from the sonar frame (x fwd, y right, z down) to the target frame
    range_resolution -- (in meters)
    angle_resolution -- (in radians)
    """
    rvec = np.reshape(transform[0:3], (3,1))
    tvec = np.reshape(transform[3:6], (3,1))
    rot, _ = cv2.Rodrigues(rvec)

    # Calculate target point locations in image, in meters/radians
    target_sonar_frame = tvec + rot @ target_points;
    # print("Targets, in sonar frame: ", target_sonar_frame)
    target_image_frame = image_from_sonar3d(target_sonar_frame)
    # print("Targets, in image coordinates: ", target_image_frame)

    # Calculate the reprojection error, in pixels
    d_angle = (sonar_points[0,:] - target_image_frame[0,:]) / angle_resolution
    # print("Angle errors: ", d_angle)
    d_range = (sonar_points[1,:] - target_image_frame[1,:]) / range_resolution
    # print("Range errors: ", d_range)
    err = np.sum(d_angle*d_angle + d_range*d_range)
    return err
