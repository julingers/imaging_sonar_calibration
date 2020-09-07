#! /usr/bin/env python3

import argparse
import numpy
import os
import pickle
import sys


import cv2
import cv2.aruco

import rosbag
from sensor_msgs.msg import Image
import cv_bridge

import PyQt5
from PyQt5 import QtGui, QtWidgets

import matplotlib
import matplotlib.figure
from matplotlib.backends.backend_qt5agg import FigureCanvas, NavigationToolbar2QT as NavigationToolbar

import imaging_sonar_calibration
import imaging_sonar_calibration.calibration


class SensorWindow(QtWidgets.QMainWindow):
    def __init__(self, outdir, bagfile):
        super(SensorWindow, self).__init__()

        self.outdir = outdir

        self._main = QtWidgets.QWidget()
        self.setCentralWidget(self._main)

        self.setup_layout()
        self.setup_callbacks()
        self.setup_data(bagfile)

        # Calls that assume more than one of the setup_* have been called
        self.show_next_pair()
        self.show_charuco()

    def setup_data(self, bagfile):
        self.data_gen = imaging_sonar_calibration.calibration.generate_sensor_pairs(bagfile)
        self.bridge = cv_bridge.CvBridge()
        self.current_timestamp = None

	    # TODO: Implement the labels part of this
        self.skip_timestamps, self.sonar_labels = self.load_state()

        # TODO: Make board properties into parameters
        self.aruco_dict, self.charuco_board, self.sonar_coords = self.init_charuco()


    def setup_layout(self):
        # TODO: Three matplotlib figures, labeled
        # * camera image
        # * sonar image
        # * sonar data
        self.layout = QtWidgets.QVBoxLayout(self._main)

        ###################
        # Label row
        self.header_row = QtWidgets.QHBoxLayout()

        self.timestamp_label = QtWidgets.QLabel("Timestamp: None")

        self.header_row.addWidget(self.timestamp_label)

        ###################
        # Matplotlib figures for displaying the Camera views

        self.camera_row = QtWidgets.QHBoxLayout()

        # TODO: Consider annotated camera image showing what charuco markers / corners have been detected?

        self.charuco_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.charuco_ax = self.charuco_fig.add_axes([0,0,1,1])
        self.charuco_ax.axis('off')
        self.charuco_artist = None
        self.charuco_canvas = FigureCanvas(self.charuco_fig)

        self.camera_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.camera_ax = self.camera_fig.add_axes([0,0,1,1])
        self.camera_ax.axis('off')
        self.camera_artist = None
        self.camera_canvas = FigureCanvas(self.camera_fig)

        self.annotated_camera_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.annotated_camera_ax = self.annotated_camera_fig.add_axes([0,0,1,1])
        self.annotated_camera_ax.axis('off')
        self.annotated_camera_artist = None
        self.annotated_camera_canvas = FigureCanvas(self.annotated_camera_fig)

        col1 = QtWidgets.QVBoxLayout()
        col1_label = QtWidgets.QLabel("Charuco Target")
        col1.addWidget(col1_label)
        col1.addWidget(self.charuco_canvas)

        col2 = QtWidgets.QVBoxLayout()
        col2_label = QtWidgets.QLabel("Camera Image")
        col2.addWidget(col2_label)
        col2.addWidget(self.camera_canvas)

        col3 = QtWidgets.QVBoxLayout()
        col3_label = QtWidgets.QLabel("Annotated Camera Image")
        col3.addWidget(col3_label)
        col3.addWidget(self.annotated_camera_canvas)

        self.camera_row.addLayout(col1)
        self.camera_row.addLayout(col2)
        self.camera_row.addLayout(col3)

        ###################
        # Matplotlib figures for displaying the sonar views

        self.sonar_row = QtWidgets.QHBoxLayout()

        self.drawn_sonar_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.drawn_sonar_ax = self.drawn_sonar_fig.add_axes([0,0,1,1])
        self.drawn_sonar_ax.axis('off')
        self.drawn_sonar_artist = None
        self.drawn_sonar_canvas = FigureCanvas(self.drawn_sonar_fig)

        self.sonar_image_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.sonar_image_ax = self.sonar_image_fig.add_axes([0,0,1,1])
        self.sonar_image_ax.axis('off')
        self.sonar_image_artist = None
        self.sonar_image_canvas = FigureCanvas(self.sonar_image_fig)

        col2 = QtWidgets.QVBoxLayout()
        col2_label = QtWidgets.QLabel("Drawn Sonar Image")
        col2.addWidget(col2_label)
        col2.addWidget(self.drawn_sonar_canvas)

        col3 = QtWidgets.QVBoxLayout()
        col3_label = QtWidgets.QLabel("Raw Sonar Image")
        col3.addWidget(col3_label)
        col3.addWidget(self.sonar_image_canvas)

        self.sonar_row.addLayout(col2)
        self.sonar_row.addLayout(col3)

        ###################
        # Buttons for stepping through the data
        self.button_row = QtWidgets.QHBoxLayout()

        # For moving on to the next image pair, without labeling it "bad"
        self.next_button = QtWidgets.QPushButton("Next")
        self.next_button.clicked.connect(self.handle_next_button)
        # Skip 10 images
        self.next10_button = QtWidgets.QPushButton("Next10")
        self.next10_button.clicked.connect(self.handle_next10_button)

        # Mark this image pair as unusable (don't show again)
        self.skip_button = QtWidgets.QPushButton("Skip")
        self.skip_button.clicked.connect(self.handle_skip_button)

        self.button_row.addWidget(self.next_button)
        self.button_row.addWidget(self.next10_button)
        self.button_row.addWidget(self.skip_button)

        ###################

        self.layout.addLayout(self.header_row)
        self.layout.addLayout(self.camera_row)
        self.layout.addLayout(self.sonar_row)
        self.layout.addLayout(self.button_row)

    def init_charuco(self):
        aruco_dict_name = cv2.aruco.DICT_4X4_250
        ncols = 11
        nrows = 8
        checker_size = 0.045  # 45 mm
        # Each white square has:
        # * 1 pixel white border
        # * 1 pixel black border (counts as part of the aruco marker size)
        # * 4x4 pixel aruco marker
        aruco_size = 0.75 * checker_size
        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_name)
        charuco_board = cv2.aruco.CharucoBoard_create(
            ncols, nrows, checker_size, aruco_size, aruco_dict)

        black_squares = imaging_sonar_calibration.calibration.get_black_squares(charuco_board)
        sonar_targets = {'A1': 0, 'A2': 1, 'A3': 5, 'A4': 6, 'A5': 11,
                 'B1': 3, 'B2': 4, 'B3': 9, 'B4': 10, 'B5': 15,
                 'C1': 27, 'C2': 28, 'C3': 33, 'C4': 38, 'C5': 39,
                 'D1': 31, 'D2': 32, 'D3': 37, 'D4':42, 'D5': 43}
        sonar_coords = {label: black_squares[ss] for label, ss in sonar_targets.items()}

        return aruco_dict, charuco_board, sonar_coords



    def show_charuco(self):
        square_pixels = 100
        ncols, nrows = self.charuco_board.getChessboardSize()

        board_img = self.charuco_board.draw((ncols*square_pixels, nrows*square_pixels))
        self.charuco_ax.imshow(board_img, cmap='gray', aspect='equal', interpolation='none')

        scale = square_pixels / self.charuco_board.getSquareLength()
        for label, coord in self.sonar_coords.items():
            xx, yy = coord
            x = xx * scale
            y = yy * scale
            # self.charuco_ax.plot(x, y, '.', color='red')
            self.charuco_ax.text(x, y, label, color='red', fontsize=10,
                horizontalalignment='center', verticalalignment='center')

    def handle_next_button(self):
        self.show_next_pair()

    def handle_next10_button(self):
        """
        Useful for fast-forwarding through the data.
        """
        for _ in range(10):
            _ = next(self.data_gen)
        self.show_next_pair()

    def handle_skip_button(self):
        # TODO: mark the current timestamp as one that should be skipped...
        self.skip_timestamps.add(self.current_timestamp)
        self.save_state()
        self.show_next_pair()


    def show_next_pair(self):
        # TODO: properly skip timestamps
        try:
            sonar_image, drawn_sonar, _, image_mono = next(self.data_gen)
            while sonar_image.header.stamp.to_sec() in self.skip_timestamps:
                print("Skipping timestamp: {}".format(sonar_image.header.stamp.to_sec()))
                sonar_image, drawn_sonar, _, image_mono = next(self.data_gen)
        except Exception as ex:
            print("At end of bagfile!")
            print(ex)

        self.current_timestamp = sonar_image.header.stamp.to_sec()
        print("Showing sonar data at timestamp: {}".format(self.current_timestamp))
        self.timestamp_label.setText("Sonar timestamp: {}".format(self.current_timestamp))

        # Plot the camera image
        # TODO: Should probably undistort it?
        camera_data = self.bridge.imgmsg_to_cv2(image_mono, "mono8")
        if self.camera_artist is None:
            self.camera_artist = self.camera_ax.imshow(camera_data, cmap="gray")
        else:
            self.camera_artist.set_data(camera_data)

        # Plot the drawn sonar image
        sonar_data = self.bridge.imgmsg_to_cv2(drawn_sonar, "mono8")
        if self.drawn_sonar_artist is None:
            self.drawn_sonar_artist = self.drawn_sonar_ax.imshow(sonar_data, cmap="inferno", clim=[0,128])
        else:
            self.drawn_sonar_artist.set_data(sonar_data)

        # The below assumes one byte per intensity; if we want to support
        # additional data depths, will have to change conversion from
        # byte to int, and the clim.
        assert(sonar_image.data_size == 1)
        si_data = numpy.array([bb for bb in sonar_image.intensities])
        n_ranges = len(sonar_image.ranges)
        n_angles = len(sonar_image.azimuth_angles)
        si_data = numpy.reshape(si_data, (n_ranges, n_angles))
        extent = [numpy.degrees(sonar_image.azimuth_angles[0]),
                  numpy.degrees(sonar_image.azimuth_angles[-1]),
                  sonar_image.ranges[0], sonar_image.ranges[-1]]
        if self.sonar_image_artist is None:
            self.sonar_image_ax.imshow(si_data, cmap='inferno', clim=[0, 128],
                                   extent=extent, aspect="auto",
                                   interpolation="none", origin="lower")

        else:
            self.sonar_image_artist.set_data(si_data)

        self.camera_canvas.draw()
        self.drawn_sonar_canvas.draw()
        self.sonar_image_canvas.draw()

    def setup_callbacks(self):
        pass

    def load_state(self):
        filename = "{}/calibration_labels.pkl".format(self.outdir)
        if os.path.exists(filename):
            try:
                with open(filename, "rb") as fp:
                    data = pickle.load(fp)
                return data["skip_timestamps"], data["sonar_labels"]
            except Exception as ex:
                print("Could not load labels from: {}".format(filename))
                print("")
                # Intentionally not trying to recover, since we don't wan't
                # to accidentally overwrite a file that the human has
                # already started!
                raise(ex)
        else:
            return set(), {}

    def save_state(self):
        """
        Save the skipped timestamps and the generated labels.
        """
        filename = "{}/calibration_labels.pkl".format(self.outdir)
        with open(filename, "wb") as fp:
            pickle.dump({'skip_timestamps': self.skip_timestamps,
                         'sonar_labels': self.sonar_labels}, fp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GUI for manually labeling imaging sonar calibration data")
    parser.add_argument("outdir", help="name of file to save manually generated labels. If file already exists, will resume from previous session")
    parser.add_argument("bagfile", help="Path to single bagfile")

    args = parser.parse_args()

    try:
        if not os.path.exists(args.outdir):
            os.makedirs(args.outdir)
    except Exception as ex:
        print("Could not create directory: {}".format(args.outdir))
        print("")
        raise(ex)

    app = QtWidgets.QApplication(sys.argv)
    window = SensorWindow(args.outdir, args.bagfile)
    window.show()
    sys.exit(app.exec_())
