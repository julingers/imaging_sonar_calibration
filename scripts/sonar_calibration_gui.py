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
import imaging_sonar_msgs.msg

class EnterPointDialog(QtWidgets.QDialog):
    def __init__(self, point_cb):
        super(EnterPointDialog, self).__init__()
        # This callback will be called with the label that should be removed
        self.setWindowTitle("Select Label")
        self.point_cb = point_cb
        self.setup_layout()

    def setup_layout(self):
        text_label = QtWidgets.QLabel("Label:")
        self.text_edit = QtWidgets.QLineEdit()
        ok_button = QtWidgets.QPushButton("OK")
        ok_button.clicked.connect(self.handle_ok)
        cancel_button = QtWidgets.QPushButton("Cancel")
        cancel_button.clicked.connect(self.handle_cancel)

        text_row = QtWidgets.QHBoxLayout()
        text_row.addWidget(text_label)
        text_row.addWidget(self.text_edit)

        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(ok_button)
        button_row.addWidget(cancel_button)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(text_row)
        layout.addLayout(button_row)
        self.setLayout(layout)

    def handle_cancel(self):
        # DO nothing, just close the window
        self.done(0)

    def handle_ok(self):
        self.point_cb(self.text_edit.text())
        self.done(0)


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
        self.handle_next_button()
        self.show_charuco()

    def setup_data(self, bagfile):
        self.data_gen = imaging_sonar_calibration.calibration.generate_sensor_pairs(bagfile)
        self.bridge = cv_bridge.CvBridge()
        self.current_timestamp = None

	    # TODO: Implement the labels part of this
        self.good_timestamps, self.skip_timestamps, self.sonar_labels = self.load_state()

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
        # For now, just using cla for simplicity
        #self.annotated_camera_artist = None
        #self.annotated_aruco_artist = None  # Used to plot detected aruco markers
        #self.annotated_charco_artist = None  # Used to plot the charuco corners
        self.annotated_camera_canvas = FigureCanvas(self.annotated_camera_fig)

        self.sonar_camera_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.sonar_camera_ax = self.sonar_camera_fig.add_axes([0,0,1,1])
        self.sonar_camera_ax.axis('off')
        self.sonar_camera_canvas = FigureCanvas(self.sonar_camera_fig)

        col1 = QtWidgets.QVBoxLayout()
        col1_label = QtWidgets.QLabel("Charuco Target")
        col1.addWidget(col1_label)
        col1.addWidget(self.charuco_canvas)

        col2 = QtWidgets.QVBoxLayout()
        col2_label = QtWidgets.QLabel("Camera Image")
        col2.addWidget(col2_label)
        col2.addWidget(self.camera_canvas)

        col3 = QtWidgets.QVBoxLayout()
        col3_label = QtWidgets.QLabel("Annotated (charuco) Camera Image")
        col3.addWidget(col3_label)
        col3.addWidget(self.annotated_camera_canvas)

        col4 = QtWidgets.QVBoxLayout()
        col4_label = QtWidgets.QLabel("Annotated (sonar target) Camera Image")
        col4.addWidget(col4_label)
        col4.addWidget(self.sonar_camera_canvas)

        self.camera_row.addLayout(col1)
        self.camera_row.addLayout(col2)
        self.camera_row.addLayout(col3)
        self.camera_row.addLayout(col4)

        ###################
        # Matplotlib figures for displaying the sonar views

        self.sonar_row = QtWidgets.QHBoxLayout()

        # self.drawn_sonar_fig = matplotlib.figure.Figure(figsize=(5,3))
        # self.drawn_sonar_ax = self.drawn_sonar_fig.add_axes([0,0,1,1])
        # self.drawn_sonar_ax.axis('off')
        # self.drawn_sonar_artist = None
        # self.drawn_sonar_canvas = FigureCanvas(self.drawn_sonar_fig)

        self.polar_sonar_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.polar_sonar_ax = self.polar_sonar_fig.add_axes([0,0,1,1], polar=True)
        #self.polar_sonar_ax.axis('off')
        # TODO: Actually make this work ... I tried to use set_array on the pcolormesh,
        # but it had weird artifacts, so I gave up on it. It's SLOW.
        self.polar_sonar_artist = None
        self.polar_sonar_labels_artist = None
        self.polar_sonar_canvas = FigureCanvas(self.polar_sonar_fig)

        self.sonar_image_fig = matplotlib.figure.Figure(figsize=(5,3))
        self.sonar_image_ax = self.sonar_image_fig.add_axes([0,0,1,1])
        self.sonar_image_ax.axis('off')
        self.sonar_image_artist = None
        self.sonar_image_canvas = FigureCanvas(self.sonar_image_fig)
        self.sonar_image_canvas.mpl_connect('button_press_event', self.handle_sonar_click)

        # col1 = QtWidgets.QVBoxLayout()
        # col1_label = QtWidgets.QLabel("Drawn Sonar Image")
        # col1.addWidget(col1_label, stretch=0)
        # col1.addWidget(self.drawn_sonar_canvas, stretch=1)

        col2 = QtWidgets.QVBoxLayout()
        col2_label = QtWidgets.QLabel("Polar Sonar Image")
        col2.addWidget(col2_label, stretch=0)
        col2.addWidget(self.polar_sonar_canvas, stretch=1)

        col3 = QtWidgets.QVBoxLayout()
        col3_label = QtWidgets.QLabel("Raw Sonar Image")
        col3.addWidget(col3_label, stretch=0)
        col3.addWidget(self.sonar_image_canvas, stretch=1)

        self.sonar_row.addLayout(col1)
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

        # Mark this image as "good" (saves to disk)
        # TODO: Buttons to "unmark" good
        # TODO: Icon to indicate that a given frame has been marked "good"
        self.good_button = QtWidgets.QPushButton("Mark Good")
        self.good_button.clicked.connect(self.handle_good_button)

        # Updates the display to the next/prev data that had ben marked "good"
        # NB: there are two very confusing ways of stepping through the data.
        # 1) Sequentially, using next/skip/next10
        # 2) back/fwd through saved frames, using good/next/prev
        # clicking "next" will always jump you back to whatever comes out of
        # the bag file next; next/prev good buttons are always relative to
        # the current timestamp.
        self.next_good_button = QtWidgets.QPushButton("Next Good")
        self.next_good_button.clicked.connect(self.handle_next_good_button)
        self.prev_good_button = QtWidgets.QPushButton("Prev Good")
        self.prev_good_button.clicked.connect(self.handle_prev_good_button)

        # Mark this image pair as unusable (don't show again)
        self.skip_button = QtWidgets.QPushButton("Skip")
        self.skip_button.clicked.connect(self.handle_skip_button)

        # Remove labels
        self.remove_label_button = QtWidgets.QPushButton("Remove Label")
        self.remove_label_button.clicked.connect(self.handle_remove_label_button)

        self.button_row.addWidget(self.next_button)
        self.button_row.addWidget(self.next10_button)
        self.button_row.addWidget(self.good_button)
        self.button_row.addWidget(self.next_good_button)
        self.button_row.addWidget(self.prev_good_button)
        self.button_row.addWidget(self.skip_button)
        self.button_row.addWidget(self.remove_label_button)

        ###################

        self.layout.addLayout(self.header_row)
        self.layout.addLayout(self.camera_row)
        self.layout.addLayout(self.sonar_row, stretch=1)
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
        xpixels = ncols * square_pixels
        ypixels = nrows * square_pixels
        board_img = self.charuco_board.draw((xpixels, ypixels))
        self.charuco_ax.imshow(board_img, cmap='gray', aspect='equal', interpolation='none')

        scale = square_pixels / self.charuco_board.getSquareLength()
        for label, coord in self.sonar_coords.items():
            xx, yy = coord
            x = xx * scale
            y = ypixels - yy * scale  # Have to correct b/c board origin is lower-left, but image is upper-left
            self.charuco_ax.text(x, y, label, color='red', fontsize=10,
                horizontalalignment='center', verticalalignment='center')

    def handle_next_button(self):
        try:
            # TODO: Our handling of camera info is sketchy -- it is NOT being saved alongside the images.
            # OK for now, since it's fixed throughout the bagfiles, but should be revised
            # if/when I go back and change how we step through the data.
            self.sonar_image, _, self.camera_info, image_mono = next(self.data_gen)
            while self.sonar_image.header.stamp.to_sec() in self.skip_timestamps:
                print("Skipping timestamp: {}".format(self.sonar_image.header.stamp.to_sec()))
                self.sonar_image, _, _, image_mono = next(self.data_gen)
        except Exception as ex:
            print("At end of bagfile!")
            print(ex)
        self.current_timestamp = self.sonar_image.header.stamp.to_sec()

        # TODO: Should probably undistort it?
        self.camera_data = self.bridge.imgmsg_to_cv2(image_mono, "mono8")

        self.update_plots()

    def handle_next10_button(self):
        """
        Useful for fast-forwarding through the data.
        """
        # Skip forward 9 frames then handle the next one.
        # NB -- does not skip additional frames is some of the fast-forwarded
        #    ones were hand-labeled as "skip"
        for _ in range(9):
            _ = next(self.data_gen)
        self.handle_next_button()

    def handle_good_button(self):
        self.good_timestamps.add(self.current_timestamp)
        # NB: using the _camera's_ timestamp for both of 'em, for easier playback.
        camera_filename = "{}/{}_camera.png".format(self.outdir, self.current_timestamp)
        sonar_filename = "{}/{}_sonar.bin".format(self.outdir, self.current_timestamp)
        print("Trying to save data to {}".format(camera_filename))
        if not os.path.exists(camera_filename):
            cv2.imwrite(camera_filename, self.camera_data)
        if not os.path.exists(sonar_filename):
            with open(sonar_filename, 'wb') as fp:
                # NB: Pickle does not play nicely with the rosbag API, since
                #     rosbag relies on duck typing. You can re-load the pickled
                #     file from the same process, but attempts to load it from a
                #     different one will always fail with an error like:
                #     > ModuleNotFoundError: No module named 'tmpwujkj9ik'
                #     If you run `type(self.sonar_image)`:
                #     > tmpq37rwina._imaging_sonar_msgs__SonarImage
                # pickle.dump(self.sonar_image, fp)
                # So, we'll use rosmsg's serialization/deserialization
                # (which is what I should have started with.)
                self.sonar_image.serialize(fp)

        self.save_state()

    def load_from_timestamp(self, timestamp):
        camera_filename = "{}/{}_camera.png".format(self.outdir, timestamp)
        sonar_filename = "{}/{}_sonar.bin".format(self.outdir, timestamp)

        try:
            camera_data = cv2.imread(camera_filename)
        except Exception as ex:
            print("Could not load camera data for timestamp: {}, file: {}".format(timestamp, camera_filename))
            print(ex)
            return

        try:
            with open(sonar_filename, 'rb', buffering=0) as fp:
                sonar_image = imaging_sonar_msgs.msg.SonarImage()
                data = fp.readall()
                sonar_image.deserialize(data)
        except Exception as ex:
            print("Could not load sonar data for timestamp: {}, file: {}".format(timestamp, sonar_filename))
            print(ex)
            return

        # Both reads succeeded, so we can set data!
        self.current_timestamp = timestamp
        self.camera_data = camera_data
        self.sonar_image = sonar_image


    def handle_next_good_button(self):
        # TODO: Need to figure out how to update the view based on loaded sonar/camera,
        #    rather than obtained from bag file
        ts_array = numpy.array(list(self.good_timestamps))
        future_idxs, = numpy.where(ts_array > self.current_timestamp)
        if future_idxs.size == 0:
            print("No future data has been labeled good")
            return
        next_timestamp = numpy.min(ts_array[future_idxs])
        dt = next_timestamp - self.current_timestamp

        self.load_from_timestamp(next_timestamp)
        self.update_plots()

    def handle_prev_good_button(self):
        ts_array = numpy.array(list(self.good_timestamps))
        past_idxs, = numpy.where(ts_array < self.current_timestamp)
        if past_idxs.size == 0:
            print("No previous data has been labeled good")
            return
        prev_timestamp = numpy.max(ts_array[past_idxs])
        dt = self.current_timestamp - prev_timestamp
        self.load_from_timestamp(prev_timestamp)
        self.update_plots()

    def handle_skip_button(self):
        self.skip_timestamps.add(self.current_timestamp)
        self.save_state()
        self.handle_next_button()


    def handle_remove_label_button(self):
        dialog = EnterPointDialog(self.remove_point)
        dialog.exec_()

    def remove_point(self, text):
        # TODO: Actually look for point in the list and remove it / redraw
        if self.current_timestamp in self.sonar_labels:
            label = text.strip().upper()
            # Technically, pop doesn't require checking if the dict contains
            # the key, but we only want to redraw if necessary.
            if label in self.sonar_labels[self.current_timestamp]:
                self.sonar_labels[self.current_timestamp].pop(label, None)
                self.save_state()
                self.update_plots()

    def handle_sonar_click(self, event):
        dialog = EnterPointDialog(lambda x, event=event: self.add_point(event, x))
        dialog.exec_()

    def add_point(self, event, text):
        # TODO: Add validation for text
        label = text.strip().upper()
        if label not in self.sonar_coords.keys():
            print("Cannot add point {}; not valid label".format(label))

        if self.current_timestamp not in self.sonar_labels:
            self.sonar_labels[self.current_timestamp] = {}

        self.sonar_labels[self.current_timestamp][label] = (event.xdata, event.ydata)
        self.save_state()
        self.update_plots()


    def update_plots(self):
        print("Showing sonar data at timestamp: {}".format(self.current_timestamp))
        self.timestamp_label.setText("Sonar timestamp: {}".format(self.current_timestamp))

        # Plot the camera image
        if self.camera_artist is None:
            self.camera_artist = self.camera_ax.imshow(self.camera_data, cmap="gray")
        else:
            self.camera_artist.set_data(self.camera_data)

        # Plot the detected corners
        # TODO: replace CLA with artists...
        self.annotated_camera_ax.cla()
        self.annotated_camera_ax.axis('off')
        self.annotated_camera_ax.imshow(self.camera_data, cmap="gray")

        aruco_corners, aruco_ids, rejected_points = cv2.aruco.detectMarkers(
            self.camera_data, self.aruco_dict)
        if len(aruco_corners) > 0:
            for corner, corner_id in zip(aruco_corners, aruco_ids):
                pt1, pt2, pt3, pt4 = corner[0]
                xx, yy = zip(pt1, pt2, pt3, pt4, pt1)
                self.annotated_camera_ax.plot(xx, yy, 'c')
                self.annotated_camera_ax.text(numpy.mean(xx), numpy.mean(yy),
                                              "{}".format(corner_id[0]), color='c')

            retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                aruco_corners, aruco_ids, self.camera_data, self.charuco_board)

            if charuco_corners is not None:

                for corner, corner_id in zip(charuco_corners, charuco_ids):
                    xx, yy = corner[0]
                    circle = matplotlib.patches.Circle((xx, yy), 5, color='r')
                    self.annotated_camera_ax.add_artist(circle)
                    self.annotated_camera_ax.text(xx+10, yy+10, "{}".format(corner_id[0]), color='r')

        # Plot the projected marker locations
        self.sonar_camera_ax.cla()
        self.sonar_camera_ax.axis('off')
        self.sonar_camera_ax.imshow(self.camera_data, cmap="gray")

        if charuco_corners is not None:
            camera_matrix = numpy.reshape(self.camera_info.K, (3,3))
            success, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                charuco_corners, charuco_ids, self.charuco_board, camera_matrix,
                self.camera_info.D, None, None, False)
            if success:
                rot, _ = cv2.Rodrigues(rvec)
                for label, board_coord in self.sonar_coords.items():
                    object_points = numpy.array([board_coord[0], board_coord[1], 0])
                    # Option 1: object points relative to the board, using
                    # rvec/tvec from estimatePose to transform into camera frame
                    image_coord, _  = cv2.projectPoints(object_points, rvec, tvec,
                                                        camera_matrix, self.camera_info.D)
                    xx, yy = image_coord[0][0]

                    # Option 2: use rvec tvec to transform points into camera frame,
                    # project only corrects for distortion
                    world_coord = tvec + rot @  numpy.reshape(object_points, (3,1))
                    image_coord, _ = cv2.projectPoints(world_coord, 0*rvec, 0*tvec,
                                                       camera_matrix, self.camera_info.D)
                    xx, yy = image_coord[0][0]
                    # don't plot points outside the FOV
                    nrows, ncols, _ = self.camera_data.shape
                    if xx >= 0 and xx < ncols and yy >= 0 and yy < nrows:
                        self.sonar_camera_ax.plot(xx, yy, 'r.')
                        self.sonar_camera_ax.text(xx, yy, label, color='black')
            else:
                print("Could not estimate pose of charuco board from {} corners".format(len(charuco_corners)))

        # Plot the drawn sonar image
        # sonar_data = self.bridge.imgmsg_to_cv2(drawn_sonar, "mono8")
        # if self.drawn_sonar_artist is None:
            # self.drawn_sonar_artist = self.drawn_sonar_ax.imshow(sonar_data, cmap="inferno", clim=[0,128])
        # else:
            # self.drawn_sonar_artist.set_data(sonar_data)

        # The below assumes one byte per intensity; if we want to support
        # additional data depths, will have to change conversion from
        # byte to int, and the clim.
        assert(self.sonar_image.data_size == 1)
        si_data = numpy.array([bb for bb in self.sonar_image.intensities])
        n_ranges = len(self.sonar_image.ranges)
        n_angles = len(self.sonar_image.azimuth_angles)
        si_data = numpy.reshape(si_data, (n_ranges, n_angles))
        extent = [numpy.degrees(self.sonar_image.azimuth_angles[0]),
                  numpy.degrees(self.sonar_image.azimuth_angles[-1]),
                  self.sonar_image.ranges[0], self.sonar_image.ranges[-1]]
        if self.sonar_image_artist is None:
            self.sonar_image_artist = self.sonar_image_ax.imshow(
                si_data, cmap='inferno', vmin=0, vmax=128,
                extent=extent, aspect="auto",
                interpolation="none", origin="lower")
        else:
            self.sonar_image_artist.set_data(si_data)


        theta,radius = numpy.meshgrid(self.sonar_image.azimuth_angles, self.sonar_image.ranges)
        self.polar_sonar_ax.cla()
        if self.polar_sonar_artist is None:
            self.polar_sonar_ax.pcolormesh(
                numpy.pi/2 - theta, radius, si_data, cmap='inferno', vmin=0, vmax=128)
            # TODO: These angles should be calculated, not magic numbers
            self.polar_sonar_ax.set_thetamin(59)
            self.polar_sonar_ax.set_thetamax(121)
            self.polar_sonar_ax.patch.set_facecolor('black')
        else:
            # TODO: This updated the image, but with weird artifacts.
            self.polar_sonar_artist.set_array(si_data.flatten())

        if self.current_timestamp in self.sonar_labels:
            points = self.sonar_labels[self.current_timestamp]
            labels = list(points.keys())

            # I'm sure there's a better way to do this, but I'm blanking on it
            angles = numpy.array([numpy.pi/2 - numpy.radians(nn) for nn, _ in points.values()])
            ranges = numpy.array([nn for _, nn in points.values()])
            self.polar_sonar_ax.plot(angles, ranges, '.', color='white', markersize=1)
            for label, theta, rr in zip(labels, angles, ranges):
                self.polar_sonar_ax.text(theta, rr, label, color='red')

        #####################3
        # Force all relevant figures to redraw

        # self.charuco_canvas doesn't change
        self.camera_canvas.draw()
        self.annotated_camera_canvas.draw()
        self.sonar_camera_canvas.draw()

        # self.drawn_sonar_canvas.draw()
        self.polar_sonar_canvas.draw()
        self.sonar_image_canvas.draw()

    def setup_callbacks(self):
        pass

    def load_state(self):
        filename = "{}/calibration_labels.pkl".format(self.outdir)
        if os.path.exists(filename):
            try:
                with open(filename, "rb") as fp:
                    data = pickle.load(fp)
                # backwards-compatible with previous format
                # TODO: Maybe move this out of the try/except block?
                if "good_timestamps" in data:
                    good = data["good_timestamps"]
                else:
                    good = set()
                return good, data["skip_timestamps"], data["sonar_labels"]

            except Exception as ex:
                print("Could not load labels from: {}".format(filename))
                print("")
                # Intentionally not trying to recover, since we don't wan't
                # to accidentally overwrite a file that the human has
                # already started!
                raise(ex)
        else:
            return set(), set(), {}

    def save_state(self):
        """
        Save the skipped timestamps and the generated labels.
        """
        filename = "{}/calibration_labels.pkl".format(self.outdir)
        with open(filename, "wb") as fp:
            pickle.dump({'good_timestamps': self.good_timestamps,
                         'skip_timestamps': self.skip_timestamps,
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

    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    app = QtWidgets.QApplication(sys.argv)
    window = SensorWindow(args.outdir, args.bagfile)
    window.show()
    sys.exit(app.exec_())
