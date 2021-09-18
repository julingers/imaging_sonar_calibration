cmake_minimum_required(VERSION 3.0.2)
project(imaging_sonar_calibration)

find_package(catkin REQUIRED COMPONENTS
  acoustic_msgs
  charuco_utils
  cv_bridge
  rosbag
  rospy
  sensor_msgs
  tf
)

catkin_python_setup()

catkin_package()

catkin_install_python(PROGRAMS
  scripts/sonar_calibration_gui.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
