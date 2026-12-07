cmake_minimum_required(VERSION 3.0.2)
project(imaging_sonar_calibration)

find_package(catkin REQUIRED COMPONENTS
  charuco_utils
  cv_bridge
  marine_acoustic_msgs
  rosbag
  rospy
  sensor_msgs
  tf
)

catkin_python_setup()

catkin_package()

catkin_install_python(PROGRAMS
  scripts/sonar_calibration_gui.py
  scripts/data_gen_bags.py
  scripts/calibrate_extrinsics.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
)
