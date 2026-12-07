# `calibrate_intrinsics.py` 输入输出说明

执行：python3 ./scripts/calibrate_intrinsics.py

该脚本用于从 ROS bag 中的相机图像标定相机内参。输入是 ROS bag，输出统一写到固定的 `/jl/tmp/intrinsics_20261203/` 目录。脚本没有命令行参数，输入/输出路径都硬编码在代码中。

## 输入

- 输入目录：`/jl/data/sonar_camera_20261203/`
- 输入文件：该目录下所有 `*.bag`（不递归）
- 读取的 topic：`/usb_cam/image_raw`
- 采样方式：每 10 帧取 1 帧（`i % 10 == 0`）
- 图像要求：通过 `CvBridge` 转成 `mono8`，分辨率必须是 `640x480`，否则抛出 `ValueError`
- 标定板：Charuco `11x8`，方格边长 `0.045 m`，marker 边长 `0.03375 m`，字典 `DICT_4X4_250`
- 有效视角筛选：检测到至少 16 个 Charuco 角点，且角点对应的物方点秩为 2
- 验证划分：采样帧中 `(i // 10) % 5 == 0` 的帧作为 holdout，其余用于训练、异常视角剔除和最终拟合

注意：虽然输入 bag 名称是 `sonar_camera_...`，该脚本只读取相机 topic，没有使用 sonar 数据参与标定。

## 输出路径

所有产出文件都写到：

```text
/jl/tmp/intrinsics_20261203/
```

脚本会执行 `ROOT.mkdir(exist_ok=True)` 创建该目录；如果父目录 `/jl/tmp` 不存在会失败。同名文件会被覆盖。

## 产出文件

| 文件 | 说明 |
| --- | --- |
| `per_view.csv` | 每个有效视角的记录，字段包括 `bag`、`frame`、`timestamp`、`corners`、`split`、`rms_px`、`distance_m` |
| `results.json` | 标定结果与验证汇总，包括图像尺寸、标定板参数、`K`、`D`、训练 RMS、训练/拒绝/holdout 视角数、holdout RMS 中位数和 P95、每个 bag 的有效视角数、内参标准差、剔除阈值、验证说明、OpenCV 版本 |
| `camera.yaml` | ROS `camera_info` 风格的内参 YAML，包括 `image_width`、`image_height`、`camera_name`、`camera_matrix`、`distortion_model`、`distortion_coefficients`、`rectification_matrix`、`projection_matrix` |
| `validation.png` | 两张图：Charuco board 中心覆盖范围散点图；各视角重投影 RMS 直方图 |
| `undistortion_comparison.jpg` | 选取一个 holdout 帧，左侧原图、右侧 `cv2.undistort` 去畸变结果，横向拼接 |

## 终端输出

- 每个 bag 打印：`bag 文件名` 和有效视角数
- 最后打印完整的 `results.json` 内容（格式化 JSON）

## 失败条件

- 输入目录不存在或没有 `*.bag` 时，无法收集视角，后续标定/写文件会失败
- 图像分辨率不是 `640x480` 时会抛出 `ValueError`
- 没有任何有效视角时，写 `per_view.csv` 的 `rows[0]` 或后续标定会失败
