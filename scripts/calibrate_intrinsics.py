import csv
import json
from pathlib import Path
import cv2
import numpy as np
import rosbag
import yaml
from cv_bridge import CvBridge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/jl/tmp/intrinsics_20261203')
cv2.setNumThreads(2)
ROOT.mkdir(exist_ok=True)
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
board = cv2.aruco.CharucoBoard_create(11, 8, .045, .03375, dictionary) # 码字板参数：11x8，方格边长0.045m，标记边长0.03375m
params = cv2.aruco.DetectorParameters_create()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
bridge = CvBridge()
views = []
counts = {}
for bagpath in sorted(Path('/jl/data/sonar_camera_20261203').glob('*.bag')): # 遍历所有bag文件
    n = 0
    with rosbag.Bag(str(bagpath)) as bag:
        for i, (_, msg, stamp) in enumerate(bag.read_messages(topics=['/usb_cam/image_raw'])): # 读取话题/usb_cam/image_raw
            if i % 10:
                continue
            gray = bridge.imgmsg_to_cv2(msg, 'mono8')
            if gray.shape != (480, 640):
                raise ValueError('Image resolution changed')
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            if ids is None:
                continue
            num, cc, ci = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, board)
            if num < 16:
                continue
            obj = board.chessboardCorners[ci.ravel()]
            if np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0)) < 2:
                continue
            views.append(dict(bag=bagpath.name, frame=i, time=stamp.to_sec(), corners=cc, ids=ci,
                              gray=gray, holdout=(i // 10) % 5 == 0))
            n += 1
    counts[bagpath.name] = n
    print(bagpath.name, n, flush=True)

train = [v for v in views if not v['holdout']]
test = [v for v in views if v['holdout']]
def fit(vs):
    return cv2.aruco.calibrateCameraCharucoExtended(
        [v['corners'] for v in vs], [v['ids'] for v in vs], board, (640,480), None, None,
        flags=cv2.CALIB_USE_LU,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-9))
initial = fit(train)
err = initial[-1].ravel()
threshold = max(1.0, float(np.median(err) + 3 * 1.4826 * np.median(np.abs(err - np.median(err)))))
kept = [v for v,e in zip(train,err) if e <= threshold]
result = fit(kept)
rms, K, D, rvecs, tvecs, stdK, stdExt, per = result
rows = []
for v in views:
    obj = board.chessboardCorners[v['ids'].ravel()]
    ok, r, t = cv2.solvePnP(obj, v['corners'], K, D)
    if not ok:
        continue
    pred = cv2.projectPoints(obj,r,t,K,D)[0]
    e = float(np.sqrt(np.mean(np.sum((pred-v['corners'])**2,axis=2))))
    rows.append(dict(bag=v['bag'], frame=v['frame'], timestamp=v['time'], corners=len(obj),
                     split='holdout' if v['holdout'] else ('train' if any(v is x for x in kept) else 'rejected'),
                     rms_px=e, distance_m=float(np.linalg.norm(t))))
with (ROOT/'per_view.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
testerr=[r['rms_px'] for r in rows if r['split']=='holdout']
report=dict(image_size=[640,480], board=dict(squares=[11,8], square_m=.045, marker_m=.03375,
    dictionary='DICT_4X4_250', note='Geometry follows repository target; physical dimensions assumed, not measured'),
    model='pinhole + plumb_bob (k1,k2,p1,p2,k3)', K=K.tolist(), D=D.ravel().tolist(),
    training_rms_px=float(rms), training_views=len(kept), rejected_views=len(train)-len(kept),
    holdout_views=len(testerr), holdout_median_rms_px=float(np.median(testerr)),
    holdout_p95_rms_px=float(np.percentile(testerr,95)), per_bag_valid_views=counts,
    intrinsic_std=stdK.ravel().tolist(), rejection_threshold_px=threshold,
    validation_note='Interleaved held-out frames; temporally correlated, not independent acquisition validation',
    opencv=cv2.__version__)
(ROOT/'results.json').write_text(json.dumps(report,indent=2))
P=np.zeros((3,4)); P[:3,:3]=K
cal=dict(image_width=640,image_height=480,camera_name='usb_cam',
    camera_matrix=dict(rows=3,cols=3,data=K.ravel().tolist()), distortion_model='plumb_bob',
    distortion_coefficients=dict(rows=1,cols=5,data=D.ravel().tolist()),
    rectification_matrix=dict(rows=3,cols=3,data=np.eye(3).ravel().tolist()),
    projection_matrix=dict(rows=3,cols=4,data=P.ravel().tolist()))
(ROOT/'camera.yaml').write_text(yaml.safe_dump(cal,sort_keys=False))
fig,ax=plt.subplots(1,2,figsize=(11,4))
for vs,color,label in [(kept,'tab:blue','train'),(test,'tab:orange','holdout')]:
    centers=np.array([v['corners'].mean(axis=0).ravel() for v in vs]); ax[0].scatter(*centers.T,s=8,alpha=.5,label=label)
ax[0].set(xlim=(0,640),ylim=(480,0),title='Board center coverage',xlabel='x / px',ylabel='y / px');ax[0].legend()
for split in ['train','holdout']:
    ax[1].hist([r['rms_px'] for r in rows if r['split']==split],bins=25,alpha=.6,label=split)
ax[1].set(title='Per-view reprojection RMS',xlabel='pixels',ylabel='views'); ax[1].legend()
fig.tight_layout();fig.savefig(str(ROOT/'validation.png'),dpi=150);plt.close(fig)
v=test[len(test)//2]; raw=cv2.cvtColor(v['gray'],cv2.COLOR_GRAY2BGR)
cv2.imwrite(str(ROOT/'undistortion_comparison.jpg'),np.hstack([raw,cv2.undistort(raw,K,D)]))
print(json.dumps(report,indent=2),flush=True)
