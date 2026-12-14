import json
import os

import numpy as np
import pycolmap

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
model_dir = os.path.join(PROJECT_ROOT, 'data', 'sfm', 'output', '0')
detections_path = os.path.join(PROJECT_ROOT, 'data', 'results', 'detections.json')

fx, fy, cx, cy =  3681.54, 3681.54, 920.82, 558.94
sign_h = 0.8
sign1_id = 1
sign2_id = 5 # YOLO model assigns this id to sign number 2

rec = pycolmap.Reconstruction(model_dir)
imgs = {im.name: im for im in rec.images.values()}  # now every image can be accessed using its name, example: imgs['0171.jpeg']
detections = json.load(open(detections_path))

def get_detections(obj_id):
    out = []
    for d in detections:
        name = os.path.basename(d['frame'])
        bb = d['bbox']
        h = bb['y2'] - bb['y1']
        w = bb['x2'] - bb['x1']

        if d['obj_id'] == obj_id and name in imgs:
            u, v = (bb['x1'] + bb['x2']) / 2, (bb['y1'] + bb['y2']) / 2
            out.append((name, u, v, h, w))

    return out

# SIGN 1

pts_sign1 = []
frames_sign1 = get_detections(sign1_id)
scale = []

for name, u, v, h, w in frames_sign1:
    hw, hh = 0.3 * w, 0.3 * h         # only taking into account central 60% of the points
    for p in imgs[name].points2D:
        if p.has_point3D() and abs(p.xy[0] - u) < hw and abs(p.xy[1] - v) < hh:
            P1_i = rec.points3D[p.point3D_id].xyz
            pts_sign1.append(P1_i) #  corresponding 3D points are expressed in a world frame

P1 = np.median(np.array(pts_sign1), axis=0) # location of the first sign in model units, median is more robust than just a normal average

P1_h = np.append(P1, 1.0) # we append 1 so we can multiply it with a homogeneous matrix
for name, u, v, h, w in frames_sign1:
    T = imgs[name].cam_from_world()
    Z_model = (T.matrix() @ P1_h)[2]
    Z_metric = fx * sign_h / h       # pinhole model
    scale.append(Z_metric / Z_model) # use this to estimate how many meters are in one model unit

m = np.median(scale)


# SIGN 2

frames_sign2 = get_detections(sign2_id)
pts_sign2 = []

# couldn't use 3d points since colmap couldn't generate any for sign 2
for name, u, v, h, w in frames_sign2:
    T = imgs[name].cam_from_world()
    Z = fy * sign_h / h
    P2_cam = Z * np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    P2_world = (T.inverse().matrix() @ np.append(P2_cam / m, 1.0)) # we write P2_cam / m to convert meters to model units
    pts_sign2.append(P2_world)

P2 = np.median(np.array(pts_sign2), axis=0)

d = m * np.linalg.norm(P2 - P1)
print(f'm = {m:.4f} m per model unit')
print(f'Euclidean distance between two stop signs is: {d:.2f} m')

