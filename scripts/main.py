import os
from detection import detect_stop_signs
from undistort import undistort_frames

from sfm import run_sfm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

model = os.path.join(PROJECT_ROOT, 'models', 'yolo26', 'yolo26s.pt')
data_dir = os.path.join(PROJECT_ROOT, 'data', 'frames')
undistorted_dir = os.path.join(PROJECT_ROOT, 'data', 'undistorted_frames')
annotated_dir = os.path.join(PROJECT_ROOT, 'data', 'annotated')
detections_path = os.path.join(PROJECT_ROOT, 'data', 'results', 'detections.json')
sfm_dir = os.path.join(PROJECT_ROOT, 'data', 'sfm')

# create the output folders if they dont exist
for folder in (undistorted_dir, annotated_dir, os.path.dirname(detections_path), sfm_dir):
    os.makedirs(folder, exist_ok=True)

if not os.path.isdir(data_dir):
    raise SystemExit(f'Input frames not found: {data_dir}') # a warinng if there are no input images

undistort_frames(data_dir, undistorted_dir)                                 # first we undistort the images
detect_stop_signs(model, undistorted_dir, annotated_dir, detections_path)   # then we run the images through a YOLO model that detects stop signs
maps = run_sfm(undistorted_dir, sfm_dir)                                    # we perform COLMAP structure from motion getting a camera pose for every frame

