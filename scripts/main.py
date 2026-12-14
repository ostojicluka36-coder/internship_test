import os
from detection import detect_stop_signs
from undistort import undistort_frames

from sfm2 import run_sfm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

model = os.path.join(PROJECT_ROOT, 'models', 'yolo26', 'yolo26s.pt')
data_dir = os.path.join(PROJECT_ROOT, 'data', 'frames')
undistorted_dir = os.path.join(PROJECT_ROOT, 'data', 'undistorted_frames')
annotated_dir = os.path.join(PROJECT_ROOT, 'data', 'annotated')
results_path = os.path.join(PROJECT_ROOT, 'data', 'results', 'detections.json')
image_dir = os.path.join(PROJECT_ROOT, 'data', 'undistorted_frames')
sfm_dir = os.path.join(PROJECT_ROOT, 'data', 'sfm')

#undistort_frames(data_dir, undistorted_dir)
#detect_stop_signs(model, undistorted_dir, annotated_dir, results_path)
maps = run_sfm(image_dir, sfm_dir)

