import os
from detection import detect_stop_signs
from undistort import undistort_frames

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

model = os.path.join(PROJECT_ROOT, 'models', 'yolo26', 'yolo26s.pt')
data_dir = os.path.join(PROJECT_ROOT, 'data', 'frames')
undistorted_dir = os.path.join(PROJECT_ROOT, 'data', 'undistorted_frames')
annotated_dir = os.path.join(PROJECT_ROOT, 'data', 'annotated')
results_path = os.path.join(PROJECT_ROOT, 'data', 'results', 'detections.json')

undistort_frames(data_dir, undistorted_dir)
detect_stop_signs(model, undistorted_dir, annotated_dir, results_path)