from detection import detect_stop_signs

model = '/run/media/luka/HDD/internship_test/models/yolo26/yolo26s.pt'
data_dir = '/run/media/luka/HDD/internship_test/data/frames'
save_dir = '/run/media/luka/HDD/internship_test/data/annotated'
results_path = '/run/media/luka/HDD/internship_test/data/results/detections.json'

detect_stop_signs(model, data_dir, save_dir, results_path)