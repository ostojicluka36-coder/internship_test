import glob
import json

from natsort import natsorted
from ultralytics import YOLO


def detect_stop_signs(model, data_dir, save_dir, results_path):
    '''
    Detects stop signs and draws bboxes around them in images from data_dir, saves them in save_dir
    and saves relevant information about the detections in a .json file specified at results_path
    '''

    model = YOLO(model)

    # puts every frame in a list in ascending order
    source = natsorted(glob.glob(data_dir + '/*.jpeg'))
    detections = []
    det_num = 0

    for i, path in enumerate(source):
        # model.track() is used since it assigns id to detections
        # that way we can ignore the second stop sign that is facing away from the camera
        # classes=[11] is stop sign in the COCO dataset
        # botsort gives the best results
        result = model.track(source=path, classes=[11], tracker='botsort.yaml', persist=True, verbose=False)
        if len(result[0].boxes) > 0:
            det_num += 1
            if result[0].boxes.id is not None:
                id = int(result[0].boxes.id[0])
                # intentionally skip None values, there are only 6 frames
                # for which the tracker fails to assign an id
                print(f'{det_num}. detection in: {i+1:04d}.jpeg, id: {id}')


                x1, y1, x2, y2 = result[0].boxes.xyxy[0]
                detection = {
                    'frame': path,
                    'obj_id': id,
                    'bbox': { 'x1': x1.item(), 'x2': x2.item(), 'y1': y1.item(), 'y2': y2.item()}
                }

                detections.append(detection)

        result[0].save(filename=save_dir + f'/{i+1:04d}.jpeg')

    with open(results_path, 'w') as file:
        json.dump(detections, file, indent=4)



