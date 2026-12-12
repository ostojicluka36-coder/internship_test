import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
import glob
from natsort import natsorted
from skimage import io
from ultralytics import YOLO

model = YOLO('/run/media/luka/HDD/internship_test/models/yolo26/yolo26s.pt')

# puts every frame in list in ascending order
source = natsorted(glob.glob('/run/media/luka/HDD/internship_test/data/frames/*'))

results = model.predict(source=source, classes=[11], stream=True)

for i, path in enumerate(source):
    result = model.predict(source=path, classes=[11])
    result[0].save(filename=f'/run/media/luka/HDD/internship_test/data/annotated/annotated_{i+1:04d}.jpeg')
