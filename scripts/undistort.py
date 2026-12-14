import glob
import cv2 as cv
import numpy as np
from natsort import natsorted

M = np.array([[3681.54, 0, 920.82],
              [0, 3681.54, 558.94],
              [0, 0, 1]])

dist = np.array([-0.04226114, 0.0, 0.0, 0.0])

def undistort_frames(data_dir, save_dir):
    '''
    Undistorts images from data_dir and saves them in save_dir
    '''
    source = natsorted(glob.glob(data_dir + '/*.jpeg'))                     # natural sort, so frame order is preserved
    for i, path in enumerate(source):
        img = cv.imread(path)
        img_undistorted = cv.undistort(img, M, dist)
        cv.imwrite(save_dir + f'/{i+1:04d}.jpeg', img_undistorted)