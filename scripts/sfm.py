import glob
import os

import pycolmap
from natsort import natsorted

cam_intrinsics = '3681.54,3681.54,920.82,558.94'

def run_sfm(image_dir, work_dir):
    '''
    Runs COLMAP structure from motion on the images in image_dir.
    Saves the feature database and the reconstructed models in work_dir.
    '''
    db = os.path.join(work_dir, 'database.db')
    output_dir = os.path.join(work_dir, 'output')

    os.makedirs(output_dir, exist_ok=True)

    img_names = [os.path.basename(p) for p in natsorted(glob.glob(image_dir + '/*.jpeg'))]

    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = 'PINHOLE'
    reader_options.camera_params = cam_intrinsics

    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.num_threads = 2 # weak pc :_(
    # these two make matching more robust, which is important during the turns
    extraction_options.sift.estimate_affine_shape = True
    extraction_options.sift.domain_size_pooling = True

    pycolmap.extract_features(db, image_dir, image_names=img_names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader_options, extraction_options=extraction_options, device=pycolmap.Device.cpu)

    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.num_threads = 2

    pycolmap.match_sequential(db, matching_options=matching_options, device=pycolmap.Device.cpu)

    pipeline_options = pycolmap.IncrementalPipelineOptions()
    pipeline_options.num_threads = 2
    # keep the given calibration fixed
    pipeline_options.ba_refine_focal_length = False
    pipeline_options.ba_refine_extra_params = False
    # these are all default values, written here for easier tuning
    pipeline_options.min_num_matches = 15
    pipeline_options.mapper.init_min_num_inliers = 100
    pipeline_options.mapper.abs_pose_min_num_inliers = 30
    pipeline_options.mapper.abs_pose_min_inlier_ratio = 0.25
    pipeline_options.mapper.abs_pose_max_error = 12.0
    pipeline_options.triangulation.min_angle = 1.0

    maps = pycolmap.incremental_mapping(db, image_dir, output_dir, pipeline_options)

    return maps




