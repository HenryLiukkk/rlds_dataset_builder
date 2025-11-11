from typing import Iterator, Tuple, Any

import os
import h5py
import glob
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import sys

sys.path.append('.')
from aloha_put_X_into_the_box_80_demos.conversion_utils import MultiThreadedDatasetBuilder


def process_image(image_data, target_size=(256, 256)):
    """处理图像数据：调整尺寸并确保RGB格式"""
    # 如果图像已经是RGB格式，直接调整尺寸
    if len(image_data.shape) == 3 and image_data.shape[2] == 3:
        img_resized = cv2.resize(image_data, target_size)
        return img_resized
    else:
        # 处理异常情况，返回黑色图像
        return np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)


def _generate_examples(paths) -> Iterator[Tuple[str, Any]]:
    """Yields episodes for list of data paths."""

    def _parse_example(episode_path):
        # Load raw data
        with h5py.File(episode_path, "r") as F:
            actions = F["/action"][()]
            states = F["/observations/qpos"][()]

            # 加载两个相机视角的图像数据
            cam_high_images = F["/observations/images/cam_high"][()]  # 形状: (T, 640, 480, 3)
            cam_right_wrist_images = F["/observations/images/cam_right_wrist"][()]  # 形状: (T, 640, 480, 3)

            # 处理图像数据
            images_high = []  # 主视角图像
            images_right_wrist = []  # 右腕部相机图像

            num_frames = actions.shape[0]

            for i in range(num_frames):
                # 处理主视角图像 (cam_high)
                img_high = process_image(cam_high_images[i])
                images_high.append(img_high)

                # 处理右腕部相机图像 (cam_right_wrist)
                img_right_wrist = process_image(cam_right_wrist_images[i])
                images_right_wrist.append(img_right_wrist)

            images_high = np.array(images_high)
            images_right_wrist = np.array(images_right_wrist)

        # Get language instruction
        # Assumes filepaths look like: "/PATH/TO/ALOHA/PREPROCESSED/DATASETS/<dataset_name>/train/episode_0.hdf5"
        raw_file_string = episode_path.split('/')[
            -3]  # E.g., '/scr/moojink/data/aloha1_preprocessed/put_green_pepper_into_pot/train/episode_0.hdf5' -> put_green_pepper_into_pot
        command = " ".join(raw_file_string.split("_"))

        # Assemble episode: here we're assuming demos so we set reward to 1 at the end
        episode = []
        for i in range(actions.shape[0]):
            episode.append({
                'observation': {
                    'image': images_high[i],  # 主视角图像对应 'cam_high'
                    'right_wrist_image': images_right_wrist[i],  # 右腕部相机图像
                    'state': np.asarray(states[i], np.float32),
                },
                'action': np.asarray(actions[i], dtype=np.float32),
                'discount': 1.0,
                'reward': float(i == (actions.shape[0] - 1)),
                'is_first': i == 0,
                'is_last': i == (actions.shape[0] - 1),
                'is_terminal': i == (actions.shape[0] - 1),
                'language_instruction': command,
            })

        # Create output data sample
        sample = {
            'steps': episode,
            'episode_metadata': {
                'file_path': episode_path
            }
        }

        # If you want to skip an example for whatever reason, simply return None
        return episode_path, sample

    # For smallish datasets, use single-thread parsing
    for sample in paths:
        ret = _parse_example(sample)
        yield ret


class aloha_put_X_into_the_box_80_demos(MultiThreadedDatasetBuilder):
    """DatasetBuilder for example dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
        '1.0.0': 'Initial release.',
    }
    N_WORKERS = 40  # number of parallel workers for data conversion
    MAX_PATHS_IN_MEMORY = 80  # number of paths converted & stored in memory before writing to disk
    # -> the higher the faster / more parallel conversion, adjust based on avilable RAM
    # note that one path may yield multiple episodes and adjust accordingly
    PARSE_FCN = _generate_examples  # handle to parse function from file paths to RLDS episodes

    def _info(self) -> tfds.core.DatasetInfo:
        """Dataset metadata (homepage, citation,...)."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Main camera (cam_high) RGB observation.',
                        ),
                        'right_wrist_image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Right wrist camera RGB observation.',
                        ),
                        'state': tfds.features.Tensor(
                            shape=(7,),
                            dtype=np.float32,
                            doc='Robot joint state (7D right arm).',
                        ),
                    }),
                    'action': tfds.features.Tensor(
                        shape=(7,),
                        dtype=np.float32,
                        doc='Robot arm action.',
                    ),
                    'discount': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Discount if provided, default to 1.'
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward if provided, 1 on final step for demos.'
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on first step of the episode.'
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode.'
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode if it is a terminal step, True for demos.'
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language Instruction.'
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the original data file.'
                    ),
                }),
            }))

    def _split_paths(self):
        """Define filepaths for data splits."""
        return {
            "train": glob.glob(
                "/home/song/LHY/data/real/put_capybara_into_the_box/train/*.hdf5") + glob.glob(
                "/home/song/LHY/data/real/put_NAILONG_into_the_box/train/*.hdf5"),
        }