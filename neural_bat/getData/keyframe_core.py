"""关键帧提取 canonical helper（Stage 2a：从 getMAZEdata 复制而来）。

叶子模块：只依赖 numpy/torch/scipy/sklearn/matplotlib/pathlib 与 raw_data_process
的统一平滑，不 import 任何数据集类（getMAZEdata/data_foundationDemo1），从而可被
它们安全继承而无循环导入。

Stage 2a 阶段本模块与 getMAZEdata 内的同名方法内容一致（复制）；MAZE 通过 MRO
仍走自身方法（mixin 休眠），仅用于验证继承链。Stage 2b 让 foundation 也继承本
mixin 并路由到共享主函数，Stage 2c 删除 getMAZEdata 内的重复实现。
"""


import os


import math


import json


import hashlib


import numpy as np


import torch


from pathlib import Path


import matplotlib.pyplot as plt


from scipy.ndimage import gaussian_filter1d


from sklearn.metrics import calinski_harabasz_score, silhouette_score


from sklearn.decomposition import PCA


from sklearn.preprocessing import StandardScaler


try:
    from .raw_data_process import preprocess_neural_data
except ImportError:
    from neural_bat.getData.raw_data_process import preprocess_neural_data


def _normalize_predict_value_keys(predict_value):
    """Return predict_value as a stable set of string keys."""
    if predict_value is None:
        return set()
    if isinstance(predict_value, str):
        return {predict_value}
    try:
        return {str(v) for v in list(predict_value)}
    except TypeError:
        return {str(predict_value)}


_ROLLING_VELOCITY_SMOOTH_FIELD = "rolling_velocity_coords_smooth"


_ROLLING_VELOCITY_SMOOTH_WINDOW_FIELD = "rolling_velocity_coords_smooth_window"


_KEYFRAME_POSITION_KEYS = {"position", "key_frame_pos", "rolling_spatial_coords"}


_KEYFRAME_VELOCITY_KEYS = {"velocity", "key_frame_velocity", "rolling_velocity_coords"}


_KEYFRAME_ACCELERATION_KEYS = {
    "acceleration",
    "key_frame_acceleration",
    "rolling_acceleration_coords",
}


def _keyframe_source_required(predict_keys, source_name):
    if source_name == "position":
        return bool(predict_keys & _KEYFRAME_POSITION_KEYS)
    if source_name == "velocity":
        return bool(predict_keys & _KEYFRAME_VELOCITY_KEYS)
    if source_name == "acceleration":
        return bool(predict_keys & _KEYFRAME_ACCELERATION_KEYS)
    return False


def _keyframe_required_cache_fields(predict_value):
    predict_keys = _normalize_predict_value_keys(predict_value)
    required = []
    if predict_keys & {"key_frame_velocity", "rolling_velocity_coords"}:
        required.extend([
            "key_frame_velocity",
            "key_frame_velocity_current",
            "rolling_velocity_coords",
        ])
    if predict_keys & {"key_frame_acceleration", "rolling_acceleration_coords"}:
        required.extend([
            "key_frame_acceleration",
            "key_frame_acceleration_current",
            "rolling_acceleration_coords",
        ])
    return tuple(required)


def _predict_value_with_keyframe_plan_inputs(predict_value, include_velocity=False):
    predict_keys = set(_normalize_predict_value_keys(predict_value))
    if include_velocity:
        predict_keys.add("rolling_velocity_coords")
    return predict_keys


def _tensor_first_dim(value):
    if value is None or not hasattr(value, "shape") or len(value.shape) == 0:
        return None
    return int(value.shape[0])
