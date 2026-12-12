"""MAZE data adapter adapted for the Neural BAT release.

Original notices and licenses for the PyTorch Vision and NeuroBench code follow.

BSD 3-Clause License

Copyright (c) Soumith Chintala 2016, 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

"""

"""
This file contains code from PyTorch Vision (https://github.com/pytorch/vision) which is licensed under BSD 3-Clause License.
These snippets are the Copyright (c) of Soumith Chintala 2016. All other code is the Copyright (c) of the NeuroBench Developers 2023.
"""


from torch.utils.data import Dataset


import os


import torch


import math


import hashlib


import json


import numpy as np


import h5py


from scipy.signal import convolve2d


from neural_bat.getData.raw_data_process import preprocess_neural_data


from sklearn.metrics import calinski_harabasz_score, silhouette_score


from urllib.error import URLError


import matplotlib.pyplot as plt


import stork


import logging


import pickle


logger = logging.getLogger(__name__)


def _resample_nwb_dataset_compat(dataset, target_bin_ms):
    """Resample NLB data while tolerating pandas' stricter freq validation.

    Some MAZE NWB files expose an out-of-order TimedeltaIndex. Sort the rows
    before resampling so pandas can use range-based trial slicing even when a
    trial boundary does not fall exactly on the 4 ms grid. If the index still
    contains gaps, ``nlb_tools.NWBDataset.resample`` has already replaced
    ``dataset.data`` with the downsampled frame when its final ``index.freq``
    metadata assignment raises. That metadata is not used by
    ``make_trial_data``; ``dataset.bin_width`` is.
    """

    if not dataset.data.index.is_monotonic_increasing:
        dataset.data = dataset.data.sort_index(kind="mergesort")
        logger.warning(
            "Sorted a non-monotonic NLB time index before %sms resampling.",
            target_bin_ms,
        )

    try:
        dataset.resample(target_bin_ms)
    except ValueError as exc:
        message = str(exc)
        freq_metadata_error = (
            "Inferred frequency None" in message
            and "does not conform to passed frequency" in message
        )
        if not freq_metadata_error:
            raise

        dataset.bin_width = target_bin_ms
        logger.warning(
            "NLB resampling completed, but pandas rejected the %sms index.freq "
            "metadata because the source index is not strictly regular; "
            "continuing with bin_width=%sms.",
            target_bin_ms,
            target_bin_ms,
        )


import hydra


from omegaconf import DictConfig


from hydra.utils import to_absolute_path


from pathlib import Path


import torch.nn.functional as F


from .nwb_interface import NWBDataset


from .nwb_interface import NWBDataset


import pandas as pd


from mpl_toolkits.mplot3d import Axes3D


from sklearn.linear_model import Ridge


from sklearn.model_selection import GridSearchCV


from sklearn.decomposition import PCA


from sklearn.preprocessing import StandardScaler


from .raw_data_process import *


from scipy.signal import find_peaks


from scipy.ndimage import gaussian_filter1d


def _compute_position_xy_stats(position):
    pos = torch.as_tensor(position, dtype=torch.float32)
    if pos.ndim == 1:
        pos = pos.reshape(-1, 2)
    pos = pos[..., :2].reshape(-1, 2)
    mean = pos.mean(dim=0)
    std = pos.std(dim=0)
    std = torch.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0)
    std = torch.where(torch.abs(std) < 1e-8, torch.ones_like(std), std)
    return mean.detach().clone(), std.detach().clone()


_KEYFRAME_CURRENT_LABEL_FIELDS = {
    "key_frame_pos": ("position", "key_frame_current"),
    "key_frame_velocity": ("velocity", "key_frame_velocity_current"),
    "key_frame_acceleration": ("acceleration", "key_frame_acceleration_current"),
}


_KEYFRAME_ROLLING_LABEL_FIELDS = {
    "rolling_spatial_coords": ("position", "rolling_spatial_coords"),
    "rolling_velocity_coords": ("velocity", "rolling_velocity_coords"),
    "rolling_acceleration_coords": ("acceleration", "rolling_acceleration_coords"),
}


def _safe_standardize_tensor(value, mean, std):
    """Standardize and clamp invalid numeric values without changing shape."""
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if not isinstance(mean, torch.Tensor):
        mean = torch.as_tensor(mean, dtype=value.dtype, device=value.device)
    else:
        mean = mean.to(device=value.device, dtype=value.dtype)
    if not isinstance(std, torch.Tensor):
        std = torch.as_tensor(std, dtype=value.dtype, device=value.device)
    else:
        std = std.to(device=value.device, dtype=value.dtype)

    valid_std = torch.isfinite(std) & (torch.abs(std) > 1e-12)
    std = torch.where(valid_std, std, torch.ones_like(std))
    out = (value - mean) / std
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _label_standardization_stats(value):
    if value.ndim <= 1:
        return value.mean(), value.std()
    reduce_dims = tuple(range(value.ndim - 1))
    return value.mean(dim=reduce_dims), value.std(dim=reduce_dims)


class DatasetLoader_MAZE:
    def __init__(
            self,
            basepath,
            num_steps=1,
            dt=0.004,
            ratio_val=0.1,  ###
            biological_delay=0,
            spike_sorting=False,
            label_series=False,
            random_val=False,
            extend_data=True,
            sample_duration=2,
            bin_width=None,
            stride=None,
            remove_segments_inactive=False,
            dtype=torch.float32,
            p_drop=0.0,
            p_insert=0.0,
            jitter_sigma=0.0,
            predict_value='velocity',
            testFlag=False,
            continuous_trial=True,
            continuous_test_trial=True,
            mix_continuous_uncontinuous=False,
            trial_map = False,
            output_feedback_add_keyFrame = False,
            test_barrier_only = False,
            test_no_barrier_only = False,
            continuous_test_BarrierTargetMask = False,
            ras_data=True,
            Aug_Train_BarrierTargetMask=False,
            Aug_Train_Synthetic_Trajectory=False,
            Aug_Train_Target_add=False,
            Aug_Train_BarrierTargetMask_only=False,
            keyframe_soft_rolling_coords=False,
            keyframe_soft_rolling_window=15,
            keyframe_soft_rolling_confidence_power=1.0,
            keyframe_plan_include_velocity=False,
            keyframe_use_smooth_rolling_velocity_coords=False,
            keyframe_rolling_velocity_smooth_window=5,
            trial_map_canvas_mode="fixed",
            trial_map_canvas_n_sigma=4.0,
            trial_map_canvas_target_px=3.0,
            trial_map_cursor_interp=1,
            trial_map_feedback_future_horizon=0,
            trial_align_field="go_cue_time",
            trial_align_start=0,
            trial_align_end=None,
            eval_interval_mode="full",
            eval_interval_start=-0.05,
            eval_interval_end=0.65,

    ):
        """Initialize

        Args:
            basepath (str): the path to the data folder
            filename (str): the name of the specific data file to load
            num_steps (int, optional): Argument for the Neurobench dataloader. Should be 1. Defaults to 1.
            dt (float, optional): Time step, should be 0.004 for the monkey data. Defaults to 0.004.
            ratio_val (list, optional): Ratio for validation set. Defaults to 0.25
            biological_delay (int, optional): Delay of readout w.r.t input. Defaults to 0.
            spike_sorting (bool, optional): If True, using single unit activities, otherwise multi unit activities. Defaults to False.
            label_series (bool, optional): Some neurobench argument. Just leave as is. Defaults to False.
            random_val (bool, optional): If True, samples the validation samples randomly from the train data. Otherwise takes the last samples. Defaults to False.
            extend_data (bool, optional): If true, extends the data to overlapping samples. Defaults to True.
            sample_duration (int, optional): sample duration in seconds. Defaults to 2.
            bin_width (_type_, optional): Some neurobench argument. Just leave as is. Defaults to None.
            stride (_type_, optional): Some neurobench argument. Just leave as is. Defaults to None.
            remove_segments_inactive (bool, optional): Some neurobench argument. Just leave as is. Defaults to False.
            dtype (_type_, optional): The dtype of the datasets. Defaults to torch.float32.
        """

        self.SAMPLING_RATE = 1 / dt

        self.basepath = basepath
        self.num_steps = num_steps
        self.dt = dt
        self.ratio_val = ratio_val
        self.biological_delay = biological_delay
        self.spike_sorting = spike_sorting
        self.label_series = label_series
        self.random_val = random_val
        self.extend_data = extend_data
        self.sample_duration = sample_duration
        self.remove_segments_inactive = remove_segments_inactive
        self.dtype = dtype
        self.p_drop = p_drop
        self.p_insert = p_insert
        self.jitter_sigma = jitter_sigma
        self.predict_value = predict_value
        self.testFlag = testFlag
        self.continuous_trial = continuous_trial
        self.continuous_test_trial = continuous_test_trial
        self.mix_continuous_uncontinuous = mix_continuous_uncontinuous
        self.trial_map = trial_map
        self.output_feedback_add_keyFrame = output_feedback_add_keyFrame
        self.keyframe_plan_include_velocity = bool(keyframe_plan_include_velocity)
        self.test_barrier_only = test_barrier_only
        self.test_no_barrier_only = test_no_barrier_only
        self.continuous_test_BarrierTargetMask = continuous_test_BarrierTargetMask
        self.ras_data = ras_data
        self.Aug_Train_BarrierTargetMask = Aug_Train_BarrierTargetMask
        self.Aug_Train_Synthetic_Trajectory = Aug_Train_Synthetic_Trajectory
        self.Aug_Train_Target_add = Aug_Train_Target_add
        self.Aug_Train_BarrierTargetMask_only = Aug_Train_BarrierTargetMask_only
        self.keyframe_soft_rolling_coords = bool(keyframe_soft_rolling_coords)
        self.keyframe_soft_rolling_window = int(keyframe_soft_rolling_window)
        self.keyframe_soft_rolling_confidence_power = float(keyframe_soft_rolling_confidence_power)
        self.keyframe_use_smooth_rolling_velocity_coords = bool(
            keyframe_use_smooth_rolling_velocity_coords
        )
        self.keyframe_rolling_velocity_smooth_window = int(
            keyframe_rolling_velocity_smooth_window
        )
        self.trial_map_canvas_mode = trial_map_canvas_mode
        self.trial_map_canvas_n_sigma = float(trial_map_canvas_n_sigma)
        self.trial_map_canvas_target_px = float(trial_map_canvas_target_px)
        self.trial_map_cursor_interp = int(trial_map_cursor_interp)
        self.trial_map_feedback_future_horizon = int(trial_map_feedback_future_horizon or 0)
        self.trial_align_field = trial_align_field
        self.trial_align_start = trial_align_start
        self.trial_align_end = trial_align_end
        self.eval_interval_mode = eval_interval_mode
        self.eval_interval_start = float(eval_interval_start)
        self.eval_interval_end = float(eval_interval_end)

        if bin_width is None:
            self.bin_width = self.dt
        else:
            self.bin_width = bin_width
        if stride is None:
            self.stride = self.dt
        else:
            self.stride = stride

        # self.fileName = 'mice3689_0525.mat'

        # self.random_val=False
        # self.ratio_val=0.1
        # self.extend_data=True
        # self.dt = 0.004
        # self.sample_duration = 10
        self.n_time_steps = int(sample_duration / dt)
        # self.n_time_steps=500

        # self.dtype = torch.float32

        # self.p_drop = 0
        # self.p_insert = 0
        # self.jitter_sigma = 0

        return

    def _resolve_keyframe_label_attr(self, source_dataset, out_key, attr_name):
        if (
            out_key == "rolling_velocity_coords"
            and self.keyframe_use_smooth_rolling_velocity_coords
        ):
            smooth_attr = _ROLLING_VELOCITY_SMOOTH_FIELD
            if hasattr(source_dataset, smooth_attr) and getattr(source_dataset, smooth_attr) is not None:
                return smooth_attr
            print(
                "[KeyFrame] Requested smooth rolling velocity labels, but "
                f"{smooth_attr} is not available; falling back to {attr_name}."
            )
        return attr_name

    def get_single_session_data(self, filename, nb_inputs=192 , with_PMd=False, zscore=False):

        dataset = PrimateReaching(
            file_path=self.basepath,
            filename=filename,
            num_steps=self.num_steps,
            train_ratio=0.7,  # Hardcoded here for 25 % test split
            bin_width=self.bin_width,
            biological_delay=self.biological_delay,
            remove_segments_inactive=self.remove_segments_inactive,
            stride=self.dt,
            predict_value=self.predict_value,
            key_frame_extract=self.output_feedback_add_keyFrame,
            keyframe_soft_rolling_coords=self.keyframe_soft_rolling_coords,
            keyframe_soft_rolling_window=self.keyframe_soft_rolling_window,
            keyframe_soft_rolling_confidence_power=self.keyframe_soft_rolling_confidence_power,
            keyframe_plan_include_velocity=self.keyframe_plan_include_velocity,
            keyframe_use_smooth_rolling_velocity_coords=self.keyframe_use_smooth_rolling_velocity_coords,
            keyframe_rolling_velocity_smooth_window=self.keyframe_rolling_velocity_smooth_window,
            trial_align_field=self.trial_align_field,
            trial_align_start=self.trial_align_start,
            trial_align_end=self.trial_align_end,
            eval_interval_start=self.eval_interval_start,
            eval_interval_end=self.eval_interval_end,
        )
        dataset_test = dataset
        print(filename, '__total_data_len:', len(dataset.samples[:, 0]))
        predict_keys = _normalize_predict_value_keys(self.predict_value)
        raw_position_for_trial_map = None
        if self.trial_map:
            if isinstance(dataset.labels, dict) and "position" in dataset.labels:
                raw_position_for_trial_map = dataset.labels["position"]
            elif "position" in predict_keys and isinstance(dataset.labels, torch.Tensor):
                raw_position_for_trial_map = dataset.labels
        if isinstance(dataset.labels, dict):
            assert all(len(dataset.samples[:, 0]) == len(dataset.labels[key][:, 0])
                       for key in dataset.labels.keys()), \
                "Samples and labels have different length!"

        """Loads data of a single session and returns a tuple of stork RasDatasets containing the train, val and test data.

                Returns:
                    tuple of stork RasDatasets: Train, val and test datasets
                """

        # Sum train & validation data (75 %) and make own validation split ##合并验证集和测试集
        ind_tv = dataset.ind_train + dataset.ind_val

        # Effective validation ratio = val_ratio / 0.75  ## 验证集的有效比例，重新划分验证集
        n_val=int(np.round(dataset.segmentsNum  * self.ratio_val))  ##　验证集的大小

        ## 如果 self.random_val 为 True，则从 ind_tv 中随机选择 n_val 个样本作为验证集，并将剩余的样本作为训练集。
        ## 否则，按照顺序分割训练集和验证集。
        if self.random_val:
            start_idx = np.random.choice(a=ind_tv[:-n_val], size=1)[0]
            ind_val = np.array(ind_tv[start_idx: start_idx + n_val])
            ind_train = np.array(sorted(set(ind_tv) - set(ind_val)))
        else:
            ind_train = np.array(ind_tv[:-n_val])
            ind_val = np.array(sorted(set(ind_tv) - set(ind_train)))

        if self.testFlag:
            # ind_train = np.array([140, 407, 485, 151, 607])
            # ind_train = np.array([1, 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30])
            ind_train = np.arange(1, 121)
            # ind_train = np.arange(1, 41)
            # ind_train = np.array([140, 141, 142])
            # ind_train = np.array([140])
            # ind_val = np.array([153, 154, 155, 156, 157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180])
            ind_val = np.arange(301, 361)
            # ind_val = np.arange(301, 321)
            # ind_val = np.array([153])
            # ind_val = np.array([153, 154, 155])
            # [140, 151, 407, 485, 607, 662, 714, 718, 809, 831, 961, 1078, 1188, 1361, 1703, 1777, 1927, 2068, 2105]
        if zscore:
            spikes = dataset.samples
            spikes_testdat = dataset_test.samples
            if isinstance(dataset.labels, dict):
                labels = {}
                labels_testdat = {}
                label_stats = {}

                for key, value in dataset.labels.items():
                    tmp_mean, tmp_std = _label_standardization_stats(value)
                    label_stats[key] = (tmp_mean, tmp_std)
                    if key in predict_keys:
                        labels[key] = _safe_standardize_tensor(value, tmp_mean, tmp_std)
                    if key in predict_keys and key in dataset_test.labels:
                        labels_testdat[key] = _safe_standardize_tensor(
                            dataset_test.labels[key], tmp_mean, tmp_std
                        )

                def _add_keyframe_fields(dst, source_dataset, allowed_keys):
                    for out_key, (base_key, attr_name) in _KEYFRAME_CURRENT_LABEL_FIELDS.items():
                        if (
                            self.output_feedback_add_keyFrame
                            and out_key in allowed_keys
                            and base_key in label_stats
                            and hasattr(source_dataset, attr_name)
                        ):
                            mean, std = label_stats[base_key]
                            dst[out_key] = _safe_standardize_tensor(
                                getattr(source_dataset, attr_name), mean, std
                            )
                    for out_key, (base_key, attr_name) in _KEYFRAME_ROLLING_LABEL_FIELDS.items():
                        attr_name = self._resolve_keyframe_label_attr(
                            source_dataset, out_key, attr_name
                        )
                        if (
                            self.output_feedback_add_keyFrame
                            and out_key in allowed_keys
                            and base_key in label_stats
                            and hasattr(source_dataset, attr_name)
                        ):
                            mean, std = label_stats[base_key]
                            rolling = _safe_standardize_tensor(
                                getattr(source_dataset, attr_name), mean, std
                            )
                            dst[out_key] = rolling.reshape(rolling.shape[0], -1)
                    if (
                        self.output_feedback_add_keyFrame
                        and "temporal_confidence" in allowed_keys
                        and hasattr(source_dataset, "temporal_confidence")
                    ):
                        dst["temporal_confidence"] = torch.nan_to_num(
                            source_dataset.temporal_confidence.reshape(-1, 1),
                            nan=0.0, posinf=0.0, neginf=0.0,
                        )

                _add_keyframe_fields(labels, dataset, predict_keys)
                _add_keyframe_fields(labels_testdat, dataset_test, predict_keys)

                if self.trial_map and "position" in label_stats:
                    self.trial_map_pos_mean, self.trial_map_pos_std = label_stats["position"]
                    input_keyframe_keys = set(_predict_value_with_keyframe_plan_inputs(
                        predict_keys,
                        include_velocity=self.keyframe_plan_include_velocity,
                    )) | {
                        "key_frame_pos",
                        "rolling_spatial_coords",
                        "temporal_confidence",
                    }
                    tmp_spikes = {
                        "spikes": spikes,
                        "barrier_pos": dataset.barrier_pos,
                        "target_pos": dataset.target_pos,
                    }
                    tmp_spikes_testdat = {
                        "spikes": spikes_testdat,
                        "barrier_pos": dataset_test.barrier_pos,
                        "target_pos": dataset_test.target_pos,
                    }
                    _add_keyframe_fields(tmp_spikes, dataset, input_keyframe_keys)
                    _add_keyframe_fields(tmp_spikes_testdat, dataset_test, input_keyframe_keys)
                    spikes = tmp_spikes
                    spikes_testdat = tmp_spikes_testdat

            else:
                tmp_mean, tmp_std = _label_standardization_stats(dataset.labels)
                labels = dataset.labels = _safe_standardize_tensor(dataset.labels, tmp_mean, tmp_std)
                labels_testdat = dataset_test.labels = _safe_standardize_tensor(
                    dataset_test.labels, tmp_mean, tmp_std
                )
        else:
            spikes = dataset.samples
            spikes_testdat = dataset_test.samples
            if isinstance(dataset.labels, dict):
                labels = {
                    key: value for key, value in dataset.labels.items()
                    if key in predict_keys
                }
                labels_testdat = {
                    key: value for key, value in dataset_test.labels.items()
                    if key in predict_keys
                } if isinstance(dataset_test.labels, dict) else dataset_test.labels
            else:
                labels = dataset.labels
                labels_testdat = dataset_test.labels
            if isinstance(labels, dict) and self.output_feedback_add_keyFrame:
                for out_key, (_, attr_name) in _KEYFRAME_CURRENT_LABEL_FIELDS.items():
                    if out_key in predict_keys and hasattr(dataset, attr_name):
                        labels[out_key] = torch.nan_to_num(
                            getattr(dataset, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                    if out_key in predict_keys and isinstance(labels_testdat, dict) and hasattr(dataset_test, attr_name):
                        labels_testdat[out_key] = torch.nan_to_num(
                            getattr(dataset_test, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                for out_key, (_, attr_name) in _KEYFRAME_ROLLING_LABEL_FIELDS.items():
                    attr_name = self._resolve_keyframe_label_attr(dataset, out_key, attr_name)
                    if out_key in predict_keys and hasattr(dataset, attr_name):
                        rolling = torch.nan_to_num(
                            getattr(dataset, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        labels[out_key] = rolling.reshape(rolling.shape[0], -1)
                    attr_name_test = self._resolve_keyframe_label_attr(dataset_test, out_key, attr_name)
                    if out_key in predict_keys and isinstance(labels_testdat, dict) and hasattr(dataset_test, attr_name_test):
                        rolling_test = torch.nan_to_num(
                            getattr(dataset_test, attr_name_test), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        labels_testdat[out_key] = rolling_test.reshape(rolling_test.shape[0], -1)
                if "temporal_confidence" in predict_keys and hasattr(dataset, "temporal_confidence"):
                    labels["temporal_confidence"] = torch.nan_to_num(
                        dataset.temporal_confidence.reshape(-1, 1),
                        nan=0.0, posinf=0.0, neginf=0.0,
                    )
                if (
                    "temporal_confidence" in predict_keys
                    and isinstance(labels_testdat, dict)
                    and hasattr(dataset_test, "temporal_confidence")
                ):
                    labels_testdat["temporal_confidence"] = torch.nan_to_num(
                        dataset_test.temporal_confidence.reshape(-1, 1),
                        nan=0.0, posinf=0.0, neginf=0.0,
                    )
            if self.trial_map:
                input_keyframe_keys = set(_predict_value_with_keyframe_plan_inputs(
                    predict_keys,
                    include_velocity=self.keyframe_plan_include_velocity,
                )) | {
                    "key_frame_pos",
                    "rolling_spatial_coords",
                    "temporal_confidence",
                }
                tmp_spikes = {
                    "spikes": spikes,
                    "barrier_pos": dataset.barrier_pos,
                    "target_pos": dataset.target_pos,
                }
                tmp_spikes_testdat = {
                    "spikes": spikes_testdat,
                    "barrier_pos": dataset_test.barrier_pos,
                    "target_pos": dataset_test.target_pos,
                }
                for out_key, (_, attr_name) in _KEYFRAME_CURRENT_LABEL_FIELDS.items():
                    if out_key in input_keyframe_keys and hasattr(dataset, attr_name):
                        tmp_spikes[out_key] = torch.nan_to_num(
                            getattr(dataset, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                    if out_key in input_keyframe_keys and hasattr(dataset_test, attr_name):
                        tmp_spikes_testdat[out_key] = torch.nan_to_num(
                            getattr(dataset_test, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                for out_key, (_, attr_name) in _KEYFRAME_ROLLING_LABEL_FIELDS.items():
                    attr_name = self._resolve_keyframe_label_attr(dataset, out_key, attr_name)
                    if out_key in input_keyframe_keys and hasattr(dataset, attr_name):
                        rolling_input = torch.nan_to_num(
                            getattr(dataset, attr_name), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        tmp_spikes[out_key] = rolling_input.reshape(rolling_input.shape[0], -1)
                    attr_name_test = self._resolve_keyframe_label_attr(dataset_test, out_key, attr_name)
                    if out_key in input_keyframe_keys and hasattr(dataset_test, attr_name_test):
                        rolling_input_test = torch.nan_to_num(
                            getattr(dataset_test, attr_name_test), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        tmp_spikes_testdat[out_key] = rolling_input_test.reshape(rolling_input_test.shape[0], -1)
                if "temporal_confidence" in input_keyframe_keys and hasattr(dataset, "temporal_confidence"):
                    tmp_spikes["temporal_confidence"] = torch.nan_to_num(
                        dataset.temporal_confidence.reshape(-1, 1),
                        nan=0.0, posinf=0.0, neginf=0.0,
                    )
                if "temporal_confidence" in input_keyframe_keys and hasattr(dataset_test, "temporal_confidence"):
                    tmp_spikes_testdat["temporal_confidence"] = torch.nan_to_num(
                        dataset_test.temporal_confidence.reshape(-1, 1),
                        nan=0.0, posinf=0.0, neginf=0.0,
                    )
                spikes = tmp_spikes
                spikes_testdat = tmp_spikes_testdat

        canvas_mode = str(getattr(self, "trial_map_canvas_mode", "fixed")).lower()
        if self.trial_map and canvas_mode in ("sigma", "normalized") and raw_position_for_trial_map is not None:
            self.trial_map_pos_mean, self.trial_map_pos_std = _compute_position_xy_stats(raw_position_for_trial_map)

        feedback_future_horizon = int(getattr(self, "trial_map_feedback_future_horizon", 0) or 0)
        if feedback_future_horizon > 0:
            labels = add_feedback_future_targets(
                labels,
                feedback_future_horizon,
                time_segments=dataset.time_segments,
                end_inclusive=True,
            )
            labels_testdat = add_feedback_future_targets(
                labels_testdat,
                feedback_future_horizon,
                time_segments=dataset_test.time_segments,
                end_inclusive=True,
            )

        self.ind_train = ind_train
        self.ind_val = ind_val
        self.ind_test = np.array(dataset_test.ind_test)
        self.test_source_trial_ids = dataset_test.raw_trial_ids[self.ind_test].tolist()
        self.test_source_files = sorted(Path(dataset_test.file_path).glob("*train*.nwb"))

        # 将 trial_map 的归一化参数同步到 dataset 上，供调试可视化方法使用。
        if self.trial_map:
            dataset.trial_map_pos_mean = getattr(self, "trial_map_pos_mean", None)
            dataset.trial_map_pos_std = getattr(self, "trial_map_pos_std", None)
            # MAZE 默认 pos_shift=(0,35)，与 to_dataset 中的 add_detailed 保持一致。
            dataset.trial_map_pos_shift = getattr(self, "trial_map_pos_shift", None) or (0, 35)
            dataset.trial_map_canvas_mode = getattr(self, "trial_map_canvas_mode", "fixed")
            dataset.trial_map_canvas_n_sigma = getattr(self, "trial_map_canvas_n_sigma", 4.0)
            dataset.trial_map_canvas_target_px = getattr(self, "trial_map_canvas_target_px", 3.0)
            dataset.trial_map_cursor_interp = getattr(self, "trial_map_cursor_interp", 1)

            # ---- 调试可视化：在 window 切片前查看完整 trial 的环境与轨迹。 ----
            # 需要检查 MAZE target 缩放、trial 边界或 canvas normalization 时取消注释。
            # dataset.plot_trial_map_trajectory(
            #     trial_index_for_show=0,
            #     title=f"MAZE 提取后的完整 trial map: {filename}",
            # )
            # 调试可视化 2：复现 Trial_map_AE_V4/V5 的重建监督目标 gt_map。
            # 默认 pooled=True，对齐 decoder_map/loss 使用的 3x100x100 map；
            # 若 cfg.model.feedback_AE_match_gt_history_to_input=True，同步设为 True。
            # dataset.plot_reconstructed_trial_map(
            #     trial_index_for_show=0,
            #     pos_mean=self.trial_map_pos_mean,
            #     pos_std=self.trial_map_pos_std,
            #     pos_shift=dataset.trial_map_pos_shift,
            #     match_gt_history_to_input=False,
            #     dynamic_map=True,
            #     pooled=True,
            #     title=f"MAZE reconstruction gt_map: {filename}",
            # )
            # dataset.plot_trial_map_trajectory_overlay(
            #     trial_index_for_show=list(range(16)),
            #     pos_mean=self.trial_map_pos_mean,
            #     pos_std=self.trial_map_pos_std,
            #     pos_shift=dataset.trial_map_pos_shift,
            #     title=f"MAZE trajectory overlay: {filename}",
            # )

        # split val and train data into single samples
        # 增加数据量，并将数据切割成规定长度的段落，默认chunk为样本长度的1/10
        # 对于训练集和验证集存在三种情况：
        # 1. 使用所有通道数据作为一个样本
        # 2. 使用M1数据和PMd数据分别作为一个样本
        # 3. 仅使用M1数据作为一个样本
        train_inputs, train_labels, val_inputs, val_labels = self.extend_to_sample(
            dataset.time_segments, spikes, labels,
            nb_inputs=nb_inputs,
            with_PMd = with_PMd,
            mix_trial=self.mix_continuous_uncontinuous,)
        # train_labels["position"][:,:,1] = train_labels["position"][:,:,1]+35
        # aaa = dataset.barrier_pos[462]
        # aaa_idx = []
        # break_step_idx = []
        # b_or_a = []
        # for iiidx in range(train_inputs["spikes"].shape[0]):
        #
        #     for step in range(249):
        #         if (train_inputs["barrier_pos"][iiidx, step] == aaa).all():
        #             aaa_idx.append(iiidx)
        #             b_or_a.append(step)
        #             break
        # for iiidx in aaa_idx:
        #     for step in range(249):
        #         if (train_inputs["barrier_pos"][iiidx, step] != train_inputs["barrier_pos"][iiidx, step + 1]).any():
        #             break_step_idx.append(step + 1)
        #             break
        #         else:
        #             if step == 248:
        #                 break_step_idx.append(0)
        # for iiidx in range(len(aaa_idx)):
        #     iiiiii = aaa_idx[iiidx]
        #     if b_or_a[iiidx] < break_step_idx[iiidx]:
        #         get_trial_map(train_labels["position"][iiiiii,b_or_a[iiidx]:break_step_idx[iiidx]], train_inputs["barrier_pos"][iiiiii, b_or_a[iiidx]], train_inputs["target_pos"][iiiiii, b_or_a[iiidx]])
        #     else:
        #         get_trial_map(train_labels["position"][iiiiii,b_or_a[iiidx]:], train_inputs["barrier_pos"][iiiiii, b_or_a[iiidx]], train_inputs["target_pos"][iiiiii, b_or_a[iiidx]])


        # if self.testFlag:
        #     if isinstance(train_inputs, dict):
        #         for key in train_inputs.keys():
        #             train_inputs[key] = train_inputs[key][0:2400]
        #     else:
        #         train_inputs = train_inputs[0:2400]
        #     if isinstance(train_labels, dict):
        #         for key in train_labels.keys():
        #             train_labels[key] = train_labels[key][0:2400]
        #     else:
        #         train_labels = train_labels[0:2400]
        #     if isinstance(val_inputs, dict):
        #         for key in val_inputs.keys():
        #             val_inputs[key] = val_inputs[key][0:1200]
        #     else:
        #         val_inputs = val_inputs[0:1200]
        #     if isinstance(val_labels, dict):
        #         for key in val_labels.keys():
        #             val_labels[key] = val_labels[key][0:1200]
        #     else:
        #         val_labels = val_labels[0:1200]

        # train_inputs, train_labels = self.separate_trial_mix_data(train_inputs, train_labels)
        # val_inputs, val_labels = self.separate_trial_mix_data(val_inputs, val_labels)


        # Get augmentation kwargs for training dataset 默认为False



        # make it ras datasets
        if self.ras_data:
            if any([self.p_drop > 0, self.p_insert > 0, self.jitter_sigma > 0]):
                data_augmentation_kwargs = dict(
                    data_augmentation=True,
                    p_drop=self.p_drop,
                    p_insert=self.p_insert,
                    sigma_t=self.jitter_sigma
                )
            else:
                data_augmentation_kwargs = {}
            train_ras_data = self.to_ras(train_inputs, train_labels,
                                         **data_augmentation_kwargs)
            val_ras_data = self.to_ras(val_inputs, val_labels)
        else:
            data_augmentation_kwargs = {}
            if self.Aug_Train_BarrierTargetMask:
                data_augmentation_kwargs["augment_Flag_Barrier_Target_Mask"] = True
            if self.Aug_Train_Target_add:
                data_augmentation_kwargs["augment_Flag_Target_Add"] = self.Aug_Train_Target_add
            if self.Aug_Train_Synthetic_Trajectory:
                data_augmentation_kwargs["augment_Flag_Synthetic_Trajectory"] = self.Aug_Train_Synthetic_Trajectory
            if self.Aug_Train_BarrierTargetMask_only:
                data_augmentation_kwargs["augment_Flag_Train_BarrierTargetMask_only"] = self.Aug_Train_BarrierTargetMask_only
            # assert data_augmentation_kwargs=={}, "Data augmentation only supported for RAS data format."
            train_ras_data = self.to_dataset(train_inputs, train_labels, **data_augmentation_kwargs)

            data_augmentation_kwargs = {}
            if self.Aug_Train_BarrierTargetMask:
                data_augmentation_kwargs["augment_Flag_Barrier_Target_Mask"] = True
            if self.Aug_Train_Target_add:
                data_augmentation_kwargs["augment_Flag_Target_Add"] = self.Aug_Train_Target_add
            if self.Aug_Train_BarrierTargetMask_only:
                data_augmentation_kwargs["augment_Flag_Train_BarrierTargetMask_only"] = self.Aug_Train_BarrierTargetMask_only
            val_ras_data = self.to_dataset(val_inputs, val_labels, **data_augmentation_kwargs)

        assert sum(
            bool(getattr(self, attr, False))
            for attr in (
                "test_barrier_only",
                "test_no_barrier_only",
            )
        ) <= 1, "test_barrier_only和test_no_barrier_only不能同时为True"
        if self.test_no_barrier_only:
            assert self.continuous_test_trial==False, "test_no_barrier_only模式下，continuous_test_trial必须为False"
            assert "barrier_pos" in spikes_testdat, "test_no_barrier_only模式下，数据中必须包含barrier_pos信息"

            # 筛选出不含有barrier的trials (barrier_pos全为0)
            nobarrier_ind_test = []
            for ind in self.ind_test:
                start_idx = int(dataset.time_segments[ind, 0])
                end_idx = int(dataset.time_segments[ind, 1])
                # 检查 barrier_pos 是否全为 0
                if torch.all(spikes_testdat["barrier_pos"][start_idx:end_idx+1] == 0):
                    nobarrier_ind_test.append(ind)
            self.ind_test = np.array(nobarrier_ind_test)
            print(f"test_no_barrier_only mode: Filtered test trials to {len(self.ind_test)} trials without barriers.")
        else:
            if self.test_barrier_only:
                assert self.continuous_test_trial==False, "test_barrier_only模式下，continuous_test_trial必须为False"
                assert "barrier_pos" in spikes_testdat, "test_barrier_only模式下，数据中必须包含barrier_pos信息"

                # 筛选出含有barrier的trials (barrier_pos不全为0)
                barrier_ind_test = []
                nobarrier_ind_test = []
                for ind in self.ind_test:
                    start_idx = int(dataset.time_segments[ind, 0])
                    end_idx = int(dataset.time_segments[ind, 1])
                    # 检查 barrier_pos 是否全为 0
                    if torch.any(spikes_testdat["barrier_pos"][start_idx:end_idx+1] != 0):
                        barrier_ind_test.append(ind)
                    else:
                        nobarrier_ind_test.append(ind)
                self.ind_test = np.array(barrier_ind_test)
                print(f"test_barrier_only mode: Filtered test trials to {len(self.ind_test)} trials with barriers.")
            if self.continuous_test_BarrierTargetMask: # 用于将原本存在的barrier\Target进行删除，测试无barrier的实际上有barrier的trial
                assert "barrier_pos" in spikes_testdat, "continuous_test_BarrierTargetMaskcontinuous_test_BarrierTargetMask模式下，数据中必须包含barrier_pos信息"
                assert "target_pos" in spikes_testdat, "continuous_test_BarrierTargetMask模式下，数据中必须包含target_pos信息"
                for ind in self.ind_test:
                    start_idx = int(dataset.time_segments[ind, 0])
                    end_idx = int(dataset.time_segments[ind, 1])
                    # 将 barrier_pos 全部置为 0
                    spikes_testdat["barrier_pos"][start_idx:end_idx+1] = 0
                    # 将 target_pos 全部置为 0
                    spikes_testdat["target_pos"][start_idx:end_idx+1] = 0

        if self.testFlag:
            # self.ind_test = self.ind_test[:1000]
            self.ind_test = self.ind_test[:10]
        test_eval_mask = None
        if self._uses_poyo_eval_interval():
            eval_time_segments = getattr(dataset_test, "eval_time_segments", None)
            if eval_time_segments is None:
                raise ValueError(
                    "[MAZE] eval_interval_mode=poyo_nlb requested, but "
                    "eval_time_segments is unavailable. Refusing to fall back to full metric."
                )
            else:
                test_eval_mask = self._build_test_eval_mask(
                    self.ind_test,
                    dataset.time_segments,
                    eval_time_segments,
                    continusFlag=self.continuous_test_trial,
                )
                if test_eval_mask is None:
                    raise ValueError(
                        "[MAZE] eval_interval_mode=poyo_nlb requested, but "
                        "test eval_mask could not be built."
                    )
                if isinstance(test_eval_mask, list):
                    has_eval_points = any(bool(mask.reshape(-1).any()) for mask in test_eval_mask)
                else:
                    has_eval_points = bool(test_eval_mask.reshape(-1).any())
                if not has_eval_points:
                    raise ValueError(
                        "[MAZE] eval_interval_mode=poyo_nlb produced an empty test eval_mask."
                    )
        test_inputs, test_labels, test_trials = self.get_test_spikes(
            self.ind_test,
            dataset.time_segments,
            spikes_testdat,
            labels_testdat,
            continusFlag = self.continuous_test_trial,
            nb_inputs=nb_inputs,
        )
        if self.continuous_test_trial:
            # test连起来
            # 对于测试集存在两种情况：
            # 1. 使用所有通道数据作为一个样本
            # 2. 仅使用M1数据作为一个样本
            print("test continuous trial")
            # if self.testFlag:
            #     if isinstance(test_inputs, dict):
            #         for key in test_inputs.keys():
            #             test_inputs[key] = test_inputs[key][:, 0:3600, :]
            #     else:
            #         test_inputs = test_inputs[:, 0:3600, :]
            #     if isinstance(test_labels, dict):
            #         for key in test_labels.keys():
            #             test_labels[key] = test_labels[key][:, 0:3600, :]
            #     else:
            #         test_labels = test_labels[:, 0:3600, :]
            if self.ras_data:
                test_ras_data = self.to_ras(test_inputs, test_labels, testFlag=True)
            else:
                test_ras_data = self.to_dataset(test_inputs, test_labels, testFlag=True)
            self._attach_eval_mask(test_ras_data, test_eval_mask)
        else:
            # test不连起来
            # 对于测试集存在两种情况：
            # 1. 使用所有通道数据作为一个样本
            # 2. 仅使用M1数据作为一个样本
            print("test un-continuous trial")
            test_ras_data=[]
            assert isinstance(test_inputs, list) and isinstance(test_labels, list), "Test inputs and labels should be lists when continuous_test_trial is False."
            for i in range(len(test_inputs)):
                tmp_test_inputs = test_inputs[i]
                tmp_test_labels = test_labels[i]
                # if isinstance(tmp_test_inputs, dict):
                #     for key in tmp_test_inputs.keys():
                #         tmp_test_inputs[key] = tmp_test_inputs[key].unsqueeze(0)
                # else:
                #     tmp_test_inputs = tmp_test_inputs.unsqueeze(0)
                # if isinstance(tmp_test_labels, dict):
                #     for key in tmp_test_labels.keys():
                #         tmp_test_labels[key] = tmp_test_labels[key].unsqueeze(0)
                # else:
                #     tmp_test_labels = tmp_test_labels.unsqueeze(0)
                if self.ras_data:
                    test_ras_data.append(
                        self.to_ras(
                            tmp_test_inputs,
                            tmp_test_labels,
                            testFlag=True,
                        )
                    )
                else:
                    test_ras_data.append(
                        self.to_dataset(
                            tmp_test_inputs,
                            tmp_test_labels,
                            testFlag=True,
                        )
                    )
            self._attach_eval_mask(test_ras_data, test_eval_mask)




        # if self.trial_map:
        #     self.trial_map_pos_shift = (0,35)
        #     train_ras_data.add_detailed(self.trial_map_pos_mean, self.trial_map_pos_std, self.trial_map_pos_shift)
        #     val_ras_data.add_detailed(self.trial_map_pos_mean, self.trial_map_pos_std, self.trial_map_pos_shift)
        #     test_ras_data.add_detailed(self.trial_map_pos_mean, self.trial_map_pos_std, self.trial_map_pos_shift)


        return train_ras_data, val_ras_data, test_ras_data

    def extend_spikes(self,
                      trial_indx,
                      data_indx,
                      spike, label,
                      chunksize=10,
                      chunks=None,
                      nb_inputs = 192,
                      with_PMd = False,
                      continuous_trial=True,
                      ):
        print("continuous_trial: ", continuous_trial)
        if chunks == None:
            chunks = self.n_time_steps

        if isinstance(spike, dict):
            extended_spikes = {}
            for key in spike.keys():
                extended_spikes[key] = []
        else:
            extended_spikes = []
        if isinstance(label, dict):
            extended_labels = {}
            for key in label.keys():
                extended_labels[key] = []
        else:
            extended_labels = []
        extended_trials = []

        if continuous_trial:
            end_idx = int(data_indx[trial_indx[-1], 1])
            start_idx = int(data_indx[trial_indx[0], 0])
            for t in range(0, chunks, chunksize):
                if isinstance(spike, dict):
                    curr_spikes = {}
                    for key, value in spike.items():
                        curr_spikes[key] = value[start_idx+t:end_idx+1]
                    splitter = np.arange(
                        self.n_time_steps, curr_spikes["spikes"].shape[0], self.n_time_steps
                    )
                    for key in spike.keys():
                        extended_spikes[key] += np.split(curr_spikes[key], splitter)[:-1]
                else:
                    curr_spikes = spike[start_idx+t:end_idx+1]
                    splitter = np.arange(
                        self.n_time_steps, curr_spikes.shape[0], self.n_time_steps
                    )
                    extended_spikes += np.split(curr_spikes, splitter)[:-1]

                if isinstance(label, dict):
                    curr_labels = {}
                    for key, value in label.items():
                        curr_labels[key] = value[start_idx+t:end_idx+1]
                        extended_labels[key] += np.split(curr_labels[key], splitter)[:-1]
                else:
                    curr_labels = label[start_idx+t:end_idx+1]
                    extended_labels += np.split(curr_labels, splitter)[:-1]

            ## 张量拼接
            if isinstance(extended_spikes, dict):
                for key in extended_spikes.keys():
                    extended_spikes[key] = torch.stack(extended_spikes[key])
            else:
                extended_spikes = torch.stack(extended_spikes)
            if isinstance(extended_labels, dict):
                for key in extended_labels.keys():
                    extended_labels[key] = torch.stack(extended_labels[key])
            else:
                extended_labels = torch.stack(extended_labels)
            extended_trials = trial_indx

        else:
            for tmp_indx in range(trial_indx.shape[0]):

                tmp_trial_indx = trial_indx[tmp_indx]

                # 根据trial_indx选取对应trial的segment
                tmp_startIndx = int(data_indx[tmp_trial_indx, 0])
                tmp_endIndx = int(data_indx[tmp_trial_indx, 1])

                if isinstance(spike, dict):
                    tmp_trial_spikeindx = {}
                    for key, value in spike.items():
                        tmp_trial_spikeindx[key] = value[tmp_startIndx:tmp_endIndx + 1, :]
                else:
                    tmp_trial_spikeindx = spike[tmp_startIndx:tmp_endIndx + 1, :]
                if isinstance(label, dict):
                    tmp_trial_labelindx = {}
                    for key, value in label.items():
                        tmp_trial_labelindx[key] = value[tmp_startIndx:tmp_endIndx + 1, :]
                else:
                    tmp_trial_labelindx = label[tmp_startIndx:tmp_endIndx + 1, :]


                for t in range(0, chunks, chunksize):

                    if isinstance(tmp_trial_spikeindx, dict):
                        curr_spikes = {}
                        for key in tmp_trial_spikeindx.keys():
                            curr_spikes[key] = tmp_trial_spikeindx[key][t:]
                    else:
                        curr_spikes = tmp_trial_spikeindx[t:]
                    if isinstance(tmp_trial_labelindx, dict):
                        curr_labels = {}
                        for key in tmp_trial_labelindx.keys():
                            curr_labels[key] = tmp_trial_labelindx[key][t:]
                    else:
                        curr_labels = tmp_trial_labelindx[t:]

                    if isinstance(curr_spikes, dict):
                        curr_len = curr_spikes["spikes"].shape[0]
                        if curr_len>chunksize:
                            if curr_len < self.n_time_steps/3:
                                continue
                            elif curr_len < self.n_time_steps:
                                # Pad to n_time_steps
                                pad_len = self.n_time_steps - curr_len
                                for key in curr_spikes.keys():
                                    # Assume Tensor (since F.pad is used elsewhere) or Numpy
                                    if isinstance(curr_spikes[key], torch.Tensor):
                                        # Construct padding tuple: (0,0) for all dims except first one, (0, pad_len) for first dim
                                        # F.pad expects padding from last dim to first dim
                                        # So we need (0,0) for last dim, (0,0) for second last, ..., (0, pad_len) for first dim? NO.
                                        # F.pad format: (left, right, left, right...) starting from last dimension.
                                        # To pad the FIRST dimension (dim 0), we need (0,0) pairs for all subsequent dims.
                                        ndim = curr_spikes[key].ndim
                                        pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                        padded_val = F.pad(curr_spikes[key], pad_config)
                                    else:
                                        padded_val = torch.tensor(np.pad(curr_spikes[key], ((0, pad_len),) + ((0,0),)*(curr_spikes[key].ndim-1), 'constant'))
                                    extended_spikes[key].append(padded_val)

                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        if isinstance(curr_labels[key], torch.Tensor):
                                            ndim = curr_labels[key].ndim
                                            pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                            padded_val = F.pad(curr_labels[key], pad_config)
                                        else:
                                            padded_val = torch.tensor(np.pad(curr_labels[key], ((0, pad_len),) + ((0,0),)*(curr_labels[key].ndim-1), 'constant'))
                                        extended_labels[key].append(padded_val)
                                else:
                                    if isinstance(curr_labels, torch.Tensor):
                                        ndim = curr_labels.ndim
                                        pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                        padded_val = F.pad(curr_labels, pad_config)
                                    else:
                                        padded_val = torch.tensor(np.pad(curr_labels, ((0, pad_len),) + ((0,0),)*(curr_labels.ndim-1), 'constant'))
                                    extended_labels.append(padded_val)
                            elif curr_len > self.n_time_steps:
                                splitter = np.arange(
                                    self.n_time_steps, curr_len, self.n_time_steps
                                )
                                for key in curr_spikes.keys():
                                    extended_spikes[key] += np.split(curr_spikes[key], splitter)[:-1]
                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        extended_labels[key] += np.split(curr_labels[key], splitter)[:-1]
                                else:
                                    extended_labels += np.split(curr_labels, splitter)[:-1]
                            else:
                                for key in curr_spikes.keys():
                                    extended_spikes[key].append(curr_spikes[key])
                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        extended_labels[key].append(curr_labels[key])
                                else:
                                    extended_labels.append(curr_labels)
                    else:
                        curr_len = curr_spikes.shape[0]
                        if curr_len > chunksize:
                            if curr_len < self.n_time_steps:
                                pad_len = self.n_time_steps - curr_len
                                if isinstance(curr_spikes, torch.Tensor):
                                    ndim = curr_spikes.ndim
                                    pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                    padded_val = F.pad(curr_spikes, pad_config)
                                else:
                                    padded_val = torch.tensor(np.pad(curr_spikes, ((0, pad_len),) + ((0,0),)*(curr_spikes.ndim-1), 'constant'))
                                extended_spikes.append(padded_val)

                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        if isinstance(curr_labels[key], torch.Tensor):
                                            ndim = curr_labels[key].ndim
                                            pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                            padded_val = F.pad(curr_labels[key], pad_config)
                                        else:
                                            padded_val = torch.tensor(np.pad(curr_labels[key], ((0, pad_len),) + ((0,0),)*(curr_labels[key].ndim-1), 'constant'))
                                        extended_labels[key].append(padded_val)
                                else:
                                    if isinstance(curr_labels, torch.Tensor):
                                        ndim = curr_labels.ndim
                                        pad_config = (0, 0) * (ndim - 1) + (0, pad_len)
                                        padded_val = F.pad(curr_labels, pad_config)
                                    else:
                                        padded_val = torch.tensor(np.pad(curr_labels, ((0, pad_len),) + ((0,0),)*(curr_labels.ndim-1), 'constant'))
                                    extended_labels.append(padded_val)

                            elif curr_len > self.n_time_steps:
                                splitter = np.arange(
                                    self.n_time_steps, curr_len, self.n_time_steps
                                )
                                extended_spikes += np.split(curr_spikes, splitter)[:-1]
                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        extended_labels[key] += np.split(curr_labels[key], splitter)[:-1]
                                else:
                                    extended_labels += np.split(curr_labels, splitter)[:-1]
                            else:
                                extended_spikes.append(curr_spikes)
                                if isinstance(curr_labels, dict):
                                    for key in curr_labels.keys():
                                        extended_labels[key].append(curr_labels[key])
                                else:
                                    extended_labels.append(curr_labels)


                extended_trials += [torch.tensor(tmp_trial_indx)]

            ## 张量拼接
            if isinstance(extended_spikes, dict):
                for key in extended_spikes.keys():
                    extended_spikes[key] = torch.stack(extended_spikes[key])
            else:
                extended_spikes = torch.stack(extended_spikes)
            if isinstance(extended_labels, dict):
                for key in extended_labels.keys():
                    extended_labels[key] = torch.stack(extended_labels[key])
            else:
                extended_labels = torch.stack(extended_labels)
            extended_trials = torch.stack(extended_trials)

        extended_spikes, extended_labels = self.select_brain_area(
            extended_spikes, extended_labels, nb_inputs, with_PMd,
        )

        return (extended_spikes, extended_labels)

        # if trial_map is not None:
        #     return extended_spikes, extended_labels, extended_trials, extended_trial_map
        # else:
        #     return extended_spikes, extended_labels, extended_trials

    def _uses_poyo_eval_interval(self):
        mode = str(getattr(self, "eval_interval_mode", "full")).lower()
        return mode in {
            "poyo",
            "poyo_nlb",
            "nlb",
            "nlb_eval",
            "nlb_eval_intervals",
        }

    def _build_test_eval_mask(self, trial_indx, data_indx, eval_time_segments, continusFlag):
        if eval_time_segments is None:
            return None

        masks = []
        for tmp_indx in range(trial_indx.shape[0]):
            tmp_trial_indx = int(trial_indx[tmp_indx])
            tmp_startIndx = int(data_indx[tmp_trial_indx, 0])
            tmp_endIndx = int(data_indx[tmp_trial_indx, 1])
            trial_len = tmp_endIndx - tmp_startIndx + 1
            trial_mask = torch.zeros(trial_len, dtype=torch.bool)

            eval_start = int(eval_time_segments[tmp_trial_indx, 0])
            eval_end = int(eval_time_segments[tmp_trial_indx, 1])
            local_start = max(0, eval_start - tmp_startIndx)
            local_end = min(trial_len, eval_end - tmp_startIndx + 1)
            if local_end > local_start:
                trial_mask[local_start:local_end] = True
            masks.append(trial_mask)

        if continusFlag:
            return torch.cat(masks, dim=0) if masks else None
        return masks

    @staticmethod
    def _attach_eval_mask(test_ras_data, eval_mask):
        if eval_mask is None:
            return
        if isinstance(test_ras_data, list):
            for dataset, mask in zip(test_ras_data, eval_mask):
                dataset.eval_mask = mask.reshape(-1).bool()
        else:
            test_ras_data.eval_mask = eval_mask.reshape(-1).bool()

    def get_test_spikes(self,
                        trial_indx,
                        data_indx,
                        spike,
                        label,
                        continusFlag = False,
                        nb_inputs=192,
                        with_PMd=False,
                        ):
        if isinstance(spike, dict):
            test_spikes = {}
            for key in spike.keys():
                test_spikes[key] = []
        else:
            test_spikes = []
        if isinstance(label, dict):
            test_labels = {}
            for key in label.keys():
                test_labels[key] = []
        else:
            test_labels = []
        test_trials = []

        # for tmp_indx in range(2):
        for tmp_indx in range(trial_indx.shape[0]):
            tmp_trial_indx=trial_indx[tmp_indx]
            # 根据trial_indx选取对应trial的segment
            tmp_startIndx = int(data_indx[tmp_trial_indx, 0])
            tmp_endIndx = int(data_indx[tmp_trial_indx, 1])
            if isinstance(spike, dict):
                for key, value in spike.items():
                    if "spikes" == key:
                        temp_spikes = value[tmp_startIndx:tmp_endIndx + 1, :]
                        if nb_inputs == 192:
                            test_spikes[key] += [temp_spikes[:, :]]
                        elif nb_inputs == 96:
                            test_spikes[key] += [temp_spikes[:, nb_inputs:]]
                        else:
                            raise ValueError(f"Unknown number of inputs {nb_inputs}.")
                    else:
                        temp_key = value[tmp_startIndx:tmp_endIndx + 1, :]
                        test_spikes[key] +=  [temp_key[:,:]]
            else:
                tmp_trial_spikeindx = spike[tmp_startIndx:tmp_endIndx + 1, :]
                if nb_inputs==192:
                    test_spikes += [tmp_trial_spikeindx[:,:]]
                elif nb_inputs==96:
                    test_spikes += [tmp_trial_spikeindx[:, nb_inputs:]]
                else:
                    raise ValueError(f"Unknown number of inputs {nb_inputs}.")

            if isinstance(label, dict):
                tmp_trial_labelindx = {}
                for key, value in label.items():
                    tmp_trial_labelindx[key] = value[tmp_startIndx:tmp_endIndx + 1, :]
                    test_labels[key] += [tmp_trial_labelindx[key][:,:]]
            else:
                tmp_trial_labelindx = label[tmp_startIndx:tmp_endIndx + 1, :]
                test_labels += [tmp_trial_labelindx[:,:]]

            test_trials += [torch.tensor(tmp_trial_indx)]

        ## 张量拼接
        if continusFlag:
            if isinstance(test_spikes, dict):
                for key in test_spikes.keys():
                    test_spikes[key] = torch.cat(test_spikes[key], dim=0)
                    test_spikes[key] = test_spikes[key].unsqueeze(0)
            else:
                test_spikes = torch.cat(test_spikes, dim=0)
                test_spikes = test_spikes.unsqueeze(0)
            if isinstance(test_labels, dict):
                for key in test_labels.keys():
                    test_labels[key] = torch.cat(test_labels[key], dim=0)
                    test_labels[key] = test_labels[key].unsqueeze(0)
            else:
                test_labels = torch.cat(test_labels, dim=0)
                test_labels = test_labels.unsqueeze(0)
            test_trials = torch.stack(test_trials)
        else:
            if isinstance(test_spikes, dict):
                temp_test_spikes = []
                for i in range(len(test_trials)):
                    temp_test_spikes.append({})
                    for key in test_spikes.keys():
                        temp_test_spikes[i][key] = (test_spikes[key][i].unsqueeze(0))
                test_spikes = temp_test_spikes
            else:
                test_spikes = [test_spike.unsqueeze(0) for test_spike in test_spikes]

            if isinstance(test_labels, dict):
                temp_test_labels = []
                for i in range(len(test_trials)):
                    temp_test_labels.append({})
                    for key in test_labels.keys():
                        temp_test_labels[i][key] = (test_labels[key][i].unsqueeze(0))
                test_labels = temp_test_labels
            else:
                test_labels = [test_label.unsqueeze(0) for test_label in test_labels]


        # test_spikes, test_labels = self.select_brain_area(
        #     test_spikes, test_labels, nb_inputs, with_PMd,
        # )

        return test_spikes, test_labels, test_trials

    def select_brain_area(self, spikes, labels, nb_inputs,  with_PMd=False):
        if labels is None:
            if nb_inputs == 192:
                logger.info("using all channel data")
            elif nb_inputs == 96:
                if with_PMd:
                    logger.info("using PMd channel data and M1 channel data")
                    if isinstance(spikes, dict):
                        for key in spikes.keys():
                            if key == "spikes":
                                spikes[key] = torch.cat((spikes[key][:, :, :nb_inputs], spikes[key][:, :, nb_inputs:]))
                            else:
                                spikes[key] = torch.cat((spikes[key], spikes[key]))
                    else:
                        spikes = torch.cat((spikes[:, :, :nb_inputs], spikes[:, :, nb_inputs:]))
                else:
                    logger.info("using M1 channel data")
                    if isinstance(spikes, dict):
                        spikes["spikes"] = spikes["spikes"][:, :, nb_inputs:]
                    else:
                        spikes = spikes[:, :, nb_inputs:]
            else:
                raise ValueError(f"Unknown number of inputs {nb_inputs}.")

            return spikes
        else:
            if nb_inputs==192:
                logger.info("using all channel data")
            elif nb_inputs==96:
                if with_PMd:
                    logger.info("using PMd channel data and M1 channel data")
                    if isinstance(spikes, dict):
                        for key in spikes.keys():
                            if key == "spikes":
                                spikes[key] = torch.cat((spikes[key][:,:, :nb_inputs],spikes[key][:,:, nb_inputs:]))
                            else:
                                spikes[key] = torch.cat((spikes[key], spikes[key]))
                    else:
                        spikes = torch.cat((spikes[:,:,:nb_inputs],spikes[:,:,nb_inputs:]))
                    if isinstance(labels, dict):
                        for key in labels.keys():
                            labels[key] = torch.cat((labels[key],labels[key]))
                    else:
                        labels = torch.cat((labels,labels))
                else:
                    logger.info("using M1 channel data")
                    if isinstance(spikes, dict):
                        spikes["spikes"] = spikes["spikes"][:,:,nb_inputs:]
                    else:
                        spikes = spikes[:,:,nb_inputs:]
            else:
                raise ValueError(f"Unknown number of inputs {nb_inputs}.")

            return spikes, labels

    def to_ras(self, input, labels, testFlag=False, **data_augmentation_kwargs):

        if isinstance(input, list) and not testFlag:
            dataset = []

            for ip, lb in zip(input, labels):
                if isinstance(ip, dict):
                    ip = convert_dict_labels_to_list(ip)
                if isinstance(lb, dict):
                    lb = convert_dict_labels_to_list(lb)

                ras_data = [[[], []] for _ in ip]

                for i, sample in enumerate(ip):
                    for j in range(sample.shape[-1]):
                        spike_times = np.where(sample[:, j] == 1)[0].tolist()
                        ras_data[i][0] += spike_times
                        ras_data[i][1] += [j] * len(spike_times)
                    ras_data[i] = torch.tensor(ras_data[i], dtype=self.dtype)

                monkey_ds_kwargs = dict(
                    nb_steps=ip.shape[-2], nb_units=ip.shape[-1], time_scale=1.0
                )

                monkey_ds = stork.datasets.RasDataset(
                    (ras_data, lb), dtype=self.dtype,
                    **monkey_ds_kwargs, **data_augmentation_kwargs
                )
                dataset.append(monkey_ds)

            return dataset

        else:
            if isinstance(input, dict):
                input = convert_dict_labels_to_list(input)
            if isinstance(labels, dict):
                labels = convert_dict_labels_to_list(labels)

            ras_data = [[[], []] for _ in input]

            for i, sample in enumerate(input):
                for j in range(sample.shape[-1]):
                    spike_times = np.where(sample[:, j] == 1)[0].tolist()
                    ras_data[i][0] += spike_times
                    ras_data[i][1] += [j] * len(spike_times)
                ras_data[i] = torch.tensor(ras_data[i], dtype=self.dtype)

            monkey_ds_kwargs = dict(
                nb_steps=input.shape[-2], nb_units=input.shape[-1], time_scale=1.0
            )

            monkey_ds = stork.datasets.RasDataset(
                (ras_data, labels), dtype=self.dtype,
                **monkey_ds_kwargs, **data_augmentation_kwargs
            )

            return monkey_ds

    def to_dataset(self, input, labels, testFlag=False, **data_augmentation_kwargs):
        if isinstance(input, list) and not testFlag:
            dataset = []
            for ip, lb in zip(input, labels):
                if isinstance(ip, dict):
                    ip = convert_dict_labels_to_list(ip)
                if isinstance(lb, dict):
                    lb = convert_dict_labels_to_list(lb)

                # 保持原始的脉冲结构或直接使用原始数据
                if isinstance(ip, list):
                    processed_input = []
                    for sample in ip:
                        if isinstance(sample, dict):
                            tmp_value = {}
                            for key, value in sample.items():
                                tmp_value[key] = value.clone().to(dtype=self.dtype)
                            processed_input.append(tmp_value)
                        else:
                            processed_input.append(sample.clone().to(dtype=self.dtype))
                else:
                    processed_input = ip.clone().to(dtype=self.dtype)

                data_ = MultiTaskDataset(processed_input, lb, derive_v2_aux=self.output_feedback_add_keyFrame)
                if self.trial_map:
                    self.trial_map_pos_shift = (0, 35)
                    data_.add_detailed(
                        self.trial_map_pos_mean,
                        self.trial_map_pos_std,
                        self.trial_map_pos_shift,
                        canvas_mode=getattr(self, "trial_map_canvas_mode", "fixed"),
                        canvas_n_sigma=getattr(self, "trial_map_canvas_n_sigma", 4.0),
                        canvas_target_px=getattr(self, "trial_map_canvas_target_px", 3.0),
                        cursor_interp=getattr(self, "trial_map_cursor_interp", 1),
                    )

                dataset.append(data_)

            return dataset

        else:
            if isinstance(input, dict):
                input = convert_dict_labels_to_list(input)
            if isinstance(labels, dict):
                labels = convert_dict_labels_to_list(labels)

            # 保持原始的脉冲结构或直接使用原始数据
            if isinstance(input, list):
                processed_input = []
                for sample in input:
                    if isinstance(sample, dict):
                        tmp_value = {}
                        for key, value in sample.items():
                            tmp_value[key] = value.clone().to(dtype=self.dtype)
                        processed_input.append(tmp_value)
                    else:
                        processed_input.append(sample.clone().to(dtype=self.dtype))
            else:
                processed_input = input.clone().to(dtype=self.dtype)

            dataset = MultiTaskDataset(processed_input, labels, derive_v2_aux=self.output_feedback_add_keyFrame)
            if self.trial_map:
                self.trial_map_pos_shift = (0, 35)
                dataset.add_detailed(
                    self.trial_map_pos_mean,
                    self.trial_map_pos_std,
                    self.trial_map_pos_shift,
                    canvas_mode=getattr(self, "trial_map_canvas_mode", "fixed"),
                    canvas_n_sigma=getattr(self, "trial_map_canvas_n_sigma", 4.0),
                    canvas_target_px=getattr(self, "trial_map_canvas_target_px", 3.0),
                    cursor_interp=getattr(self, "trial_map_cursor_interp", 1),
                )

            if data_augmentation_kwargs is not None and len(data_augmentation_kwargs) > 0:
                dataset.add_data_augmentation(**data_augmentation_kwargs)

            return dataset

    def extend_to_sample(self, time_segments, spikes, labels, nb_inputs, with_PMd, mix_trial=False, trial_map=None):
        # mix_trial: 用于混合不同长度的样本片段，并通过pad_sequences_to_max函数将它们补齐到相同长度

        train_inputs=[]
        train_labels=[]

        val_inputs=[]
        val_labels=[]

        if mix_trial:
            sample_durations = [2, 1, 0.7, 0.4]
            total_n_time_steps = int(sample_durations[0] / self.dt)
            for sample_duration in sample_durations:
                # 获取连续 trial 数据(已为500步，无需补0)
                self.sample_duration = sample_duration
                self.n_time_steps = int(sample_duration / self.dt)
                # split val and train data into single samples  ## 增加数据量，并将数据切割成n_time_steps（500）的段落
                if self.extend_data:
                    logger.info("Extending data...")
                    train_conti = self.extend_spikes(
                        self.ind_train, time_segments, spikes, labels,
                        nb_inputs=nb_inputs,
                        with_PMd=with_PMd,
                        chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                        continuous_trial=True,
                    )

                    val_conti = self.extend_spikes(
                        self.ind_val, time_segments, spikes, labels,
                        nb_inputs=nb_inputs,
                        with_PMd=with_PMd,
                        chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                        continuous_trial=True,
                    )
                else:
                    train_conti = self.extend_spikes(
                        self.ind_train, time_segments, spikes, labels,
                        nb_inputs=nb_inputs,
                        with_PMd=with_PMd,
                        chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                        chunks=str(int(((1 / self.dt) * self.sample_duration) / 10) - 1),
                        continuous_trial=True,
                    )

                    val_conti = self.extend_spikes(
                        self.ind_val, time_segments, spikes, labels,
                        nb_inputs=nb_inputs,
                        with_PMd=with_PMd,
                        chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                        chunks=str(int(((1 / self.dt) * self.sample_duration) / 10) - 1),
                        continuous_trial=True,
                    )

                train_conti = self.pad_sequences_to_max(train_conti, total_n_time_steps)
                val_conti = self.pad_sequences_to_max(val_conti, total_n_time_steps)

                train_inputs_conti = train_conti[0]
                train_labels_conti = train_conti[1]
                val_inputs_conti = val_conti[0]
                val_labels_conti = val_conti[1]
                train_inputs.append(train_inputs_conti)
                train_labels.append(train_labels_conti)
                val_inputs.append(val_inputs_conti)
                val_labels.append(val_labels_conti)


            train_inputs = torch.cat(train_inputs, dim=0)
            train_labels = torch.cat(train_labels, dim=0)
            val_inputs = torch.cat(val_inputs, dim=0)
            val_labels = torch.cat(val_labels, dim=0)



        else:
            if self.extend_data:
                logger.info("Extending data...")
                train = self.extend_spikes(
                    self.ind_train,
                    time_segments,
                    spikes, labels,
                    chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                    nb_inputs=nb_inputs,
                    with_PMd=with_PMd,
                    continuous_trial=self.continuous_trial,
                )
                val = self.extend_spikes(
                    self.ind_val,
                    time_segments,
                    spikes, labels,
                    chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                    nb_inputs=nb_inputs,
                    with_PMd=with_PMd,
                    continuous_trial=self.continuous_trial,
                )

            else:
                train = self.extend_spikes(
                    self.ind_train, time_segments, spikes, labels,
                    chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                    chunks=int(((1 / self.dt) * self.sample_duration) / 10) - 1,
                    nb_inputs=nb_inputs,
                    with_PMd=with_PMd,
                    continuous_trial=self.continuous_trial,
                )
                val = self.extend_spikes(
                    self.ind_val, time_segments, spikes, labels,
                    chunksize=int(((1 / self.dt) * self.sample_duration) / 10),  # 以样本的1/10作为overlap
                    chunks=int(((1 / self.dt) * self.sample_duration) / 10) - 1,
                    nb_inputs=nb_inputs,
                    with_PMd=with_PMd,
                    continuous_trial=self.continuous_trial,
                )
            train_inputs = train[0]
            train_labels = train[1]
            val_inputs = val[0]
            val_labels = val[1]


        return train_inputs, train_labels, val_inputs, val_labels

    def separate_trial_mix_data(self, inputs, labels):
        if self.trial_map and self.continuous_trial:
            mixTrialIndex = []
            for i in range(len(inputs["barrier_pos"])):
                if (inputs["barrier_pos"][i][0] != inputs["barrier_pos"][i][-1]).any():
                    mixTrialIndex.append(i)
            all_indices = set(range(len(inputs["barrier_pos"])))
            non_mixTrialIndex = list(all_indices - set(mixTrialIndex))

            mix_inputs = {key: inputs[key][mixTrialIndex] for key in inputs}
            non_mix_inputs = {key: inputs[key][non_mixTrialIndex] for key in inputs}
            mix_labels = {key: labels[key][mixTrialIndex] for key in labels}
            non_mix_labels = {key: labels[key][non_mixTrialIndex] for key in labels}

            return [mix_inputs,non_mix_inputs], [mix_labels, non_mix_labels]
        else:
            return inputs, labels

    # @staticmethod
    # def pad_sequences_to_max(spike, label, max_length):
    #     """将序列数据补0到最大长度
    #     Args:
    #         data: 输入数据，形状为(样本数, 时间步数, 特征数)
    #         max_length: 目标最大时间步数
    #     Returns:
    #         补0后的序列数据
    #     """
    #     pad_length = max_length - spike.shape[1]
    #
    #     padded_spike=F.pad(spike, (0, 0, 0, pad_length))
    #     if isinstance(label, dict):
    #         padded_label = {}
    #         for key in label.keys():
    #             padded_label[key] = F.pad(label[key], (0, 0, 0, pad_length))
    #     else:
    #         padded_label= F.pad(label, (0, 0, 0, pad_length))
    #
    #
    #     return padded_spike, padded_label

    def get_trial_warmup_data(self, filename, nb_inputs=192 , with_PMd=False, warm_up_step=40, zscore=False):

        dataset = PrimateReaching(
            file_path=self.basepath,
            filename=filename,
            num_steps=self.num_steps,
            train_ratio=0.7,  # Hardcoded here for 25 % test split
            bin_width=self.bin_width,
            biological_delay=self.biological_delay,
            remove_segments_inactive=self.remove_segments_inactive,
            stride=self.dt,
            predict_value=self.predict_value,
        )
        print(filename, '__total_data_len:', len(dataset.samples[:, 0]))
        if isinstance(dataset.labels, dict):
            assert all(len(dataset.samples[:, 0]) == len(dataset.labels[key][:, 0])
                       for key in dataset.labels.keys()), \
                "Samples and labels have different length!"

        """Loads data of a single session and returns a tuple of stork RasDatasets containing the train, val and test data.

                Returns:
                    tuple of stork RasDatasets: Train, val and test datasets
                """

        # Sum train & validation data (75 %) and make own validation split ##合并验证集和测试集
        ind_tv = dataset.ind_train + dataset.ind_val

        # Effective validation ratio = val_ratio / 0.75  ## 验证集的有效比例，重新划分验证集
        n_val=int(np.round(dataset.segmentsNum  * self.ratio_val))  ##　验证集的大小

        ## 如果 self.random_val 为 True，则从 ind_tv 中随机选择 n_val 个样本作为验证集，并将剩余的样本作为训练集。
        ## 否则，按照顺序分割训练集和验证集。
        if self.random_val:
            start_idx = np.random.choice(a=ind_tv[:-n_val], size=1)[0]
            ind_val = np.array(ind_tv[start_idx: start_idx + n_val])
            ind_train = np.array(sorted(set(ind_tv) - set(ind_val)))
        else:
            ind_train = np.array(ind_tv[:-n_val])
            ind_val = np.array(sorted(set(ind_tv) - set(ind_train)))

        spikes = dataset.samples

        self.ind_train = ind_train
        self.ind_val = ind_val

        labels = dataset.labels
        raw_position_for_trial_map = None
        if self.trial_map and isinstance(labels, dict) and "position" in labels:
            raw_position_for_trial_map = labels["position"]
        if zscore:
            if isinstance(labels, dict):
                new_labels = {}
                for key, value in labels.items():
                    tmp_mean, tmp_std = _label_standardization_stats(value)
                    if self.trial_map and key=='position':
                        self.trial_map_pos_mean = tmp_mean
                        self.trial_map_pos_std = tmp_std
                    new_labels[key] = _safe_standardize_tensor(value, tmp_mean, tmp_std)
                labels = new_labels
            else:
                tmp_mean, tmp_std = _label_standardization_stats(labels)
                labels = _safe_standardize_tensor(labels, tmp_mean, tmp_std)
        canvas_mode = str(getattr(self, "trial_map_canvas_mode", "fixed")).lower()
        if self.trial_map and canvas_mode in ("sigma", "normalized") and raw_position_for_trial_map is not None:
            self.trial_map_pos_mean, self.trial_map_pos_std = _compute_position_xy_stats(raw_position_for_trial_map)

        warm_up_input, warm_up_labels = self.get_warm_up_for_every_trial(
            dataset.time_segments, spikes, labels,
            nb_inputs=nb_inputs,
            with_PMd = with_PMd,
            warm_up_step = warm_up_step,
            )

        if isinstance(labels, dict):
            if self.trial_map:
                tmp_warm_up_input = {}
                tmp_warm_up_input["spikes"] = warm_up_input
                tmp_warm_up_input["barrier_pos"] = torch.zeros(1, warm_up_step, 9, 4)
                tmp_warm_up_input["target_pos"] = torch.zeros(1, warm_up_step, 3, 2)
                warm_up_input = tmp_warm_up_input

        # make it ras datasets
        if self.ras_data:
            warm_up_data = self.to_ras(warm_up_input, warm_up_labels)
        else:
            warm_up_data = self.to_dataset(warm_up_input, warm_up_labels)

        return warm_up_data

    def get_warm_up_for_every_trial(self, time_segments, spikes, labels, nb_inputs, with_PMd, warm_up_step=40):
        trial_indx = self.ind_train

        for trial_time_segment in time_segments:
            assert trial_time_segment.shape == (2,), f"Expected trial_time_segment to be of shape (2,), but got {trial_time_segment.shape}"
            trial_time_segment[1] = trial_time_segment[0]+warm_up_step-1

        warm_up_spikes = []
        is_dict_labels = isinstance(labels, dict)
        if is_dict_labels:
            warm_up_labels = {key: [] for key in labels.keys()}
        else:
            warm_up_labels = []

        for tmp_indx in range(trial_indx.shape[0]):

            tmp_trial_indx = trial_indx[tmp_indx]

            # 根据trial_indx选取对应trial的segment
            tmp_startIndx = int(time_segments[tmp_trial_indx, 0])
            tmp_endIndx = int(time_segments[tmp_trial_indx, 1])

            tmp_trial_spikeindx = spikes[tmp_startIndx:tmp_endIndx + 1, :]
            warm_up_spikes.append(tmp_trial_spikeindx)
            
            if is_dict_labels:
                for key in labels.keys():
                    warm_up_labels[key].append(labels[key][tmp_startIndx:tmp_endIndx + 1, :])
            else:
                warm_up_labels.append(labels[tmp_startIndx:tmp_endIndx + 1, :])

        ## 张量拼接
        warm_up_spikes = torch.stack(warm_up_spikes)

        warm_up_spikes = self.select_brain_area(
            warm_up_spikes, None, nb_inputs, with_PMd,
        )

        warm_up_spikes = torch.mean(warm_up_spikes, dim=0, keepdim=True)
        
        if is_dict_labels:
            for key, val_list in warm_up_labels.items():
                warm_up_labels[key] = torch.mean(torch.stack(val_list).float(), dim=0, keepdim=True).to(self.dtype)
        else:
            warm_up_labels = torch.mean(torch.stack(warm_up_labels).float(), dim=0, keepdim=True).to(self.dtype)

        return warm_up_spikes, warm_up_labels

    @staticmethod
    def pad_sequences_to_max(data, max_length):
        """将序列数据补0到最大长度
        Args:
            data: 输入数据，形状为(样本数, 时间步数, 特征数)
            max_length: 目标最大时间步数
        Returns:
            补0后的序列数据
        """
        if isinstance(data, list):
            pad_length = max_length - data[0].shape[1]
            for i in range(len(data)):
                if data[i] is None:
                    continue
                elif isinstance(data[i], dict):
                    for key in data[i].keys():
                        data[i][key]=F.pad(data[i][key], (0, 0, 0, pad_length))
                else:
                    data[i]=F.pad(data[i], (0, 0, 0, pad_length))
        else:
            pad_length = max_length - data.shape[1]
            data=F.pad(data, (0, 0, 0, pad_length))

        return data


try:
    from .keyframe_core import (
        _normalize_predict_value_keys,
        _tensor_first_dim,
        _predict_value_with_keyframe_plan_inputs,
        _keyframe_source_required,
        _keyframe_required_cache_fields,
        _ROLLING_VELOCITY_SMOOTH_FIELD,
        _ROLLING_VELOCITY_SMOOTH_WINDOW_FIELD,
    )
except ImportError:
    from neural_bat.getData.keyframe_core import (
        _normalize_predict_value_keys,
        _tensor_first_dim,
        _predict_value_with_keyframe_plan_inputs,
        _keyframe_source_required,
        _keyframe_required_cache_fields,
        _ROLLING_VELOCITY_SMOOTH_FIELD,
        _ROLLING_VELOCITY_SMOOTH_WINDOW_FIELD,
    )


class PrimateReaching:

    def __init__(
            self,
            file_path,
            filename,
            num_steps,
            train_ratio=0.5,
            label_series=False,
            biological_delay=0,
            spike_sorting=False,
            stride=0.004,
            bin_width=0.028,
            max_segment_length=2000,
            split_num=1,
            remove_segments_inactive=False,
            download=True,
            predict_value='velocity',
            key_frame_extract=False,
            keyframe_soft_rolling_coords=False,
            keyframe_soft_rolling_window=15,
            keyframe_soft_rolling_confidence_power=1.0,
            keyframe_plan_include_velocity=False,
            keyframe_use_smooth_rolling_velocity_coords=False,
            keyframe_rolling_velocity_smooth_window=5,
            trial_align_field="go_cue_time",
            trial_align_start=0,
            trial_align_end=None,
            eval_interval_start=-0.05,
            eval_interval_end=0.65,
    ):
        """
        Initialises the Dataset for the Primate Reaching Task.

        Args:
            file_path (str): The path to the directory storing the matlab files.
            filename (str): The name of the file that will be loaded.
            num_steps (int): Number of consecutive timesteps that are included per sample.
                             In the real-time case, this should be 1.
            train_ratio (float): ratio for how the dataset will be split into training/(val+test) set.
                                 Default is 0.8 (80% of data is training).
            label_series (bool): Whether the labels are series or not. Useful for training with multiple
                                 timesteps. Default is False.
            biological_delay (int): How many steps of delay is to be applied to the dataset. Default is 0
                                    i.e. no delay applied.
            spike_sorting (bool): Apply spike sorting for processing raw spike data. Default is False.
            stride (float):  How many steps are taken when moving the bin_window. Default is 0.004 (4ms).
            bin_width (float): The size of the bin_window. Default is 0.028 (28ms).
            max_segment_length: Define the upper limits of a segment. Default is 2000 data points (8s)
            split_num (int): The number of chunks to break the timeseries into. Default is 1 (no splits).
            remove_segments_inactive (bool): Whether to remove segments longer than max_segment_length,
                                             which represent subject inactivity. Default is False.
            download (bool): If True, downloads the dataset from the internet and puts it in root
                             directory. If dataset is already downloaded, it will not be downloaded again.

        """
        ##　设置数据路径 MAZE和其他的数据存储格式不一样
        if any(
            session_id in filename
            for session_id in ("000128", "000138", "000139", "000140")
        ):
            self.task="MAZE"
            self.filename = filename if filename[-13:] == "/sub-Jenkins/" else filename + "/sub-Jenkins/"
        elif "00129" in filename:
            self.task = "RTT"
            self.filename = filename if filename[-13:] == "/sub-Indy/" else filename + "/sub-Indy/"
        self.file_path = os.path.join(file_path, self.filename)

        self.segmentBinNum = 20
        # NOTE: split_num 和 train_ratio 在此处硬编码，不接收构造函数参数。
        # split_num=1 表示不做时间分块，train_ratio=0.5 表示 50% 训练集。
        # 这是 MAZE/RTT 数据集的预期设置，不要改为外部参数。
        self.split_num = 1
        self.train_ratio = 0.5
        self.stride = stride
        self.SAMPLING_RATE = stride
        self.delay = biological_delay

        # The samples and labels of the dataset
        self.samples = None
        self.labels = None
        # These lists store the index of segments that belongs to training/validation/test set
        self.ind_train, self.ind_val, self.ind_test = [], [], []
        self.predict_value=predict_value
        self.key_frame_extract=key_frame_extract
        self.keyframe_soft_rolling_coords = bool(keyframe_soft_rolling_coords)
        self.keyframe_soft_rolling_window = int(keyframe_soft_rolling_window)
        self.keyframe_soft_rolling_confidence_power = float(keyframe_soft_rolling_confidence_power)
        self.keyframe_plan_include_velocity = bool(keyframe_plan_include_velocity)
        self.keyframe_use_smooth_rolling_velocity_coords = bool(
            keyframe_use_smooth_rolling_velocity_coords
        )
        self.keyframe_rolling_velocity_smooth_window = int(
            keyframe_rolling_velocity_smooth_window
        )
        self.trial_align_field = trial_align_field
        self.trial_align_start = self._coerce_optional_float(trial_align_start)
        self.trial_align_end = self._coerce_optional_float(trial_align_end)
        self.eval_interval_start = float(eval_interval_start)
        self.eval_interval_end = float(eval_interval_end)

        # test parameters
        assert self.delay >= 0

        # 读取数据，和其他数据不一样，C05的数据是已经分好trial的
        self.load_data()


        # # 添加延迟
        # if self.delay > 0:
        #     self.apply_delay()

        self.valid_segments = np.arange(self.time_segments.shape[0])
        self.split_data()
        return

    @staticmethod
    def _coerce_optional_float(value):
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in {
            "",
            "none",
            "null",
        }:
            return None
        return float(value)

    @staticmethod
    def _is_full_trial_align_field(value):
        if value is None:
            return True
        return str(value).strip().lower() in {
            "",
            "none",
            "null",
            "full",
            "full_trial",
            "trial",
        }

    @staticmethod
    def _trial_info_value(trial_info, key, index):
        if trial_info is None or key not in trial_info:
            return None
        value = trial_info[key]
        if hasattr(value, "iloc"):
            value = value.iloc[index]
        else:
            value = value[index]
        value = np.asarray(value).reshape(-1)
        if value.size == 0:
            return None
        value = value[0]
        if pd.isna(value):
            return None
        if hasattr(value, "total_seconds"):
            return float(value.total_seconds())
        if isinstance(value, np.timedelta64):
            return float(value / np.timedelta64(1, "s"))
        return float(value)

    def _build_eval_time_segments(
            self,
            trial_info,
            trial_lengths,
            extracted_align_field,
            extracted_align_start,
    ):
        if trial_info is None or "move_onset_time" not in trial_info:
            return None

        if extracted_align_field is None:
            origin_field = "start_time" if "start_time" in trial_info else None
        else:
            origin_field = extracted_align_field

        if origin_field is None or origin_field not in trial_info:
            return None

        time_segments = self.split_into_segments(trial_lengths)
        eval_segments = np.zeros_like(time_segments)
        align_start = 0.0 if extracted_align_start is None else float(extracted_align_start)

        for trial_idx, (seg_start, seg_end) in enumerate(time_segments):
            move_onset = self._trial_info_value(trial_info, "move_onset_time", trial_idx)
            origin_time = self._trial_info_value(trial_info, origin_field, trial_idx)
            if move_onset is None or origin_time is None:
                return None

            trial_len = int(seg_end - seg_start + 1)
            eval_start_rel = move_onset - origin_time + self.eval_interval_start - align_start
            eval_end_rel = move_onset - origin_time + self.eval_interval_end - align_start
            start_offset = max(0, int(np.ceil(eval_start_rel / self.stride)))
            end_offset = min(trial_len, int(np.ceil(eval_end_rel / self.stride)))

            if end_offset <= start_offset:
                eval_segments[trial_idx] = [seg_start, seg_start - 1]
            else:
                eval_segments[trial_idx] = [
                    int(seg_start + start_offset),
                    int(seg_start + end_offset - 1),
                ]

        return eval_segments

    def load_data(self):
        """Load the data from the matlab file and spike data if spike data has been
        processed and stored already."""

        # Assume input is the original dataset, instead of the reconstructed one
        print(f"Loading {self.filename}")
        dataset = NWBDataset(self.file_path, "*train", split_heldout=False)
        _resample_nwb_dataset_compat(dataset, self.SAMPLING_RATE * 1000)

        lagTmie=80
        startTime = self.trial_align_start
        endTime = self.trial_align_end
        align_field = None if self._is_full_trial_align_field(self.trial_align_field) else str(self.trial_align_field)

        if align_field is None:
            trial_data = dataset.make_trial_data()
        else:
            trial_data = dataset.make_trial_data(
                align_field=align_field,
                align_range=(startTime, endTime),
            )
        lagged_trial_data = trial_data  # 用于手部速度
        # lagged_trial_data = dataset.make_trial_data(align_field='go_cue_time', align_range=(startTime, endTime))  # 用于手部速度

        # # 从dataset中提取spikes、cursor_pos、target_pos
        # if self.predict_value[0] == 'velocity':
        #     self.labels = torch.from_numpy(lagged_trial_data.hand_vel.values)  # 手部速度
        # elif self.predict_value[0] == 'position':
        #     self.labels = torch.from_numpy(lagged_trial_data.hand_pos.values)  # 手部位置
        # elif self.predict_value[0] == 'acceleration':
        #     self.labels = torch.from_numpy(lagged_trial_data.hand_vel.values)  # 手部加速度
        #     self.labels = torch.gradient(self.labels, dim=0)[0]
        predict_keys = _normalize_predict_value_keys(self.predict_value)
        raw_position = torch.from_numpy(lagged_trial_data.hand_pos.values).float()
        velocity_needed = (
            "velocity" in predict_keys
            or "acceleration" in predict_keys
            or _keyframe_source_required(predict_keys, "velocity")
            or _keyframe_source_required(predict_keys, "acceleration")
        )
        try:
            raw_velocity = torch.from_numpy(lagged_trial_data.hand_vel.values).float()
        except Exception as exc:
            if velocity_needed:
                print(f"[KeyFrame] Warning: hand_vel is unavailable ({exc}); using zeros.")
            raw_velocity = torch.zeros_like(raw_position)
        raw_acceleration = torch.gradient(raw_velocity, dim=0)[0]
        self.position = raw_position
        self.velocity = raw_velocity
        self.acceleration = raw_acceleration

        base_label_values = {
            "velocity": raw_velocity,
            "position": raw_position,
            "acceleration": raw_acceleration,
        }
        requested_base_keys = {
            key for key in ("velocity", "position", "acceleration")
            if key in predict_keys
        }
        if self.key_frame_extract:
            requested_base_keys.add("position")
        if _keyframe_source_required(predict_keys, "position"):
            requested_base_keys.add("position")
        if _keyframe_source_required(predict_keys, "velocity"):
            requested_base_keys.add("velocity")
        if _keyframe_source_required(predict_keys, "acceleration"):
            requested_base_keys.add("acceleration")

        if (
            len(predict_keys) == 1
            and predict_keys.issubset({"velocity", "position", "acceleration"})
            and not self.key_frame_extract
        ):
            self.labels = base_label_values[next(iter(predict_keys))]
        else:
            self.labels = {
                key: base_label_values[key]
                for key in ("velocity", "position", "acceleration")
                if key in requested_base_keys
            }

        # # 截断极值
        # self.labels = np.clip(self.labels, -900, 900)
        #
        # # Min-Max 归一化
        # min_vals = self.labels.min()  # 每一行的最小值
        # max_vals = self.labels.max()  # 每一行的最大值
        # normalized_data_min_max = (self.labels - min_vals) / (max_vals - min_vals)
        # self.labels = normalized_data_min_max

        # z-score标准化
        # mean_vals = self.labels.mean()  # 均值
        # std_vals = self.labels.std()  # 标准差
        # normalized_data_z_score = (self.labels - mean_vals) / std_vals
        # self.labels = normalized_data_z_score
        # print("without zscore")

        trial_id = trial_data.trial_id  # 所属的trial_id
        trial_num = max(trial_id)


        self.samples = self.convert_spikes_to_mua(trial_data.spikes)

        # 计算每个trial的长度
        trial_counts = trial_id.value_counts().sort_index()
        self.raw_trial_ids = trial_counts.index.to_numpy(dtype=int)
        self.final_frameNum = trial_counts.to_numpy()

        self.time_segments = self.split_into_segments(self.final_frameNum)
        self.eval_time_segments = self._build_eval_time_segments(
            dataset.trial_info,
            self.final_frameNum,
            align_field,
            startTime,
        )
        self.segmentsNum = self.time_segments.shape[0]

        self.barrier_pos = dataset.trial_info["barrier_pos"]
        # 在某些试验中，会呈现 3 个目标，尽管其中只有一个是可到达的，这进一步增加了猴子执行任务的复杂性。
        self.target_pos = dataset.trial_info["target_pos"]

        # Vel = torch.from_numpy(lagged_trial_data.hand_vel.values)
        # Acc = torch.gradient(torch.from_numpy(lagged_trial_data.hand_vel.values), dim=0)[0]
        # Pos = torch.from_numpy(lagged_trial_data.hand_pos.values)
        # Pos[:, 1] = Pos[:, 1] + 35 # Pos的y轴数据需要加上35的偏移量，和cursor的位置对应上
        # # cursor_Pos = torch.from_numpy(lagged_trial_data.cursor_pos.values)
        # # # plot_trial_detailed_analysis(Pos, Vel, Acc, self.time_segments, 3)
        # #
        # plot_trial_map_trajectory(Pos, self.barrier_pos, self.target_pos, self.time_segments, trial_num_for_show=3)

        # 生成所有trial的二值地图并保存到self.trial_map
        logger.info("Generating binary maps for all trials...")
        self.trial_map = []
        b_pos = []
        t_pos = []
        num_trials = len(self.barrier_pos)

        # find max dimensions for padding
        max_b_dim = 0
        max_t_dim = 0
        for i in range(num_trials):
            if self.barrier_pos[i].shape[0] > max_b_dim:
                max_b_dim = self.barrier_pos[i].shape[0]
            if self.target_pos[i].shape[0] > max_t_dim:
                max_t_dim = self.target_pos[i].shape[0]

        draw_trial_index = []
        for i in range(num_trials):
            b=torch.from_numpy(self.barrier_pos[i])
            t=torch.from_numpy(self.target_pos[i])

            # pad if necessary
            if b.shape[0] < max_b_dim:
                pad_len = max_b_dim - b.shape[0]
                # Assuming shape len is 2 (items, coords), pad last dim's 0th side on dim which is wrong
                # F.pad format for 2D tensor: (padding_left, padding_right, padding_top, padding_bottom)
                # We want to add rows at the bottom
                b = F.pad(b, (0, 0, 0, pad_len))

            if t.shape[0] < max_t_dim:
                pad_len = max_t_dim - t.shape[0]
                t = F.pad(t, (0, 0, 0, pad_len))

            duration = int(self.time_segments[i][1] - self.time_segments[i][0] + 1)
            b = b.unsqueeze(0).repeat(duration, 1, 1)
            t = t.unsqueeze(0).repeat(duration, 1, 1)

            b_pos.append(b)
            t_pos.append(t)


            # # NOTE: 与 trial 140 比较仅用于调试可视化，非正式逻辑。trial 数不足时会跳过。
            # # draw_trial_index 后续未被使用；下方注释掉的可视化代码为历史调试工具，保留以备不时之需。
            # if np.array_equal(self.barrier_pos[i], self.barrier_pos[140]) and np.array_equal(self.target_pos[i], self.target_pos[140]):
            #     draw_trial_index.append(i)
            #     # binary_map = generate_binary_map(
            #     #     self.barrier_pos,
            #     #     self.target_pos,
            #     #     trial_idx=i,
            #     #     x_range=(-200, 200),
            #     #     y_range=(-200, 200),
            #     #     resolution=1.0
            #     # )
            #
            #     # if isinstance(binary_map, np.ndarray):
            #     #     binary_map = torch.from_numpy(binary_map)
            #     #
            #     # duration = int(self.time_segments[i][1] - self.time_segments[i][0] + 1)
            #     # binary_map = binary_map.unsqueeze(0).repeat(duration, 1, 1)
            #     #
            #     # self.trial_map.append(binary_map)
            #
            #     # visualize_trial_map(binary_map, title=f"Trial {i} Binary Map")

        # self.trial_map = torch.cat(self.trial_map, dim=0)
        self.barrier_pos = torch.cat(b_pos, dim=0)
        self.target_pos = torch.cat(t_pos, dim=0)
        if self.key_frame_extract:
            self.position = raw_position
            self.velocity = raw_velocity
            self.acceleration = raw_acceleration
            # self.generate_key_frame_pos()
            # self.generate_key_frame_pos_from_neural()
            # self.generate_key_frame_pos_from_neural(top_k=5)
            self.generate_key_frame_pos_from_neural(
                # top_k=5,
                top_k=10,
                cluster_method='hmm',  # 默认 hmm_type='gaussian'
                hmm_pca_components=10,  # PCA 降到 10 维
                # hmm_pca_components=20,  # PCA 降到 10 维
                # hmm_pca_components=30,  # PCA 降到 10 维
                # hmm_test_pca=True,
                soft_sigma=2.0,  # 8ms 过渡区
                # p_switch_method='hmm_gini',           # 方案一：保持当前 HMM Gini 曲线
                # p_switch_method='manifold_prototype', # 方案二：关键片段原型距离曲线
                # p_switch_prototype_smooth_sigma=2.0,  # 方案二变体：对最终 p_switch 额外平滑
                # p_switch_method='physical_mask',      # 方案三：HMM Gini + 物理关键帧门控，默认 soft mask
                # p_switch_mask_type='soft',            # soft=高斯门控；hard=旧版0/1矩形窗
                hmm_min_duration=10,  # 最短 Chunk 持续帧数（<此值过滤为无效）
                hmm_merge_distance=2,  # 相邻关键帧空间合并阈值（物理单位）
                hmm_merge_island=10,
                # visualize_trials=list(range(5)),
                # p_switch_method='hmm_gini',
                # p_switch_method='manifold_prototype',
                # p_switch_prototype_smooth_sigma=3,
                p_switch_method='physical_mask',
                p_switch_mask_type='soft',
                # p_switch_mask_tolerance=7,  # sigma=None 时这里等价于 sigma
                smooth_rolling_coords_with_confidence=self.keyframe_soft_rolling_coords,
                rolling_coords_soft_window=self.keyframe_soft_rolling_window,
                rolling_coords_soft_confidence_power=self.keyframe_soft_rolling_confidence_power,
                use_smooth_rolling_velocity_coords=self.keyframe_use_smooth_rolling_velocity_coords,
                rolling_velocity_smooth_window=self.keyframe_rolling_velocity_smooth_window,
            )
            # self.statistic_hmm_cross_trial()
            # self.generate_key_frame_pos_from_neural(top_k=6,visualize_trials=list(range(20)))
            # self.plot_key_frame_distribution()
            # self.generate_key_frame_pos_from_neural(top_k=6, force_recompute=True, visualize_trials=list(range(20)))

        # analyze_neural_dynamics_clustering(
        #     firing_rates=self.samples,
        #     segments=self.time_segments,
        #     trial_idx=list(range(20)),
        #     pos = self.labels['position'] if 'position' in self.labels else None,
        #     vel = self.labels['velocity'] if 'velocity' in self.labels else None,
        #     acc = self.labels['acceleration'] if 'acceleration' in self.labels else None,
        #     barrier_pos = self.barrier_pos,
        #     target_pos = self.target_pos,
        #     temporal_weight = 0.5,
        # )

        # statistic_clustering_metrics_all_trials(
        #     firing_rates=self.samples,
        #     segments=self.time_segments,
        #     temporal_weight = 0.5,
        # )

        return


    @staticmethod
    def convert_spikes_to_mua(spikes):
        # unit转为MUA
        spikes_id = spikes.columns.tolist()
        spikes_electrode = pd.DataFrame(
            np.zeros((len(spikes), 192)),
            columns=list(range(101, 197)) + list(range(201, 297))  # 生成列名 [1-96, 101-196]
            )  # 创建一个 len(spikes) 行 × 192 列的 DataFrame，填充为 0

        for i in range(len(spikes_id)):
            unit_id = spikes_id[i]
            # NOTE: 电极 ID 映射规则基于数据集的 channel 编号约定。
            # (unit_id // 10) % 100 边界值 (0, 97-99) 在当前数据中不会出现，无需额外保护。
            if (unit_id // 1000) == 1:
                electrode_id = (unit_id // 10) % 100 + 100
            else:
                electrode_id = (unit_id // 10) % 100 + 200
            spikes_electrode[electrode_id] = spikes_electrode[electrode_id] + spikes[unit_id]
        spikes_electrode[spikes_electrode > 1] = 1
        return torch.from_numpy(spikes_electrode.values)

    def apply_delay(self):
        """Shift the labels by the delay to account for the biological delay between
        spikes and movement onset."""
        # Dimension: No_of_Channels*No_of_Records
        self.samples = self.samples[:, : -self.delay]
        self.labels = self.labels[:, self.delay:]

    def split_data(self):
        """Split segments into training/validation/test set."""
        # This is No. of chunks
        split_num = self.split_num
        # NOTE: 当前实现假设 split_num == 1，不支持多分块。
        # 若需 split_num > 1，内层循环 i 需加上 split_no * sub_length 偏移。
        assert split_num == 1, f"split_num 当前仅支持 1，但传入 {split_num}"
        total_segments = self.time_segments.shape[0]  ## trial 总数
        sub_length = int(
            total_segments / split_num
        )  # This is no of segments in each chunk  ## 每个块内的片段数

        train_len = math.floor(self.train_ratio * sub_length)
        val_len = math.floor((sub_length - train_len) / 2)

        # offset = int(np.round(self.bin_width / SAMPLING_RATE)) * self.num_steps
        offset = 0

        for split_no in range(split_num):
            for i in range(sub_length):
                # Each segment's Dimension is: No_of_Probes * No_of_Recording
                ## 训练集
                if i < train_len:
                    self.ind_train += [i]
                ## 验证集
                elif train_len <= i < train_len + val_len:
                    self.ind_val += [i]
                ## 测试集
                else:
                    self.ind_test += [i]
        return

    @staticmethod
    def split_into_segments(indices):

        # 计算累加和
        cumulative_indices = np.cumsum(indices)

        indices_temp = np.insert(cumulative_indices[:-1], 0, 0)
        result = np.column_stack((indices_temp, cumulative_indices-1))


        return result

    def read_test(self):
        # 打开 .mat 文件
        with h5py.File(self.file_path, 'r') as f:
            # 提取 data_diff1 和 data_fir
            data_diff1 = f['data_diff1'][()]  # 提取第一个 cell 数组
            data_fir = f['data_fir'][()]  # 提取第二个 cell 数组

            # 检查数据
            print(f"data_diff1 的形状: {data_diff1.shape}")  # 应该是 (1, 232)
            print(f"data_fir 的形状: {data_fir.shape}")  # 应该是 (1, 232)

            # 访问第一个 trial 的数据
            trial_diff1_ref = data_diff1[0, 0]  # 第一个 trial 的引用
            trial_fir_ref = data_fir[0, 0]  # 第一个 trial 的引用

            # 通过引用提取实际数据
            trial_diff1 = f[trial_diff1_ref][()]  # 第一个 trial 的 2D 坐标数据
            trial_fir = f[trial_fir_ref][()]  # 第一个 trial 的神经信号数据

            print(f"第一个 trial 的 2D 坐标数据形状: {trial_diff1.shape}")
            print(f"第一个 trial 的神经信号数据形状: {trial_fir.shape}")

    # ---- 调试可视化方法 ----
    # 使用方式：在 DatasetLoader_MAZE.get_single_session_data() 中取消注释对应的调试调用。
    # 需要检查 MAZE target 缩放、trial 边界或 canvas normalization 时取消注释。








    # def generate_key_frame_pos(self, top_k=3, y_offset=35, min_peak_dist=20, smooth_sigma=2.0, edge_trim=20):



    # ============================================================
    # 模块化关键帧提取管线
    # ============================================================



















    _KEYFRAME_CACHE_VERSION = 2
    _KEYFRAME_CACHE_FIELDS = (
        'key_frame_pos',
        'key_frame_current',
        'key_frame_counts',
        'key_frame_coords',
        'key_frame_indices',
        'key_frame_k_values',
        'key_frame_velocity',
        'key_frame_velocity_current',
        'rolling_velocity_coords',
        'rolling_velocity_coords_smooth',
        'rolling_velocity_coords_smooth_window',
        'key_frame_acceleration',
        'key_frame_acceleration_current',
        'rolling_acceleration_coords',
        'temporal_confidence',
        'rolling_spatial_coords',
        'hmm_per_trial_bic_scores',
        'hmm_per_trial_bic_k_values',
        'hmm_per_trial_log_likelihoods',
        'hmm_per_trial_transmat',
        'hmm_per_trial_posterior_entropy',
        'hmm_per_trial_transition_frac',
        'hmm_per_trial_valid',
        '_key_frame_top_k',
        '_key_frame_pos_offset',
    )
    _KEYFRAME_CACHE_REQUIRED_FIELDS = (
        'key_frame_pos',
        'key_frame_current',
        'key_frame_counts',
        'key_frame_coords',
        'key_frame_indices',
        'key_frame_k_values',
        'temporal_confidence',
        'rolling_spatial_coords',
    )
