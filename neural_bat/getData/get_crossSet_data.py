import numpy as np


import torch


import stork


import os


import logging


from hydra.utils import to_absolute_path


from .getMAZEdata import DatasetLoader_MAZE


from .getDryad_xds_data import (
    DatasetLoader_Dryad_Chewie_CO,
    DatasetLoader_Dryad_Mihili_CO,
)


import torch.nn.functional as F


import sys


logger = logging.getLogger(__name__)


ZSCORE_SCOPES = {"session_all", "group_train"}


def _merge_label_moments(session_moments):
    """将多个 session 的 train-label 矩合并成一套无偏 mean/std。"""
    merged = {}
    for moments in session_moments:
        for key, values in moments.items():
            if key not in merged:
                merged[key] = {
                    "count": 0,
                    "sum": torch.zeros_like(values["sum"], dtype=torch.float64),
                    "sum_sq": torch.zeros_like(values["sum_sq"], dtype=torch.float64),
                }
            merged[key]["count"] += int(values["count"])
            merged[key]["sum"] += values["sum"].to(dtype=torch.float64)
            merged[key]["sum_sq"] += values["sum_sq"].to(dtype=torch.float64)

    stats = {}
    for key, values in merged.items():
        count = int(values["count"])
        if count < 2:
            raise ValueError(
                f"At least two train-label samples are required for '{key}', got {count}."
            )
        mean = values["sum"] / count
        variance = (
            values["sum_sq"] - values["sum"].square() / count
        ) / (count - 1)
        variance = torch.clamp(variance, min=0.0)
        stats[key] = (mean.float(), torch.sqrt(variance).float())
    if not stats:
        raise ValueError("No train-label moments were collected for group z-score.")
    return stats


def _load_group_label_stats(path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    raw_stats = payload.get("label_stats", payload)
    stats = {}
    for key, values in raw_stats.items():
        if isinstance(values, dict):
            mean, std = values["mean"], values["std"]
        else:
            mean, std = values
        stats[key] = (
            torch.as_tensor(mean, dtype=torch.float32, device="cpu"),
            torch.as_tensor(std, dtype=torch.float32, device="cpu"),
        )
    if not stats:
        raise ValueError(f"No label_stats found in z-score artifact: {path}")
    return stats


def get_dataloader_foundation_crossSet(cfg, Dataset, dtype=torch.float32, ras_data=False):
    trial_map = bool(getattr(cfg, "trial_map_feedback", False))
    effective_ras_data = bool(ras_data) and not trial_map

    zscore_stats_path = getattr(cfg.data, "zscore_stats_path", None)
    if zscore_stats_path:
        zscore_stats_path = to_absolute_path(str(zscore_stats_path))

    dataloader = DatasetLoader(
        basepath=cfg.data.home_dir,
        setpath=cfg.data.set_dir,
        local_home_dir_windows=None,
        ratio_val=cfg.data.ratio_val,
        random_val=cfg.data.random_val,
        extend_data=cfg.data.extend_data,
        sample_duration=cfg.data.sample_duration,
        remove_segments_inactive=cfg.data.remove_segments_inactive,
        p_drop=cfg.data.p_drop,
        p_insert=cfg.data.p_insert,
        jitter_sigma=cfg.data.jitter_sigma,
        dtype=dtype,
        dt = cfg.data.dt,
        predict_value = cfg.predict_value,
        Dataset=Dataset,
        zscore=cfg.data.zscore,
        zscore_scope=getattr(cfg.data, "zscore_scope", "session_all"),
        zscore_stats_path=zscore_stats_path,
        testFlag=cfg.testFlag,
        continuous_trial=cfg.data.continuous_trial,
        continuous_test_trial=cfg.data.continuous_test_trial,
        mix_continuous_uncontinuous=cfg.data.mix_continuous_uncontinuous,
        padding=cfg.data.padding,
        trial_map=trial_map,
        output_feedback_add_keyFrame=cfg.output_feedback_add_keyFrame,
        test_barrier_only=cfg.data.test_barrier_only,
        test_no_barrier_only=cfg.data.test_no_barrier_only,
        continuous_test_BarrierTargetMask=cfg.data.continuous_test_BarrierTargetMask,
        ras_data=effective_ras_data,
        Aug_Train_BarrierTargetMask = cfg.data.Train_BarrierTargetMask,
        Aug_Train_Synthetic_Trajectory = cfg.data.Synthetic_Trajectory,
        Aug_Train_Target_add = cfg.model.feedback_Target_add,
        # Aug_Train_BarrierTargetMask = False,
        Aug_Train_BarrierTargetMask_only = cfg.data.Train_BarrierTargetMask_only,
        keyframe_soft_rolling_coords=bool(getattr(cfg.data, "keyframe_soft_rolling_coords", False)),
        keyframe_soft_rolling_window=int(getattr(cfg.data, "keyframe_soft_rolling_window", 15)),
        keyframe_soft_rolling_confidence_power=float(
            getattr(cfg.data, "keyframe_soft_rolling_confidence_power", 1.0)
        ),
        use_keyframe_cache=bool(getattr(cfg.data, "use_keyframe_cache", True)),
        keyframe_cache_dir=getattr(cfg.data, "keyframe_cache_dir", None),
        keyframe_cache_key=getattr(cfg.data, "keyframe_cache_key", None),
        scale_target_to_cursor=getattr(cfg.data, "scale_target_to_cursor", True),
        trial_map_canvas_mode=getattr(cfg.data, "trial_map_canvas_mode", "fixed"),
        trial_map_canvas_n_sigma=float(getattr(cfg.data, "trial_map_canvas_n_sigma", 4.0)),
        trial_map_canvas_target_px=float(getattr(cfg.data, "trial_map_canvas_target_px", 3.0)),
        trial_map_cursor_interp=int(getattr(cfg.data, "trial_map_cursor_interp", 1)),
        trial_map_feedback_future_horizon=int(getattr(cfg.data, "trial_map_feedback_future_horizon", 0)),
        trial_window_mode=getattr(cfg.data, "trial_window_mode", None),
        dryad_co_trial_window_mode=getattr(cfg.data, "dryad_co_trial_window_mode", "gocue_to_end"),
        dryad_include_failed_trials=bool(getattr(cfg.data, "dryad_include_failed_trials", False)),
        dryad_mihili_co_target_trial_offset=getattr(
            cfg.data,
            "dryad_mihili_co_target_trial_offset",
            "auto",
        ),
        evaluate_all_trials_as_test=bool(
            getattr(cfg.data, "evaluate_all_trials_as_test", False)
        ),
        trial_align_field=getattr(cfg.data, "trial_align_field", "go_cue_time"),
        trial_align_start=getattr(cfg.data, "trial_align_start", 0),
        trial_align_end=getattr(cfg.data, "trial_align_end", None),
        eval_interval_mode=getattr(cfg.data, "eval_interval_mode", "full"),
        eval_interval_start=float(getattr(cfg.data, "eval_interval_start", -0.05)),
        eval_interval_end=float(getattr(cfg.data, "eval_interval_end", 0.65)),
    )

    return dataloader


class DatasetLoader:
    """Loads the data from the PrimateReaching dataset and splits it into train, val and test sets. The train and valid sets are split into samples of a given length, while the test set is kept as a single sample. The data is returned as a tuple of stork RasDatasets. This datasets can then be used as usual with the stork StandardGenerator."""
    def __init__(
        self,
        basepath,
        setpath,
        num_steps=1,
        dt=0.004,
        ratio_val=0.25,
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
        Dataset="all",
        zscore=True,
        zscore_scope="session_all",
        zscore_stats_path=None,
        testFlag=False,
        continuous_trial=True,
        continuous_test_trial=True,
        mix_continuous_uncontinuous=False,
        padding="zeros",
        trial_map=False,
        output_feedback_add_keyFrame=False,
        test_barrier_only=False,
        test_no_barrier_only=False,
        continuous_test_BarrierTargetMask=False,
        ras_data=True,
        Aug_Train_BarrierTargetMask=False,
        Aug_Train_Synthetic_Trajectory=False,
        Aug_Train_Target_add=False,
        Aug_Train_BarrierTargetMask_only=False,
        keyframe_soft_rolling_coords=False,
        keyframe_soft_rolling_window=15,
        keyframe_soft_rolling_confidence_power=1.0,
        use_keyframe_cache=True,
        keyframe_cache_dir=None,
        keyframe_cache_key=None,
        local_home_dir_windows=None,
        scale_target_to_cursor=True,
        trial_map_canvas_mode="fixed",
        trial_map_canvas_n_sigma=4.0,
        trial_map_canvas_target_px=3.0,
        trial_map_cursor_interp=1,
        trial_map_feedback_future_horizon=0,
        trial_window_mode=None,
        dryad_co_trial_window_mode="gocue_to_end",
        dryad_include_failed_trials=False,
        dryad_mihili_co_target_trial_offset="auto",
        evaluate_all_trials_as_test=False,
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
        self.zscore = zscore
        self.zscore_scope = str(zscore_scope).lower()
        if self.zscore_scope not in ZSCORE_SCOPES:
            raise ValueError(
                f"Unsupported data.zscore_scope={zscore_scope!r}. "
                f"Expected one of {sorted(ZSCORE_SCOPES)}."
            )
        self.last_group_label_stats = None
        self.zscore_stats_path = zscore_stats_path
        if self.zscore_stats_path:
            self.last_group_label_stats = _load_group_label_stats(
                self.zscore_stats_path
            )
            logger.info(
                "Loaded group z-score stats from %s: keys=%s",
                self.zscore_stats_path,
                list(self.last_group_label_stats.keys()),
            )
        self.testFlag = testFlag
        self.continuous_trial = continuous_trial
        self.continuous_test_trial = continuous_test_trial
        self.mix_continuous_uncontinuous = mix_continuous_uncontinuous
        self.trial_map=trial_map
        self.padding = padding
        self.ras_data = ras_data


        self.output_feedback_add_keyFrame = output_feedback_add_keyFrame
        self.test_barrier_only = test_barrier_only
        self.test_no_barrier_only = test_no_barrier_only
        self.continuous_test_BarrierTargetMask = continuous_test_BarrierTargetMask

        self.Aug_Train_BarrierTargetMask = Aug_Train_BarrierTargetMask
        self.Aug_Train_Synthetic_Trajectory = Aug_Train_Synthetic_Trajectory
        self.Aug_Train_Target_add = Aug_Train_Target_add
        self.Aug_Train_BarrierTargetMask_only = Aug_Train_BarrierTargetMask_only
        self.keyframe_soft_rolling_coords = bool(keyframe_soft_rolling_coords)
        self.keyframe_soft_rolling_window = int(keyframe_soft_rolling_window)
        self.keyframe_soft_rolling_confidence_power = float(keyframe_soft_rolling_confidence_power)
        self.use_keyframe_cache = bool(use_keyframe_cache)
        self.keyframe_cache_dir = keyframe_cache_dir
        self.keyframe_cache_key = keyframe_cache_key
        self.scale_target_to_cursor = scale_target_to_cursor
        self.trial_map_canvas_mode = trial_map_canvas_mode
        self.trial_map_canvas_n_sigma = float(trial_map_canvas_n_sigma)
        self.trial_map_canvas_target_px = float(trial_map_canvas_target_px)
        self.trial_map_cursor_interp = int(trial_map_cursor_interp)
        self.trial_map_feedback_future_horizon = int(trial_map_feedback_future_horizon or 0)
        self.trial_window_mode = trial_window_mode
        self.dryad_co_trial_window_mode = dryad_co_trial_window_mode
        self.dryad_include_failed_trials = bool(dryad_include_failed_trials)
        self.dryad_mihili_co_target_trial_offset = dryad_mihili_co_target_trial_offset
        self.evaluate_all_trials_as_test = bool(evaluate_all_trials_as_test)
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

        self.n_time_steps = int(sample_duration / dt)

        self.dataloader = {}
        self.Dataset = Dataset

        dryad_common_kwargs = dict(
            ratio_val=self.ratio_val,
            random_val=self.random_val,
            extend_data=self.extend_data,
            sample_duration=self.sample_duration,
            remove_segments_inactive=self.remove_segments_inactive,
            p_drop=self.p_drop,
            p_insert=self.p_insert,
            jitter_sigma=self.jitter_sigma,
            dtype=self.dtype,
            dt=self.dt,
            predict_value=self.predict_value,
            testFlag=self.testFlag,
            continuous_trial=self.continuous_trial,
            continuous_test_trial=self.continuous_test_trial,
            mix_continuous_uncontinuous=self.mix_continuous_uncontinuous,
            padding=self.padding,
            trial_map=self.trial_map,
            ras_data=self.ras_data,
            output_feedback_add_keyFrame=self.output_feedback_add_keyFrame,
            keyframe_soft_rolling_coords=self.keyframe_soft_rolling_coords,
            keyframe_soft_rolling_window=self.keyframe_soft_rolling_window,
            keyframe_soft_rolling_confidence_power=self.keyframe_soft_rolling_confidence_power,
            use_keyframe_cache=self.use_keyframe_cache,
            keyframe_cache_dir=self.keyframe_cache_dir,
            keyframe_cache_key=self.keyframe_cache_key,
            scale_target_to_cursor=self.scale_target_to_cursor,
            trial_map_canvas_mode=self.trial_map_canvas_mode,
            trial_map_canvas_n_sigma=self.trial_map_canvas_n_sigma,
            trial_map_canvas_target_px=self.trial_map_canvas_target_px,
            trial_map_cursor_interp=self.trial_map_cursor_interp,
            trial_map_feedback_future_horizon=self.trial_map_feedback_future_horizon,
            Aug_Train_Synthetic_Trajectory=self.Aug_Train_Synthetic_Trajectory,
            Aug_Train_Target_add=self.Aug_Train_Target_add,
            include_failed_trials=self.dryad_include_failed_trials,
            evaluate_all_trials_as_test=self.evaluate_all_trials_as_test,
        )

        def make_dryad_loader(
            loader_cls,
            set_dir_key,
            trial_window_mode=None,
            target_trial_offset=None,
        ):
            loader_kwargs = dict(dryad_common_kwargs)
            if trial_window_mode is not None:
                loader_kwargs["trial_window_mode"] = trial_window_mode
            elif self.trial_window_mode is not None:
                loader_kwargs["trial_window_mode"] = self.trial_window_mode
            if target_trial_offset is not None:
                loader_kwargs["target_trial_offset"] = target_trial_offset
            return loader_cls(
                basepath=os.path.join(self.basepath, setpath[set_dir_key]),
                **loader_kwargs,
            )

        def dryad_co_window_mode():
            if self.trial_window_mode is not None:
                return self.trial_window_mode
            return self.dryad_co_trial_window_mode

        if self.Dataset=="MAZE":
            self.dataloader["MAZE"] = DatasetLoader_MAZE(
                basepath=os.path.join(self.basepath, setpath['MAZE_data_dir']),
                ratio_val=self.ratio_val,
                random_val=self.random_val,
                extend_data=self.extend_data,
                sample_duration=self.sample_duration,
                remove_segments_inactive=self.remove_segments_inactive,
                p_drop=self.p_drop,
                p_insert=self.p_insert,
                jitter_sigma=self.jitter_sigma,
                dtype=self.dtype,
                dt=self.dt,
                predict_value=self.predict_value,
                testFlag=self.testFlag,
                continuous_trial=self.continuous_trial,
                continuous_test_trial=self.continuous_test_trial,
                test_barrier_only=self.test_barrier_only,
                test_no_barrier_only=self.test_no_barrier_only,
                continuous_test_BarrierTargetMask=self.continuous_test_BarrierTargetMask,
                mix_continuous_uncontinuous=self.mix_continuous_uncontinuous,
                trial_map=self.trial_map,
                output_feedback_add_keyFrame=self.output_feedback_add_keyFrame,
                ras_data=self.ras_data,
                Aug_Train_BarrierTargetMask=self.Aug_Train_BarrierTargetMask,
                Aug_Train_Synthetic_Trajectory=self.Aug_Train_Synthetic_Trajectory,
                Aug_Train_Target_add=self.Aug_Train_Target_add,
                Aug_Train_BarrierTargetMask_only=self.Aug_Train_BarrierTargetMask_only,
                keyframe_soft_rolling_coords=self.keyframe_soft_rolling_coords,
                keyframe_soft_rolling_window=self.keyframe_soft_rolling_window,
                keyframe_soft_rolling_confidence_power=self.keyframe_soft_rolling_confidence_power,
                trial_map_canvas_mode=self.trial_map_canvas_mode,
                trial_map_canvas_n_sigma=self.trial_map_canvas_n_sigma,
                trial_map_canvas_target_px=self.trial_map_canvas_target_px,
                trial_map_cursor_interp=self.trial_map_cursor_interp,
                trial_align_field=self.trial_align_field,
                trial_align_start=self.trial_align_start,
                trial_align_end=self.trial_align_end,
                eval_interval_mode=self.eval_interval_mode,
                eval_interval_start=self.eval_interval_start,
                eval_interval_end=self.eval_interval_end,
                trial_map_feedback_future_horizon=self.trial_map_feedback_future_horizon,
            )
        elif self.Dataset=="Chewie_CO":
            self.dataloader["Chewie_CO"] = make_dryad_loader(
                DatasetLoader_Dryad_Chewie_CO,
                "Dryad_Chewie_CO_data_dir",
                trial_window_mode=dryad_co_window_mode(),
            )
        elif self.Dataset=="Mihili_CO":
            self.dataloader["Mihili_CO"] = make_dryad_loader(
                DatasetLoader_Dryad_Mihili_CO,
                "Dryad_Mihili_CO_data_dir",
                trial_window_mode=dryad_co_window_mode(),
                target_trial_offset=self.dryad_mihili_co_target_trial_offset,
            )

        for _loader in self.dataloader.values():
            setattr(
                _loader,
                "trial_map_feedback_future_horizon",
                self.trial_map_feedback_future_horizon,
            )

    def _fit_group_train_label_stats(self, filenames, nb_inputs):
        supported = {"Jango", "Chewie_CO", "Mihili_CO", "Mihili_RT"}
        unsupported = [key for key in filenames if key not in supported]
        if unsupported:
            raise NotImplementedError(
                "data.zscore_scope=group_train currently supports Dryad/Jango "
                f"datasets only, but got {unsupported}."
            )

        session_moments = []
        numpy_state = np.random.get_state()
        try:
            for key in filenames:
                for _, filename in filenames[key].items():
                    session_moments.append(
                        self.dataloader[key].get_single_session_data(
                            filename,
                            nb_inputs=nb_inputs,
                            zscore=False,
                            stats_only=True,
                        )
                    )
        finally:
            # stats-only 预扫描不能改变随后正式数据加载的随机划分。
            np.random.set_state(numpy_state)

        self.last_group_label_stats = _merge_label_moments(session_moments)
        logger.info(
            "Fitted group_train z-score from %d sessions: %s",
            len(session_moments),
            {
                key: {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
                for key, (mean, std) in self.last_group_label_stats.items()
            },
        )
        return self.last_group_label_stats

    def get_multiple_set_data(self, filenames, nb_inputs, with_S1):

        ds_train, ds_valid, ds_test = [], [], []
        label_stats_override = None
        if self.zscore and self.zscore_scope == "group_train":
            if getattr(self, "zscore_stats_path", None):
                label_stats_override = self.last_group_label_stats
            else:
                label_stats_override = self._fit_group_train_label_stats(
                    filenames,
                    nb_inputs,
                )

        if with_S1:
            print("with_S1 is True, using S1 data")

        for key in filenames:
            if key in ("Chewie_CO", "Mihili_CO"):
                for fileidx,filename in filenames[key].items():
                    monkey_ds_train, monkey_ds_valid, monkey_ds_test = (
                        self.dataloader[key].get_single_session_data(
                            filename,
                            nb_inputs=nb_inputs,
                            zscore=self.zscore,
                            label_stats_override=label_stats_override,
                        )
                    )
                    ds_train.append(monkey_ds_train)
                    ds_valid.append(monkey_ds_valid)
                    ds_test.append(monkey_ds_test)
            elif key == "MAZE":
                for fileidx,filename in filenames[key].items():
                    monkey_ds_train, monkey_ds_valid, monkey_ds_test = (
                        self.dataloader["MAZE"].get_single_session_data(
                            filename, nb_inputs=nb_inputs, with_PMd=with_S1, zscore=self.zscore
                        )
                    )
                    ds_train.append(monkey_ds_train)
                    ds_valid.append(monkey_ds_valid)
                    ds_test.append(monkey_ds_test)
            else:
                raise ValueError(f"Unknown key {key}.")

        dataset_train = torch.utils.data.ConcatDataset(ds_train)
        dataset_valid = torch.utils.data.ConcatDataset(ds_valid)

        return dataset_train, dataset_valid, ds_test


    def get_single_session_data(self, filename, monkeyname, nb_inputs):
        if self.zscore and self.zscore_scope == "group_train":
            if self.last_group_label_stats is None:
                raise ValueError(
                    "data.zscore_scope=group_train requires group stats fitted by "
                    "get_multiple_set_data(); single-session evaluation must load "
                    "the saved group z-score artifact first."
                )
        if monkeyname == "MAZE":
            train_dat, val_dat, test_dat = (
                self.dataloader["MAZE"].get_single_session_data(
                    filename,
                    nb_inputs=nb_inputs,
                    with_PMd=False,
                    zscore=self.zscore,
                )
            )
        elif monkeyname in ("Chewie_CO", "Mihili_CO"):
            train_dat, val_dat, test_dat = (
                self.dataloader[monkeyname].get_single_session_data(
                    filename,
                    nb_inputs=nb_inputs,
                    zscore=self.zscore,
                    label_stats_override=self.last_group_label_stats,
                )
            )
        else:
            raise ValueError(f"Unknown monkeyname {monkeyname}.")
        # if self.mix_continuous_uncontinuous:
        #     if monkeyname == "MAZE" or monkeyname == "RTT":
        #         # 获取连续 trial 数据(已为500步，无需补0)
        #         self.dataloader["MAZE"].continuous_trial=True
        #         self.dataloader["MAZE"].sample_duration = 2
        #         self.dataloader["MAZE"].n_time_steps = self.n_time_steps = int(2 / self.dt)
        #         train_dat_conti, val_dat_conti, test_dat_conti = (
        #                     self.dataloader["MAZE"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_PMd=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #
        #         # 获取1秒数据并补0到500步
        #         self.dataloader["MAZE"].continuous_trial=False
        #         self.dataloader["MAZE"].sample_duration = 1
        #         self.dataloader["MAZE"].n_time_steps = self.n_time_steps = int(1 / self.dt)
        #         train_dat_1, val_dat_1, test_dat_1 = (
        #                     self.dataloader["MAZE"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_PMd=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #         # 补0处理
        #         max_steps = int(2 / self.dt)  # 2秒数据的时间步数
        #         train_dat_1 = pad_sequences_to_max(train_dat_1, max_steps)
        #         val_dat_1 = pad_sequences_to_max(val_dat_1, max_steps)
        #
        #         self.dataloader["MAZE"].sample_duration = 0.7
        #         self.dataloader["MAZE"].n_time_steps = self.n_time_steps = int(0.7 / self.dt)
        #         train_dat_07, val_dat_07, test_dat_07 = (
        #                     self.dataloader["MAZE"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_PMd=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #         # 补0处理
        #         train_dat_07 = pad_sequences_to_max(train_dat_07, max_steps)
        #         val_dat_07 = pad_sequences_to_max(val_dat_07, max_steps)
        #
        #         self.dataloader["MAZE"].sample_duration = 0.4
        #         self.dataloader["MAZE"].n_time_steps = self.n_time_steps = int(0.4 / self.dt)
        #         train_dat_04, val_dat_04, test_dat_04 = (
        #                     self.dataloader["MAZE"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_PMd=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #         # 补0处理
        #         train_dat_04 = pad_sequences_to_max(train_dat_04, max_steps)
        #         val_dat_04 = pad_sequences_to_max(val_dat_04, max_steps)
        #
        #         train_dat=[]
        #         val_dat=[]
        #         train_dat.append(train_dat_conti)
        #         train_dat.append(train_dat_1)
        #         train_dat.append(train_dat_07)
        #         train_dat.append(train_dat_04)
        #         val_dat.append(val_dat_conti)
        #         val_dat.append(val_dat_1)
        #         val_dat.append(val_dat_07)
        #         val_dat.append(val_dat_04)
        #         train_dat = torch.utils.data.ConcatDataset(train_dat)
        #         val_dat = torch.utils.data.ConcatDataset(val_dat)
        #         test_dat = test_dat_conti
        #
        #     elif monkeyname == "C05":
        #
        #         # 获取连续 trial 数据(已为500步，无需补0)
        #         self.dataloader["C05"].continuous_trial=True
        #         self.dataloader["C05"].sample_duration = 2
        #         self.dataloader["C05"].n_time_steps = self.n_time_steps = int(2 / self.dt)
        #         train_dat_conti, val_dat_conti, test_dat_conti = (
        #                     self.dataloader["C05"].get_single_session_data(filename,zscore=self.zscore)
        #                 )
        #
        #         # 获取1秒数据并补0到500步
        #         self.dataloader["C05"].continuous_trial=False
        #         self.dataloader["C05"].sample_duration = 1
        #         self.dataloader["C05"].n_time_steps = self.n_time_steps = int(1 / self.dt)
        #         train_dat_1, val_dat_1, test_dat_1 = (
        #                     self.dataloader["C05"].get_single_session_data(filename,zscore=self.zscore)
        #                 )
        #         # 补0处理
        #         max_steps = int(2 / self.dt)  # 2秒数据的时间步数
        #         train_dat_1 = pad_sequences_to_max(train_dat_1, max_steps)
        #         val_dat_1 = pad_sequences_to_max(val_dat_1, max_steps)
        #
        #         # 获取0.7秒数据并补0到500步
        #         self.dataloader["C05"].sample_duration = 0.7
        #         self.dataloader["C05"].n_time_steps = self.n_time_steps = int(0.7 / self.dt)
        #         train_dat_07, val_dat_07, test_dat_07 = (
        #                     self.dataloader["C05"].get_single_session_data(filename,zscore=self.zscore)
        #                 )
        #         # 补0处理
        #         train_dat_07 = pad_sequences_to_max(train_dat_07, max_steps)
        #         val_dat_07 = pad_sequences_to_max(val_dat_07, max_steps)
        #
        #         # 获取0.4秒数据并补0到500步
        #         self.dataloader["C05"].sample_duration = 0.4
        #         self.dataloader["C05"].n_time_steps = self.n_time_steps = int(0.4 / self.dt)
        #         train_dat_04, val_dat_04, test_dat_04 = (
        #                     self.dataloader["C05"].get_single_session_data(filename,zscore=self.zscore)
        #                 )
        #         # 补0处理
        #         train_dat_04 = pad_sequences_to_max(train_dat_04, max_steps)
        #         val_dat_04 = pad_sequences_to_max(val_dat_04, max_steps)
        #
        #         train_dat=[]
        #         val_dat=[]
        #         train_dat.append(train_dat_conti)
        #         train_dat.append(train_dat_1)
        #         train_dat.append(train_dat_07)
        #         train_dat.append(train_dat_04)
        #         val_dat.append(val_dat_conti)
        #         val_dat.append(val_dat_1)
        #         val_dat.append(val_dat_07)
        #         val_dat.append(val_dat_04)
        #         train_dat = torch.utils.data.ConcatDataset(train_dat)
        #         val_dat = torch.utils.data.ConcatDataset(val_dat)
        #         test_dat = test_dat_conti
        #
        #     else:
        #         raise ValueError(f"Unknown monkeyname {monkeyname}.")
        # else:
        #     if monkeyname == "indy" or monkeyname == "loco":
        #         train_dat, val_dat, test_dat = (
        #                     self.dataloader["indy_and_loco"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_S1=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #     elif monkeyname == "MAZE" or monkeyname == "RTT":
        #         train_dat, val_dat, test_dat = (
        #                     self.dataloader["MAZE"].get_single_session_data(
        #                         filename,
        #                         nb_inputs=nb_inputs,
        #                         with_PMd=False,
        #                         zscore=self.zscore,
        #                     )
        #                 )
        #     elif monkeyname == "C05":
        #         train_dat, val_dat, test_dat = (
        #                     self.dataloader["C05"].get_single_session_data(filename,zscore=self.zscore)
        #                 )
        #     else:
        #         raise ValueError(f"Unknown monkeyname {monkeyname}.")


        return train_dat, val_dat, test_dat
