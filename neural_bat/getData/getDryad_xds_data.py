from .getDryad_Jango_data import DatasetLoader_Dryad_Jango


class DatasetLoader_Dryad_XDS(DatasetLoader_Dryad_Jango):
    pass


class DatasetLoader_Dryad_Chewie_CO(DatasetLoader_Dryad_XDS):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("dataset_name", "Chewie_CO")
        kwargs.setdefault("file_glob", "Chewie_*.mat")
        kwargs.setdefault("target_source", "corners")
        kwargs.setdefault("target_transform_mode", "affine")
        kwargs.setdefault("target_trial_offset", 0)
        kwargs.setdefault("trial_window_mode", "gocue_to_end")
        kwargs.setdefault("target_slots", 3)
        super().__init__(*args, **kwargs)


class DatasetLoader_Dryad_Mihili_CO(DatasetLoader_Dryad_XDS):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("dataset_name", "Mihili_CO")
        kwargs.setdefault("file_glob", "Mihili_*.mat")
        kwargs.setdefault("target_source", "corners")
        kwargs.setdefault("target_transform_mode", "affine")
        kwargs.setdefault("target_trial_offset", "auto")
        kwargs.setdefault("trial_window_mode", "gocue_to_end")
        kwargs.setdefault("target_slots", 3)
        super().__init__(*args, **kwargs)
