from .ubnormal import build as build_ubnormal
from .shanghaitech import build as build_shanghaitech
from .chad import build as build_chad

def build_dataset(dataset_file: str, image_set: str, args):
    if dataset_file == "ubnormal":
        return build_ubnormal(image_set, args)
    if dataset_file == "shanghaitech":
        return build_shanghaitech(image_set, args)
    if dataset_file == "chad":
        return build_chad(image_set, args)
    raise ValueError(f"dataset {dataset_file} not supported")
