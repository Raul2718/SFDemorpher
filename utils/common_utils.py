import numpy as np
import torch
import warnings
import random
import os
import torch.nn.functional as F
from pathlib import Path


warnings.filterwarnings("ignore", category=UserWarning)


def toggle_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def get_keys(d, name, key="state_dict"):
    if key in d:
        d = d[key]
    if name in d and isinstance(d[name], dict):
        # Handle nested dict case
        return d[name]
    d_filt = {k[len(name) + 1 :]: v for k, v in d.items() if k.startswith(name + ".")}
    return d_filt


def printer(obj, tabs=0):
    for key, value in obj.items():
        try:
            _ = value.items()
            print(" " * tabs + str(key) + ":")
            printer(value, tabs + 4)
        except:
            print(f" " * tabs + str(key) + " : " + str(value))


def get_image_path_with_extension(base_path, image_base=None, suffix=None):
    possible_extensions = {"jpg", "png", "jpeg", "JPG", "PNG", "JPEG"}
    base_path = Path(base_path)

    if image_base:
        for ext in possible_extensions:
            candidate = base_path / f"{image_base}.{ext}"
            if candidate.is_file():
                return str(candidate)
    elif suffix:
        for file in base_path.iterdir():
            if file.is_file() and file.suffix[1:] in possible_extensions:
                if file.stem.endswith(suffix):
                    return str(file)

    raise ValueError(f"No matching image found in {base_path}")


def setup_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def feats_to_device(feats, device):
    for feat in feats:
        if feat is not None:
            feat = feat.to(device)
    return feats


def scale_mask(mask, height, width):
    return F.interpolate(mask, size=(height, width), mode="bilinear", align_corners=True).clamp(0, 1)


def normalize_0_to_1(x):
    return (x + 1) / 2  # [-1, 1] => [0, 1]


def get_demorph_db_test_ids(demorph_db_root, original_test_dataset_root):
    test_images = set()
    for root, dirs, files in os.walk(original_test_dataset_root):
        for file in files:
            test_images.add(file)

    ids = [str(i).zfill(6) for i in range(1653)]
    test_ids = []
    for id_ in ids:
        id_path = os.path.join(demorph_db_root, id_)
        files = os.listdir(id_path)

        if len(files) == 1:  # Only proceed if there is a single image in the directory (facelab_london dataset only)
            if files[0] in test_images:
                test_ids.append(id_)

    return test_ids
