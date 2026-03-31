"""
This file defines a few dataset classes for sampling images (document, live captures and morphs)
on a few datasets.

Includes implementations for FLUXSynID, DemorphDB, FRLL, FEI, and HNU-FM. Each class handles specific
data structures and naming conventions while applying consistent transforms.

For new datasets, it is best to define a class similar to ones available now based on the data
and files in that dataset.
"""

import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
from utils.common_utils import get_image_path_with_extension
from utils.class_registry import ClassRegistry
from configs.paths import DefaultPaths
from datasets.transforms import get_transforms

datasets_registry = ClassRegistry()


@datasets_registry.add_to_registry(name="fluxsynid_demorphing")
class FLUXSynIDDemorphing(Dataset):
    def __init__(
        self, dataset_root, morphs_root, morphing_methods, live_img_types=None, transform_args=None, id_list=None
    ):
        """
        Args:
            dataset_root (str): Path to the root directory containing original FLUXSynID dataset.
            morphs_root (str): Path to the root directory containing FLUXSynID morphed images.
            morphing_methods (str | list[str]): Name(s) of the morphing methods to include (e.g., "UTW-NS").
            live_img_types (list[str], optional): Types of live capture images to use (e.g., "live_portrait").
            transform_args (dict, optional): transform_args field parameters from the config file.
            id_list (list[str], optional): List of identity IDs to filter the dataset. If None, all IDs are used.
        """
        valid_methods = ["UTW-NS", "UTW-StyleGAN2"]

        if isinstance(morphing_methods, str):
            morphing_methods = [morphing_methods]

        for m in morphing_methods:
            assert m in valid_methods, f'morphing_method = "{m}" is not implemented.'

        self.dataset_root = dataset_root
        self.morphs_root = morphs_root
        self.morphing_methods = morphing_methods

        for name, path in {"dataset_root": self.dataset_root, "morph_root": self.morphs_root}.items():
            if not os.path.isdir(path):
                raise FileNotFoundError(f"{name} not found: {path}")

        default_live_types = ["live_portrait", "pulid"]
        self.live_img_types = live_img_types or default_live_types
        self.live_img_suffixes = {
            "live_portrait": "_e_d1",
            "pulid": "_p_d1",
            "arc2face": "_a_d1",
        }

        invalid_types = [t for t in self.live_img_types if t not in self.live_img_suffixes]
        if invalid_types:
            raise ValueError(
                f"Invalid live image types: {invalid_types}. Valid options: {list(self.live_img_suffixes.keys())}"
            )

        self.morph_images = []
        for m in self.morphing_methods:
            morph_dir = os.path.join(self.morphs_root, m)
            if not os.path.isdir(morph_dir):
                raise FileNotFoundError(f"Morph path not found: {morph_dir}")

            all_imgs = os.listdir(morph_dir)
            selected_imgs = (
                all_imgs
                if id_list is None
                else [img for img in all_imgs if any(img.startswith(id_) for id_ in id_list)]
            )
            self.morph_images.extend([os.path.join(morph_dir, img) for img in selected_imgs])

        self.transform = get_transforms(transform_args)
        self.discriminator_imgs = False

    def __len__(self):
        return len(self.morph_images)

    def __getitem__(self, idx):
        path_to_morph = self.morph_images[idx]
        morph_image_name = os.path.basename(path_to_morph)

        id_b, id_a, _ = morph_image_name.rsplit(".", 1)[0].split("_")

        id_a_path = os.path.join(self.dataset_root, id_a)
        id_b_path = os.path.join(self.dataset_root, id_b)

        path_to_a = get_image_path_with_extension(id_a_path, suffix="_doc")
        path_to_b = get_image_path_with_extension(id_b_path, suffix="_doc")

        live_img_type = random.choice(self.live_img_types)
        live_suffix = self.live_img_suffixes[live_img_type]

        path_to_a_prime = get_image_path_with_extension(id_a_path, suffix=live_suffix)

        a_image = Image.open(path_to_a).convert("RGB")
        a_prime_image = Image.open(path_to_a_prime).convert("RGB")
        b_image = Image.open(path_to_b).convert("RGB")
        ab_image = Image.open(path_to_morph).convert("RGB")

        a_lr, a_prime_lr, b_lr, ab_lr = self.transform["tf_256"](a_image, a_prime_image, b_image, ab_image)
        a_lr_clean, a_prime_lr_clean, b_lr_clean = self.transform["tf_256_clean"](a_image, a_prime_image, b_image)
        a_hr = a_prime_hr = b_hr = torch.empty(0)

        if self.discriminator_imgs:
            a_hr, a_prime_hr, b_hr = self.transform["tf_1024"](a_image, a_prime_image, b_image)

        # This resets all transforms
        self.transform["tf_256"].reset()

        return a_lr, a_prime_lr, b_lr, ab_lr, a_lr_clean, a_prime_lr_clean, b_lr_clean, a_hr, a_prime_hr, b_hr


@datasets_registry.add_to_registry(name="demorph_db_demorphing")
class DemorphDBDemorphing(Dataset):
    def __init__(self, dataset_root, morphing_methods, test_subset=None, test_ids_file=None, transform_args=None):
        """
        Args:
            dataset_root (str): Path to the root directory containing original DemorphDB dataset.
            morphing_methods (str | list[str]): Name(s) of the morphing methods to include (e.g., "UTW-NS").
            test_subset (bool | None, optional): Controls filtering based on test_ids_file.
                If True, loads only IDs in the file. If False, loads IDs not in the file.
                If None, loads all available images.
            test_ids_file (str, optional): Path to the text file containing test identity IDs.
                Defaults to a configured path in DefaultPaths if None.
            transform_args (dict, optional): transform_args field parameters from the config file.
        """
        valid_methods = ["UTW", "UTW-NS", "UTW-StyleGAN2"]

        if isinstance(morphing_methods, str):
            morphing_methods = [morphing_methods]

        for m in morphing_methods:
            assert m in valid_methods, f'morphing_method = "{m}" is not implemented.'

        self.dataset_root = dataset_root
        self.morphing_methods = morphing_methods

        if not os.path.isdir(self.dataset_root):
            raise FileNotFoundError(f"dataset_root not found: {self.dataset_root}")

        if test_ids_file is None:
            test_ids_file = DefaultPaths.demorph_db_test_ids
            if not os.path.exists(test_ids_file):
                raise FileNotFoundError(f"demorph_db_test_ids.txt is not found: {test_ids_file}")

        with open(test_ids_file, "r") as f:
            test_ids = [line.strip() for line in f]

        morph_images_all = []
        for m in self.morphing_methods:
            morph_path = os.path.join(dataset_root, m)
            if not os.path.isdir(morph_path):
                raise FileNotFoundError(f"Morph path not found: {morph_path}")

            morph_images = os.listdir(morph_path)

            if test_subset is not None:
                if test_subset:
                    morph_images = [img for img in morph_images if any(img.startswith(id_) for id_ in test_ids)]
                else:
                    morph_images = [img for img in morph_images if not any(img.startswith(id_) for id_ in test_ids)]

            morph_images_all.extend([os.path.join(morph_path, img) for img in morph_images])

        self.morph_images = morph_images_all
        self.transform = get_transforms(transform_args)
        self.discriminator_imgs = False

    def __len__(self):
        return len(self.morph_images)

    def __getitem__(self, idx):
        path_to_morph = self.morph_images[idx]
        morph_image_name = os.path.basename(path_to_morph)
        id_b, b_name, id_a, a_name = morph_image_name.rsplit(".", 1)[0].split("_")

        id_a_path = os.path.join(self.dataset_root, id_a)
        id_b_path = os.path.join(self.dataset_root, id_b)

        path_to_a = get_image_path_with_extension(id_a_path, image_base=a_name)
        path_to_b = get_image_path_with_extension(id_b_path, image_base=b_name)

        all_images_a = os.listdir(id_a_path)
        all_images_a.remove(os.path.basename(path_to_a))
        a_prime_name = random.choice(all_images_a)
        path_to_a_prime = os.path.join(id_a_path, a_prime_name)

        a_image = Image.open(path_to_a).convert("RGB")
        a_prime_image = Image.open(path_to_a_prime).convert("RGB")
        b_image = Image.open(path_to_b).convert("RGB")
        ab_image = Image.open(path_to_morph).convert("RGB")

        a_lr, a_prime_lr, b_lr, ab_lr = self.transform["tf_256"](a_image, a_prime_image, b_image, ab_image)
        a_lr_clean, a_prime_lr_clean, b_lr_clean = self.transform["tf_256_clean"](a_image, a_prime_image, b_image)
        a_hr = a_prime_hr = b_hr = torch.empty(0)

        if self.discriminator_imgs:
            a_hr, a_prime_hr, b_hr = self.transform["tf_1024"](a_image, a_prime_image, b_image)

        # This resets all transforms
        self.transform["tf_256"].reset()

        return a_lr, a_prime_lr, b_lr, ab_lr, a_lr_clean, a_prime_lr_clean, b_lr_clean, a_hr, a_prime_hr, b_hr


@datasets_registry.add_to_registry(name="frll_morphs_demorphing")
class FRLLMorphsDemorphing(Dataset):
    def __init__(self, dataset_root, morphing_methods, transform_args=None):
        """
        Args:
            dataset_root (str): Path to the root directory containing original FRLL dataset.
            morphing_methods (str | list[str]): Name(s) of the morphing methods to include (e.g., "morph_amsl").
            transform_args (dict, optional): transform_args field parameters from the config file.
        """

        valid_methods = [
            "morph_amsl",
            "morph_facemorpher",
            "morph_opencv",
            "morph_stylegan",
            "morph_webmorph",
            "morph_utw",
            "morph_utw_stylegan",
        ]

        if isinstance(morphing_methods, str):
            morphing_methods = [morphing_methods]

        for m in morphing_methods:
            assert m in valid_methods, f'morphing_method = "{m}" is not implemented.'

        self.dataset_root = dataset_root
        self.morphing_methods = morphing_methods

        if not os.path.isdir(self.dataset_root):
            raise FileNotFoundError(f"dataset_root not found: {self.dataset_root}")

        self.morph_images = []
        for m in self.morphing_methods:
            morph_path = os.path.join(dataset_root, m)
            if not os.path.isdir(morph_path):
                raise FileNotFoundError(f"Morph path not found: {morph_path}")

            files = [os.path.join(morph_path, f) for f in os.listdir(morph_path)]
            self.morph_images.extend(files)

        self.transform = get_transforms(transform_args)
        self.discriminator_imgs = False

    def __len__(self):
        return len(self.morph_images)

    def __getitem__(self, idx):
        path_to_morph = self.morph_images[idx]
        morph_image_name = os.path.basename(path_to_morph)
        id_b, id_a = morph_image_name.rsplit(".", 1)[0].split("_")

        path_to_a = os.path.join(self.dataset_root, "raw", "neutral_front", f"{id_a}_03.jpg")
        path_to_b = os.path.join(self.dataset_root, "raw", "neutral_front", f"{id_b}_03.jpg")
        path_to_a_prime = os.path.join(self.dataset_root, "raw", "smiling_front", f"{id_a}_08.jpg")

        a_image = Image.open(path_to_a).convert("RGB")
        a_prime_image = Image.open(path_to_a_prime).convert("RGB")
        b_image = Image.open(path_to_b).convert("RGB")
        ab_image = Image.open(path_to_morph).convert("RGB")

        a_lr, a_prime_lr, b_lr, ab_lr = self.transform["tf_256"](a_image, a_prime_image, b_image, ab_image)
        a_lr_clean, a_prime_lr_clean, b_lr_clean = self.transform["tf_256_clean"](a_image, a_prime_image, b_image)
        a_hr = a_prime_hr = b_hr = torch.empty(0)

        if self.discriminator_imgs:
            a_hr, a_prime_hr, b_hr = self.transform["tf_1024"](a_image, a_prime_image, b_image)

        # This resets all transforms
        self.transform["tf_256"].reset()

        return a_lr, a_prime_lr, b_lr, ab_lr, a_lr_clean, a_prime_lr_clean, b_lr_clean, a_hr, a_prime_hr, b_hr


@datasets_registry.add_to_registry(name="fei_morphs_demorphing")
class FEIMorphsDemorphing(Dataset):
    def __init__(
        self,
        dataset_root,
        morphs_root,
        morphing_methods,
        morphing_factors=50,
        live_img_types=None,
        flip_acc=False,  # when True, criminal restoration is used instead of accomplice restoration
        transform_args=None,
    ):
        """
        Args:
            dataset_root (str): Path to the root directory containing original FEI dataset.
            morphs_root (str): Path to the root directory containing FEI Morph V2 dataset.
            morphing_methods (str | list[str]): Name(s) of the morphing methods to include (e.g., "C02").
            morphing_factors (int | str | list, optional): Morphing factor values to filter (options: 30 and 50).
            live_img_types (list[str], optional): Types of live capture images to use (options: 12 and 13).
            flip_acc (bool, optional): If True, swaps the roles of identity A and B
                (accomplice (if False) vs criminal (if True) restoration scenarios).
            transform_args (dict, optional): transform_args field parameters from the config file.
        """
        valid_methods = ["C02", "C03", "C05", "C08", "C15", "C16"]
        valid_factors = ["30", "50"]

        if isinstance(morphing_methods, str):
            morphing_methods = [morphing_methods]
        if isinstance(morphing_factors, int):
            morphing_factors = [str(morphing_factors)]
        elif isinstance(morphing_factors, str):
            morphing_factors = [morphing_factors]
        else:
            morphing_factors = [str(f) for f in morphing_factors]

        for m in morphing_methods:
            assert m in valid_methods, f'morphing_method = "{m}" is not implemented.'
        for f in morphing_factors:
            assert f in valid_factors, f'morphing_factor = "{f}" is not implemented.'

        default_live_types = ["12", "13"]
        self.live_img_types = live_img_types or default_live_types
        self.flip_acc = flip_acc

        invalid_types = [t for t in self.live_img_types if t not in default_live_types]
        if invalid_types:
            raise ValueError(f"Invalid live image types: {invalid_types}. Valid options: {default_live_types}")

        self.dataset_root = dataset_root
        self.morphs_root = morphs_root
        self.morphing_methods = morphing_methods
        self.morphing_factors = morphing_factors

        if not os.path.isdir(self.dataset_root):
            raise FileNotFoundError(f"dataset_root not found: {self.dataset_root}")

        if not os.path.isdir(self.morphs_root):
            raise FileNotFoundError(f"morphs_root not found: {self.morphs_root}")

        # Collect morphs matching any of the allowed methods and factors
        self.morph_images = []
        for fname in os.listdir(self.morphs_root):
            parts = fname.split("_")
            method = parts[3]
            f1 = parts[4][1:]
            f2 = parts[5][1:]
            if method in self.morphing_methods and f1 in self.morphing_factors and f2 in self.morphing_factors:
                self.morph_images.append(fname)

        self.transform = get_transforms(transform_args)
        self.discriminator_imgs = False

    def __len__(self):
        return len(self.morph_images)

    def __getitem__(self, idx):
        morph_image_name = self.morph_images[idx]
        path_to_morph = os.path.join(self.morphs_root, morph_image_name)

        parts = morph_image_name.rsplit(".", 1)[0].split("_")
        if self.flip_acc:
            a_name, b_name = parts[1], parts[2]
        else:
            b_name, a_name = parts[1], parts[2]

        id_a = a_name.split("-")[0]

        path_to_a = get_image_path_with_extension(self.dataset_root, image_base=a_name)
        path_to_b = get_image_path_with_extension(self.dataset_root, image_base=b_name)
        a_prime_type = random.choice(self.live_img_types)
        path_to_a_prime = get_image_path_with_extension(self.dataset_root, image_base=f"{id_a}-{a_prime_type}")

        a_image = Image.open(path_to_a).convert("RGB")
        a_prime_image = Image.open(path_to_a_prime).convert("RGB")
        b_image = Image.open(path_to_b).convert("RGB")
        ab_image = Image.open(path_to_morph).convert("RGB")

        a_lr, a_prime_lr, b_lr, ab_lr = self.transform["tf_256"](a_image, a_prime_image, b_image, ab_image)
        a_lr_clean, a_prime_lr_clean, b_lr_clean = self.transform["tf_256_clean"](a_image, a_prime_image, b_image)
        a_hr = a_prime_hr = b_hr = torch.empty(0)

        if self.discriminator_imgs:
            a_hr, a_prime_hr, b_hr = self.transform["tf_1024"](a_image, a_prime_image, b_image)

        # This resets all transforms
        self.transform["tf_256"].reset()

        return a_lr, a_prime_lr, b_lr, ab_lr, a_lr_clean, a_prime_lr_clean, b_lr_clean, a_hr, a_prime_hr, b_hr


@datasets_registry.add_to_registry(name="hnu_fm_morphs_demorphing")
class HNUFMMorphsDemorphing(Dataset):
    def __init__(self, dataset_root, live_img_types=None, transform_args=None):
        """
        Args:
            dataset_root (str): Path to the root directory containing modified HNU-FM dataset.
            live_img_types (list[str], optional): Types of live capture images to use
                (options: scenario_1 and scenario_2).
            transform_args (dict, optional): transform_args field parameters from the config file.
        """
        default_live_types = ["scenario_1", "scenario_2"]
        self.live_img_types = live_img_types or default_live_types

        invalid_types = [t for t in self.live_img_types if t not in default_live_types]
        if invalid_types:
            raise ValueError(f"Invalid live image types: {invalid_types}. Valid options: {default_live_types}")

        self.dataset_root = dataset_root

        if not os.path.isdir(self.dataset_root):
            raise FileNotFoundError(f"dataset_root not found: {self.dataset_root}")

        self.morphs_root = os.path.join(dataset_root, "FaceMDB1", "q100", "whole")
        self.bona_fide_root = os.path.join(dataset_root, "FaceMDB1", "q100", "real")
        self.doc_imgs_root = os.path.join(self.bona_fide_root, "scenario_1")

        self.morph_images = os.listdir(self.morphs_root)

        self.transform = get_transforms(transform_args)
        self.discriminator_imgs = False

    def __len__(self):
        return len(self.morph_images)

    def __getitem__(self, idx):
        morph_image_name = self.morph_images[idx]
        path_to_morph = os.path.join(self.morphs_root, morph_image_name)

        id_a, id_b = morph_image_name.split("_")[0], morph_image_name.split("_")[2]

        imgs_a = [
            os.path.join(self.doc_imgs_root, f) for f in os.listdir(self.doc_imgs_root) if f.startswith(f"{id_a}_")
        ]
        imgs_b = [
            os.path.join(self.doc_imgs_root, f) for f in os.listdir(self.doc_imgs_root) if f.startswith(f"{id_b}_")
        ]
        path_to_a = random.choice(imgs_a)
        path_to_b = random.choice(imgs_b)

        a_prime_type = random.choice(self.live_img_types)
        imgs_a_prime = [
            os.path.join(self.bona_fide_root, a_prime_type, f)
            for f in os.listdir(os.path.join(self.bona_fide_root, a_prime_type))
            if f.startswith(f"{id_a}_")
        ]
        imgs_a_prime = [p for p in imgs_a_prime if os.path.basename(p) != os.path.basename(path_to_a)]
        path_to_a_prime = random.choice(imgs_a_prime)

        a_image = Image.open(path_to_a).convert("RGB")
        a_prime_image = Image.open(path_to_a_prime).convert("RGB")
        b_image = Image.open(path_to_b).convert("RGB")
        ab_image = Image.open(path_to_morph).convert("RGB")

        a_lr, a_prime_lr, b_lr, ab_lr = self.transform["tf_256"](a_image, a_prime_image, b_image, ab_image)
        a_lr_clean, a_prime_lr_clean, b_lr_clean = self.transform["tf_256_clean"](a_image, a_prime_image, b_image)
        a_hr = a_prime_hr = b_hr = torch.empty(0)

        if self.discriminator_imgs:
            a_hr, a_prime_hr, b_hr = self.transform["tf_1024"](a_image, a_prime_image, b_image)

        # This resets all transforms
        self.transform["tf_256"].reset()

        return a_lr, a_prime_lr, b_lr, ab_lr, a_lr_clean, a_prime_lr_clean, b_lr_clean, a_hr, a_prime_hr, b_hr
