import random
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode, hflip
from torchvision.transforms import functional as TF


# Caches do_apply and params per augmentation instance within one multi-image call
class SharedDecisionState:
    def __init__(self):
        self.cache = {}

    def decide(self, key, p, sampler):
        if key not in self.cache:
            do_apply = random.random() < float(p)
            params = sampler() if do_apply else None
            self.cache[key] = (do_apply, params)
        return self.cache[key]

    def reset(self):
        self.cache.clear()


class SharedAugmentBase:
    def __init__(self, p=1.0, shared_state=None, decision_key=None):
        self.p = float(p)
        self.shared_state = shared_state or SharedDecisionState()
        self.decision_key = decision_key or self.__class__.__name__

    def __call__(self, *images):
        if not images:
            return images
        do_apply, params = self.shared_state.decide(
            key=self.decision_key,
            p=self.p,
            sampler=lambda: self.sample_params(),
        )
        out = []
        for img in images:
            out.append(self.apply_one(img, params) if do_apply else img)
        return out if len(out) > 1 else out[0]


class SharedRandomHorizontalFlip(SharedAugmentBase):
    def sample_params(self):
        return None

    def apply_one(self, img, _):
        return hflip(img)


class SharedColorJitter(SharedAugmentBase):
    def __init__(self, brightness, contrast, saturation, hue, p=1.0, shared_state=None):
        super().__init__(p=p, shared_state=shared_state)

        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def sample_params(self):
        params = transforms.ColorJitter.get_params(self.brightness, self.contrast, self.saturation, self.hue)
        return params

    def apply_one(self, img, params):
        _, brightness_factor, contrast_factor, saturation_factor, hue_factor = params
        img = TF.adjust_brightness(img, brightness_factor)
        img = TF.adjust_contrast(img, contrast_factor)
        img = TF.adjust_saturation(img, saturation_factor)
        img = TF.adjust_hue(img, hue_factor)
        return img


class SharedGaussianBlur(SharedAugmentBase):
    def __init__(self, kernel_size, sigma, p=1.0, shared_state=None):
        super().__init__(p=p, shared_state=shared_state)
        self.kernel_size = kernel_size
        self.sigma = sigma

    def sample_params(self):
        if isinstance(self.sigma, (list, tuple)):
            return random.uniform(self.sigma[0], self.sigma[1])
        return float(self.sigma)

    def apply_one(self, img, sigma):
        return TF.gaussian_blur(img, kernel_size=self.kernel_size, sigma=sigma)


# Call one transform on N correlated images, supports shared state reset
class UniversalTransformWrapper:
    def __init__(self, transform, shared_states=None):
        self.transform = transform
        self._shared_states = shared_states or []

    def __call__(self, *images):
        if isinstance(self.transform, SharedAugmentBase):
            return self.transform(*images)
        processed = [self.transform(img) for img in images]
        return processed if len(processed) > 1 else processed[0]

    def reset(self):
        for s in self._shared_states:
            if hasattr(s, "reset"):
                s.reset()


def get_transforms(transform_args=None):
    """
    Config example:
      shared_decisions: true        # share decisions for all augs
      normalize_mean: [0.5, 0.5, 0.5]
      normalize_std:  [0.5, 0.5, 0.5]
      augmentations:                # global defaults (can be overridden per transform)
        flip: { p: 0.5 }
        color_jitter: { p: 1.0, brightness: [0.8, 1.2], contrast: [0.8, 1.2], saturation: [0.8, 1.2], hue: [-0.02, 0.02] }
      transforms:
        tf_256:
          size: [256, 256]
          augmentations:            # optional overrides
            flip: { p: 0.5 }
        tf_1024:
          size: null                # use null for no resize
    """
    if transform_args is None:
        transform_args = {}

    transforms_cfg = transform_args.get("transforms", {"default": transform_args})

    global_augs = transform_args.get("augmentations", {}) or {}

    norm_mean = transform_args.get("normalize_mean", [0.5, 0.5, 0.5])
    norm_std = transform_args.get("normalize_std", [0.5, 0.5, 0.5])

    named_transforms = {}

    # global shared states per augmentation type
    shared_states_by_aug = {}

    for name, cfg in transforms_cfg.items():

        size = cfg.get("size", None)
        per_augs = cfg.get("augmentations", {}) or {}

        shared_states = []

        ops = []

        # Resize
        if size:
            ops.append(transforms.Resize(size, interpolation=InterpolationMode.LANCZOS))

        # Flip
        flip_cfg = per_augs.get("flip", global_augs.get("flip"))
        if flip_cfg:
            fp = float(flip_cfg.get("p", 0.0))
            flip_shared = bool(flip_cfg.get("shared", False))

            if flip_shared:
                if "flip" not in shared_states_by_aug:
                    shared_states_by_aug["flip"] = SharedDecisionState()

                flip_state = shared_states_by_aug["flip"]
                ops.append(SharedRandomHorizontalFlip(p=fp, shared_state=flip_state))
                shared_states.append(flip_state)
            else:
                ops.append(transforms.RandomHorizontalFlip(p=fp))

        # ColorJitter
        cj = per_augs.get("color_jitter", global_augs.get("color_jitter"))
        if cj:
            cj_p = float(cj.get("p", 0.0))
            args = dict(
                brightness=list(cj.get("brightness", [1.0, 1.0])),
                contrast=list(cj.get("contrast", [1.0, 1.0])),
                saturation=list(cj.get("saturation", [1.0, 1.0])),
                hue=list(cj.get("hue", [-0.0, 0.0])),
            )

            cj_shared = bool(cj.get("shared", False))

            if cj_shared:
                if "color_jitter" not in shared_states_by_aug:
                    shared_states_by_aug["color_jitter"] = SharedDecisionState()

                cj_state = shared_states_by_aug["color_jitter"]
                ops.append(SharedColorJitter(p=cj_p, shared_state=cj_state, **args))
                shared_states.append(cj_state)
            else:
                ops.append(transforms.RandomApply([transforms.ColorJitter(**args)], p=cj_p))

        # Gaussian Blur
        gb = per_augs.get("gaussian_blur", global_augs.get("gaussian_blur"))
        if gb:
            gb_p = float(gb.get("p", 0.0))
            kernel_size = int(gb.get("kernel_size", 3))
            sigma = gb.get("sigma", [0.1, 2.0])
            gb_shared = bool(gb.get("shared", False))

            if gb_shared:
                if "gaussian_blur" not in shared_states_by_aug:
                    shared_states_by_aug["gaussian_blur"] = SharedDecisionState()
                gb_state = shared_states_by_aug["gaussian_blur"]
                ops.append(SharedGaussianBlur(kernel_size=kernel_size, sigma=sigma, p=gb_p, shared_state=gb_state))
                shared_states.append(gb_state)
            else:
                ops.append(
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=kernel_size, sigma=sigma)],
                        p=gb_p,
                    )
                )

        # ToTensor + Normalize
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(norm_mean, norm_std),
            ]
        )

        base_tf = transforms.Compose(ops)
        named_transforms[name] = UniversalTransformWrapper(base_tf, shared_states=shared_states)

    if len(named_transforms) == 1:
        return next(iter(named_transforms.values()))
    return named_transforms
