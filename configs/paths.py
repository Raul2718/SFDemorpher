import os
from dataclasses import dataclass, fields

models_dir = "models/"


@dataclass
class DefaultPathsClass:
    frs_thresholds: str = os.path.join("metrics", "frs_thresholds.json")
    demorph_db_test_ids: str = os.path.join("configs", "demorph_db_test_ids.txt")
    adaface_weights: str = os.path.join(
        models_dir, "face_recognition", "adaface", "checkpoints", "adaface_ir101_webface12m.ckpt"
    )
    arcface_weights: str = os.path.join(models_dir, "face_recognition", "arcface", "checkpoints", "ArcFace.pth")
    curricularface_weights: str = os.path.join(
        models_dir, "face_recognition", "curricularface", "checkpoints", "CurricularFace.pth"
    )
    birefnet_weights: str = os.path.join(models_dir, "BiRefNet", "BiRefNet-portrait-epoch_150.pth")
    stylegan_weights: str = os.path.join(models_dir, "psp", "stylegan2", "checkpoints", "stylegan2-ffhq-config-f.pt")
    stylegan_weights_pkl: str = os.path.join(
        models_dir, "psp", "stylegan2", "checkpoints", "stylegan2-ffhq-config-f.pkl"
    )
    sfe_encoder_weights: str = os.path.join(models_dir, "psp", "encoders", "checkpoints", "sfe_inverter_light.pt")
    restyle_id_weights: str = os.path.join(
        models_dir,
        "demorphers",
        "styledemorpher",
        "trained_models",
        "iterative_encoder",
        "checkpoints",
        "checkpoint_last.pth.tar",
    )
    styledemorpher_traditional_weights: str = os.path.join(
        models_dir,
        "demorphers",
        "styledemorpher",
        "trained_models",
        "demorpher_traditional",
        "checkpoints",
        "checkpoint_last.pth.tar",
    )
    styledemorpher_stylegan2_weights: str = os.path.join(
        models_dir,
        "demorphers",
        "styledemorpher",
        "trained_models",
        "demorpher_stylegan2",
        "checkpoints",
        "checkpoint_last.pth.tar",
    )
    dlib_shape_predictor: str = os.path.join(models_dir, "dlib", "shape_predictor_68_face_landmarks.dat")
    sfdemorpher_weights: str = os.path.join("experiments", "SFDemorpher", "checkpoints", "iteration_68000_0.6277.pt")

    def __iter__(self):
        for field in fields(self):
            yield field.name, getattr(self, field.name)


DefaultPaths = DefaultPathsClass()
