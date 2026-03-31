import os
from utils.common_utils import toggle_grad
from models.methods import SFDemorpher, SFDemorpher_IDM


def load_sfdemorpher(device, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}!")

    model = SFDemorpher(device=device, checkpoint_path=checkpoint_path, no_disc=True)

    toggle_grad(model.demorpher, False)
    model.eval()

    return model


def load_sfdemorpher_idm(device, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}!")

    model = SFDemorpher_IDM(device=device, checkpoint_path=checkpoint_path, no_disc=True)

    toggle_grad(model.demorpher, False)
    model.eval()

    return model
