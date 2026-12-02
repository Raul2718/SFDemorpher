import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
from configs.paths import DefaultPaths
from models.psp.stylegan2.model import Generator, EqualLinear
from models.face_recognition.networks import get_blocks, bottleneck_IR, bottleneck_IR_SE


class MapToStyle(nn.Module):
    def __init__(self, in_c, out_c, spatial):
        super().__init__()
        self.out_c = out_c
        self.spatial = spatial
        num_pools = int(np.log2(spatial))
        modules = []
        modules += [nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1), nn.LeakyReLU()]
        for i in range(num_pools - 1):
            modules += [nn.Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1), nn.LeakyReLU()]
        self.convs = nn.Sequential(*modules)
        self.linear = EqualLinear(out_c, out_c, lr_mul=1)  # , activation='torch_fused_lrelu'

    def forward(self, x):
        x = self.convs(x)
        x = x.view(-1, self.out_c)
        x = self.linear(x)
        return x


class MapToStyleWithDropout(nn.Module):
    def __init__(self, in_c, out_c, spatial, dropout_p=0.2):
        super().__init__()
        self.out_c = out_c
        self.spatial = spatial
        num_pools = int(np.log2(spatial))
        modules = []
        modules += [
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(),
        ]
        for i in range(num_pools - 1):
            modules += [
                nn.Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(),
            ]
        self.convs = nn.Sequential(*modules)
        self.linear = EqualLinear(out_c, out_c, lr_mul=1)

    def add_dropout(self, dropout_p=0.2):
        """Inject dropout layers after ReLU activations in the conv blocks."""
        modules_with_dropout = []
        for layer in self.convs:
            modules_with_dropout.append(layer)
            if isinstance(layer, nn.LeakyReLU):
                modules_with_dropout.append(nn.Dropout2d(dropout_p))
        self.convs = nn.Sequential(*modules_with_dropout)

    def forward(self, x):
        x = self.convs(x)
        x = x.view(-1, self.out_c)
        x = self.linear(x)
        return x


############################### ReStyle-ID ###############################
class ReStyleID(nn.Module):
    def __init__(self, opts=None):
        super().__init__()
        if opts is None:
            opts = {}
        num_layers = opts.get("num_layers", 50)
        mode = opts.get("mode", "ir_se")

        assert num_layers in [50, 100, 152], "num_layers should be 50, 100, or 152"
        assert mode in ["ir", "ir_se"], "mode should be ir or ir_se"

        blocks = get_blocks(num_layers)
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE

        self.dual_input_layer = nn.Sequential(
            nn.Conv2d(6, 64, (3, 3), 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
        )

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(unit_module(bottleneck.in_channel, bottleneck.depth, bottleneck.stride))
        self.body = nn.Sequential(*modules)
        self.styles = nn.ModuleList()
        self.style_count = 18

        for i in range(self.style_count):
            style = MapToStyle(512, 512, 16)
            self.styles.append(style)

    def forward(self, x_t, x_i):
        concat_x = torch.cat([x_t, x_i], dim=1)

        x = self.dual_input_layer(concat_x)
        x = self.body(x)

        latents = []
        for j in range(self.style_count):
            latents.append(self.styles[j](x))
        out = torch.stack(latents, dim=1)

        return out


############## Image demorpher using pretrained encoder ##############
class ImageDemorpher(nn.Module):
    def __init__(self, opts=None):
        super().__init__()
        if opts is None:
            opts = {}
        num_layers = opts.get("num_layers", 50)
        mode = opts.get("mode", "ir_se")
        self.morph_styles = opts.get("morph_styles", list(range(18)))

        assert num_layers in [50, 100, 152], "num_layers should be 50, 100, or 152"
        assert mode in ["ir", "ir_se"], "mode should be ir or ir_se"

        blocks = get_blocks(num_layers)
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE

        self.dual_input_layer = nn.Sequential(
            nn.Conv2d(6, 64, (3, 3), 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
        )

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(unit_module(bottleneck.in_channel, bottleneck.depth, bottleneck.stride))
        self.body = nn.Sequential(*modules)
        self.styles = nn.ModuleList()
        self.style_count = 18

        for i in range(18):
            # New blocks with dropout
            style = MapToStyleWithDropout(512, 512, 16)
            self.styles.append(style)

    def add_dropouts(self):
        for style in self.styles:
            style.add_dropout()

    def forward(self, x_t, x_i):
        concat_x = torch.cat([x_t, x_i], dim=1)

        x = self.dual_input_layer(concat_x)
        x = self.body(x)

        deltas = torch.zeros((x_t.shape[0], self.style_count, 512), device=x_t.device)
        for idx, i in enumerate(self.morph_styles):
            deltas[:, i, :] = self.styles[i](x)

        return deltas


def load_checkpoint(checkpoint_file, model, device):
    print("=> Loading checkpoint")
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    known_keys = ["state_dict", "optimizer", "scheduler", "torch_rng_state", "numpy_rng_state", "random_rng_state"]
    params = {key: value for key, value in checkpoint.items() if key not in known_keys}

    del checkpoint
    torch.cuda.empty_cache()

    return params


class StyleDemorpher(nn.Module):
    def __init__(self, device, demorpher_type="stylegan2"):
        super().__init__()

        self.device = device

        assert demorpher_type in [
            "traditional",
            "stylegan2",
        ], f"Invalid StyleDemorpher type: {demorpher_type}. Options: 'traditional' or 'stylegan2'."

        self.demorpher = self.load_demorpher(demorpher_type)
        self.encoder = self.load_encoder()
        self.decoder, self.mean_latent = self.load_decoder()
        self.mean_image = (
            F.interpolate(
                self.decoder([self.mean_latent.unsqueeze(0)], input_is_latent=True, return_latents=False)[0],
                size=(256, 256),
                mode="bilinear",
                align_corners=True,
            )
            .clamp(-1, 1)
            .detach()
        )

    def load_encoder(self):
        encoder = ReStyleID().to(self.device)
        load_checkpoint(DefaultPaths.restyle_id_weights, encoder, device=self.device)

        encoder.eval()
        return encoder

    def load_demorpher(self, type):
        assert type in ["traditional", "stylegan2"]  # Demorpher type based on morphs used during training
        if type == "traditional":
            model_name = "demorpher_traditional"
        else:
            model_name = "demorpher_stylegan2"
        demorpher = ImageDemorpher().to(self.device)
        demorpher.add_dropouts()
        load_checkpoint(
            (
                DefaultPaths.styledemorpher_stylegan2_weights
                if model_name == "demorpher_stylegan2"
                else DefaultPaths.styledemorpher_traditional_weights
            ),
            demorpher,
            device=self.device,
        )

        demorpher.eval()
        return demorpher

    def load_decoder(self):
        decoder = Generator(size=1024, style_dim=512, n_mlp=8).to(self.device)
        decoder_checkpoint = torch.load(DefaultPaths.stylegan_weights, map_location="cpu")
        decoder.load_state_dict(decoder_checkpoint["g_ema"])
        decoder.eval()
        mean_face = decoder_checkpoint["latent_avg"].detach().to(self.device)
        return decoder, mean_face

    def encoder_forward(self, image):
        for iter in range(5):
            if iter == 0:
                wp_i = self.mean_latent.unsqueeze(0).repeat(image.shape[0], 1, 1)
                x_i = self.mean_image.repeat(image.shape[0], 1, 1, 1)

            delta_w = self.encoder(image, x_i.clone().detach())
            wp_i = wp_i.clone().detach() + delta_w

            x_i, _ = self.decoder([wp_i], input_is_latent=True, return_latents=False)
            x_i = F.interpolate(x_i, size=(image.size(2), image.size(3)), mode="bilinear", align_corners=True).clamp(
                -1, 1
            )

        return wp_i

    @torch.inference_mode()  # always run in inference mode for evaluation
    def forward(self, doc, ref, return_latents=False):
        doc_w = self.encoder_forward(doc)

        deltas = self.demorpher(doc, ref)
        demorph_w = doc_w + deltas
        demorph_img = self.decoder([demorph_w], input_is_latent=True, return_latents=False, randomize_noise=False)[
            0
        ].clamp(-1, 1)

        if return_latents:
            return demorph_img, demorph_w
        return demorph_img
