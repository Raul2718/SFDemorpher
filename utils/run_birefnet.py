import argparse
import sys
import shutil
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageColor
from tqdm import tqdm
from configs.paths import DefaultPaths
from tools.BiRefNet.models.birefnet import BiRefNet
from tools.BiRefNet.utils import check_state_dict


def parse_args():
    parser = argparse.ArgumentParser(description="Batch background removal with BiRefNet (recursive, tqdm, batched).")
    parser.add_argument("--src", type=Path, help="Source directory (scanned recursively).")
    parser.add_argument("--dst", type=Path, help="Destination directory (structure preserved).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for inference.")
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=(1024, 1024),
        metavar=("WIDTH", "HEIGHT"),
        help="Resize before model (W H).",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for I/O/decoding.")
    parser.add_argument("--pin-memory", action="store_true", help="Enable pin_memory for DataLoader.")
    parser.add_argument(
        "--background",
        type=str,
        default="#808080",
        help="Background color. Accepts hex like #RRGGBB or named colors.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality when saving.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use.",
    )
    return parser.parse_args()


def parse_hex_color_to_rgb(color, default=(128, 128, 128)):
    """
    Accepts inputs such as "#808080", "gray", "rgb(128,128,128)", etc.
    Returns RGB tuple safely.
    """
    try:
        rgb = ImageColor.getrgb(color)
        return rgb[:3]  # Force RGB
    except Exception:
        pass
    return default


class ImageFolderDataset(Dataset):
    def __init__(self, image_paths, image_size=(1024, 1024)):
        self.image_paths = image_paths
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        p = self.image_paths[idx]
        with Image.open(p) as im:
            im = im.convert("RGB")
            orig_size = im.size
            tensor = self.transform(im)
        return tensor, orig_size, str(p)


def load_model(device):
    birefnet = BiRefNet(bb_pretrained=False)
    state_dict = torch.load(DefaultPaths.birefnet_weights, map_location="cpu")
    state_dict = check_state_dict(state_dict)
    birefnet.load_state_dict(state_dict)
    torch.set_float32_matmul_precision(["high", "highest"][0])
    birefnet.to(device)
    birefnet.eval()
    if device.type == "cuda":
        birefnet.half()
    return birefnet


@torch.inference_mode()
def run_batch_inference(model, batch, background_rgb=(0.0, 0.0, 0.0)):
    """
    Inputs:
      batch: (N, 3, H, W) tensor in range [-1, 1]
      background_rgb: Tuple (r,g,b) in range [0, 1]

    Returns:
      (N, 3, H, W) tensor in range [-1, 1] with background replaced
    """
    device = batch.device

    # Convert input [-1, 1] -> [0, 1]
    batch_01 = (batch + 1.0) * 0.5

    # Prepare ImageNet normalization constants
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Create model input: [0, 1] -> ImageNet Normalized
    model_input = (batch_01 - mean) / std

    model_dtype = next(model.parameters()).dtype
    if model_input.dtype != model_dtype:
        model_input = model_input.to(model_dtype)

    masks = model(model_input)[-1]
    masks = torch.sigmoid(masks)

    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    if masks.shape[-2:] != batch.shape[-2:]:
        masks = torch.nn.functional.interpolate(masks, size=batch.shape[-2:], mode="bilinear", align_corners=False)

    bg_tensor = torch.tensor(background_rgb, device=device, dtype=batch_01.dtype).view(1, 3, 1, 1)

    composited_01 = batch_01 * masks + bg_tensor * (1.0 - masks)

    # Convert result [0, 1] -> [-1, 1]
    output_batch = (composited_01 * 2.0) - 1.0

    return output_batch


@torch.inference_mode()
def run_inference_and_save(
    model,
    batch,
    meta,
    device,
    dest_dir,
    base_dir,
    background_rgb,
    jpeg_quality,
):
    """
    model: BiRefNet
    batch: (N, 3, H, W) normalized tensor
    meta: list of (orig_size (w,h), src_path_str)
    """
    if device.type == "cuda":
        batch = batch.half().to(device, non_blocking=True)
    else:
        batch = batch.to(device, non_blocking=True)

    # Forward
    preds = model(batch)[-1].sigmoid().float().cpu()
    if preds.ndim == 4 and preds.shape[1] == 1:
        preds = preds[:, 0, :, :]

    for i in range(preds.shape[0]):
        (orig_w, orig_h), src = meta[i]
        src_path = Path(src)
        rel_path = src_path.relative_to(base_dir)

        out_path = dest_dir / rel_path.with_suffix(".jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert mask tensor => PIL (Grayscale 'L'), then resize
        mask_np = preds[i].numpy()
        mask_img = Image.fromarray((mask_np * 255).astype("uint8"), mode="L")
        mask_img = mask_img.resize((orig_w, orig_h), resample=Image.BILINEAR)

        # Re-open original image as RGB
        with Image.open(src_path) as im_orig:
            im_rgb = im_orig.convert("RGB")

        # Create solid RGB background and paste original image using the mask
        composite = Image.new("RGB", (orig_w, orig_h), background_rgb)
        composite.paste(im_rgb, mask=mask_img)

        # Save
        composite.save(out_path, "JPEG", quality=jpeg_quality)


def copy_non_images(non_image_paths, base_dir, dest_dir):
    for p in tqdm(non_image_paths, desc="Copying non-image files", unit="file"):
        rel = p.relative_to(base_dir)
        out_p = dest_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out_p)


def collect_paths(src_dir):
    image_paths = []
    non_image_paths = []
    for p in src_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            image_paths.append(p)
        else:
            non_image_paths.append(p)
    return image_paths, non_image_paths


def main():
    args = parse_args()

    src_dir = args.src
    dst_dir = args.dst
    if not src_dir.exists() or not src_dir.is_dir():
        print(f"Source directory not found: {src_dir}", file=sys.stderr)
        sys.exit(1)
    dst_dir.mkdir(parents=True, exist_ok=True)

    image_paths, non_image_paths = collect_paths(src_dir)

    print(f"Found {len(image_paths)} image(s) and {len(non_image_paths)} non-image file(s).")

    # Copy non-image files first (preserving tree)
    if non_image_paths:
        copy_non_images(non_image_paths, base_dir=src_dir, dest_dir=dst_dir)

    if not image_paths:
        print("No images to process.")
        return

    dataset = ImageFolderDataset(image_paths=image_paths, image_size=tuple(args.image_size))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
        collate_fn=lambda items: (
            torch.stack([it[0] for it in items], dim=0),
            [it[1] for it in items],
            [it[2] for it in items],
        ),
    )

    device = torch.device(args.device)
    model = load_model(device)

    background_rgb = parse_hex_color_to_rgb(args.background)

    pbar = tqdm(loader, desc="Processing images", unit="batch")
    for batch_t, orig_sizes, src_paths in pbar:
        meta = list(zip(orig_sizes, src_paths))
        run_inference_and_save(
            model=model,
            batch=batch_t,
            meta=meta,
            device=device,
            dest_dir=dst_dir,
            base_dir=src_dir,
            background_rgb=background_rgb,
            jpeg_quality=args.jpeg_quality,
        )

    print("Done.")


if __name__ == "__main__":
    main()
