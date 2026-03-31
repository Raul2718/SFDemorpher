import os
import numpy as np
import argparse
import scipy.ndimage
from PIL import Image
import face_alignment
from torch.utils.data import Dataset, DataLoader
import torch
from glob import glob
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import shutil
import dlib
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
from configs.paths import DefaultPaths


_local = threading.local()


def parse_args():
    parser = argparse.ArgumentParser(description="Batch-align all faces in a folder tree.")
    parser.add_argument("--src", required=True, help="source root directory")
    parser.add_argument("--dst", required=True, help="destination root directory")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_size", default=1024, type=int)
    parser.add_argument("--transform_size", default=4096, type=int)
    parser.add_argument(
        "--verify_tol",
        type=float,
        default=0.05,
        help="per-axis relative tolerance (e.g., 0.10 = 10%) for dlib vs FA agreement",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for FaceAlignment (default: cuda)",
    )
    return parser.parse_args()


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, input_size):
        self.root = root_dir
        self.exts = ("jpg", "JPG", "jpeg", "JPEG", "png", "PNG", "bmp", "BMP", "tiff", "TIFF")
        self.input_size = input_size
        self.files = []
        for ext in self.exts:
            self.files += glob(os.path.join(root_dir, "**", f"*.{ext}"), recursive=True)
        self.rel_paths = [os.path.relpath(p, root_dir) for p in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        img = Image.open(p).convert("RGB")

        orig_w, orig_h = img.size

        img = img.resize((self.input_size, self.input_size), Image.Resampling.LANCZOS)
        arr = np.array(img)
        tensor = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1)

        return tensor, self.rel_paths[idx], orig_w, orig_h


def _get_dlib_objects(predictor_path):
    if not hasattr(_local, "predictor"):
        _local.predictor = dlib.shape_predictor(predictor_path)
        _local.detector = dlib.get_frontal_face_detector()
    return _local.detector, _local.predictor


def dlib_landmarks_for_file(src_file: str, predictor_path: str):
    try:
        detector, predictor = _get_dlib_objects(predictor_path)
        img = dlib.load_rgb_image(src_file)
        dets = detector(img, 1)
        if len(dets) < 1:
            return None

        dets = sorted(dets, key=lambda det: det.width() * det.height(), reverse=True)
        shape = predictor(img, dets[0])

        t = list(shape.parts())
        a = []
        for tt in t:
            a.append([tt.x, tt.y])
        lm = np.array(a)

        if lm.shape[0] != 68:
            return None

        return lm
    except Exception:
        return None


def compute_dlib_landmarks_map(files, rel_paths, predictor_path: str, workers: int):
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rel, pts in zip(
            rel_paths,
            tqdm(
                ex.map(lambda f: dlib_landmarks_for_file(f, predictor_path), files),
                total=len(files),
                desc="Running dlib",
            ),
        ):
            results[rel] = pts
    return results


def scale_landmarks_input_to_orig(lm_in, orig_w, orig_h, input_size):
    pts = lm_in.reshape(-1, 2)[:68].astype(np.float32).copy()
    sx = float(orig_w) / float(input_size)
    sy = float(orig_h) / float(input_size)
    pts[:, 0] *= sx
    pts[:, 1] *= sy
    return pts


def scale_landmarks_orig_to_input(lm_in, orig_w, orig_h, input_size):
    pts = lm_in.reshape(-1, 2)[:68].astype(np.float32).copy()
    if orig_w == 0 or orig_h == 0:
        return None
    sx = float(input_size) / float(orig_w)
    sy = float(input_size) / float(orig_h)
    pts[:, 0] *= sx
    pts[:, 1] *= sy
    return pts


def landmarks_consistent(lm_a, lm_b, w, h, tol=0.05):
    """
    Compare landmarks.
    Returns True if |dx| <= tol*w and |dy| <= tol*h for all selected landmarks.
    lm_a, lm_b are (68,2) in original coords.
    """
    if lm_a is None or lm_b is None:
        return False
    if lm_a.shape != (68, 2) or lm_b.shape != (68, 2):
        return False

    # only use eyes + outer mouth (indices 36-41, 42-47, 48-59)
    idxs = np.concatenate([np.arange(36, 42), np.arange(42, 48), np.arange(48, 60)])
    pts_a = lm_a[idxs]
    pts_b = lm_b[idxs]

    w = max(float(w), 1.0)
    h = max(float(h), 1.0)
    dx = np.abs(pts_a[:, 0] - pts_b[:, 0]) / w
    dy = np.abs(pts_a[:, 1] - pts_b[:, 1]) / h

    consistent = (dx <= tol).all() and (dy <= tol).all()

    return consistent


def image_align(
    src_file, dst_file, face_landmarks, output_size=1024, transform_size=4096, enable_padding=True, pil_img=None
):
    # Align function from FFHQ dataset pre-processing step
    # https://github.com/NVlabs/ffhq-dataset/blob/master/download_ffhq.py

    lm = np.array(face_landmarks)
    lm_eye_left = lm[36:42, :2]  # left-clockwise
    lm_eye_right = lm[42:48, :2]  # left-clockwise
    lm_mouth_outer = lm[48:60, :2]  # left-clockwise

    # Calculate auxiliary vectors.
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_left = lm_mouth_outer[0]
    mouth_right = lm_mouth_outer[6]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # Choose oriented crop rectangle.
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    if pil_img is not None:
        # Use the provided in-memory image
        img = pil_img.copy()
    else:
        if not os.path.isfile(src_file):
            print("\nCannot find source image.")
            return
        img = Image.open(src_file).convert("RGB")

    # Shrink.
    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, Image.Resampling.LANCZOS)
        quad /= shrink
        qsize /= shrink

    # Crop.
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (
        int(np.floor(min(quad[:, 0]))),
        int(np.floor(min(quad[:, 1]))),
        int(np.ceil(max(quad[:, 0]))),
        int(np.ceil(max(quad[:, 1]))),
    )
    crop = (
        max(crop[0] - border, 0),
        max(crop[1] - border, 0),
        min(crop[2] + border, img.size[0]),
        min(crop[3] + border, img.size[1]),
    )
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]

    # Pad.
    pad = (
        int(np.floor(min(quad[:, 0]))),
        int(np.floor(min(quad[:, 1]))),
        int(np.ceil(max(quad[:, 0]))),
        int(np.ceil(max(quad[:, 1]))),
    )
    pad = (
        max(-pad[0] + border, 0),
        max(-pad[1] + border, 0),
        max(pad[2] - img.size[0] + border, 0),
        max(pad[3] - img.size[1] + border, 0),
    )
    if enable_padding and max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "reflect")
        h, w, _ = img.shape
        y, x, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(
            1.0 - np.minimum(np.float32(x) / pad[0], np.float32(w - 1 - x) / pad[2]),
            1.0 - np.minimum(np.float32(y) / pad[1], np.float32(h - 1 - y) / pad[3]),
        )
        blur = qsize * 0.02

        blur1 = (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img += blur1

        blur2 = (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img += blur2

        img = Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), "RGB")
        quad += pad[:2]

    # Transform.
    img = img.transform((transform_size, transform_size), Image.QUAD, (quad + 0.5).flatten(), Image.BILINEAR)
    if output_size < transform_size:
        img = img.resize((output_size, output_size), Image.Resampling.LANCZOS)

    # Save aligned image.
    if dst_file is not None:
        img.save(dst_file, quality=95)

    return img


def process_alignment(args):
    lm, rel, src_root, dst_root, align_args, log_file = args

    src_file = os.path.join(src_root, rel)
    dst_file = os.path.join(dst_root, rel)

    dst_file = os.path.splitext(dst_file)[0] + ".jpg"

    # Skip images for which no landmarks were detected
    if not isinstance(lm, np.ndarray) or lm.size < 2:
        msg = f"SKIPPED: {src_file} -> {dst_file}"
        print(msg)
        with open(log_file, "a") as f:
            f.write(msg + "\n")
        return

    # landmarks came from a square input_size image, scale back to original (orig_w, orig_h)
    input_size = align_args["input_size"]
    orig_w = align_args["orig_w"]
    orig_h = align_args["orig_h"]

    pts = lm.reshape(-1, 2)[:68].astype(np.float32).copy()

    sx = float(orig_w) / float(input_size)
    sy = float(orig_h) / float(input_size)
    pts[:, 0] *= sx
    pts[:, 1] *= sy

    first_face = pts  # landmarks in original pixel coordinates

    dst_dir = os.path.dirname(dst_file)
    os.makedirs(dst_dir, exist_ok=True)

    image_align(
        src_file=src_file,
        dst_file=dst_file,
        face_landmarks=first_face,
        output_size=align_args["output_size"],
        transform_size=align_args["transform_size"],
    )


def copy_non_images(non_image_paths, base_dir, dest_dir):
    for p in tqdm(non_image_paths, desc="Copying non-image files", unit="file"):
        rel = p.relative_to(base_dir)
        out_p = dest_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out_p)


def collect_paths(src_dir):
    src_dir = Path(src_dir)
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


if __name__ == "__main__":
    args = parse_args()

    os.makedirs(args.dst, exist_ok=True)

    os.makedirs("logs", exist_ok=True)
    dataset_name = os.path.basename(os.path.normpath(args.src))
    log_file = os.path.join("logs", f"align_failures_{dataset_name}.txt")
    if os.path.exists(log_file):
        os.remove(log_file)

    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=args.device,
        face_detector="sfd",
        flip_input=False,
    )

    image_paths, non_image_paths = collect_paths(args.src)

    print(f"Found {len(image_paths)} image(s) and {len(non_image_paths)} non-image file(s).")

    # Copy non-image files first
    if non_image_paths:
        copy_non_images(non_image_paths, base_dir=args.src, dest_dir=args.dst)

    dataset = ImageFolderDataset(args.src, input_size=args.output_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)

    dlib_map = {}
    print(f"Running dlib over {len(dataset.files)} images with {min(args.batch_size, 32)} threads...")
    dlib_map = compute_dlib_landmarks_map(
        dataset.files, dataset.rel_paths, DefaultPaths.dlib_shape_predictor, min(args.batch_size, 32)
    )

    print(f"Running face_alignment landmark detection...")
    all_tasks = []
    for batch in tqdm(loader):
        images, rel_paths, widths, heights = batch
        images = images.to(fa.device)

        landmarks_list = fa.get_landmarks_from_batch(images)

        for lm_fa_in, rel, w, h in zip(landmarks_list, rel_paths, widths, heights):
            w, h = int(w), int(h)

            chosen_input_coords = None

            # FA status
            fa_ok = isinstance(lm_fa_in, np.ndarray) and lm_fa_in.size >= (68 * 2)
            fa_orig = scale_landmarks_input_to_orig(lm_fa_in, w, h, args.output_size) if fa_ok else None

            # dlib status
            lm_dlib_orig = dlib_map.get(rel, None)

            if not fa_ok:
                # FA failed => skip entirely regardless of dlib
                pass
            else:
                # both succeeded => verify consistency
                if landmarks_consistent(lm_dlib_orig, fa_orig, w, h, tol=args.verify_tol):
                    # trust dlib => convert to input-size coords for process_alignment
                    chosen_input_coords = scale_landmarks_orig_to_input(lm_dlib_orig, w, h, args.output_size)
                else:
                    # too different => use FA
                    tqdm.write(f"dlib failed to extract landmarks for {rel}, falling back to Face Alignment...")
                    chosen_input_coords = lm_fa_in[:68].astype(np.float32)

            if isinstance(chosen_input_coords, np.ndarray) and chosen_input_coords.size >= (68 * 2):
                all_tasks.append(
                    (
                        chosen_input_coords,  # in input_size coords
                        rel,
                        args.src,
                        args.dst,
                        {
                            "output_size": args.output_size,
                            "transform_size": args.transform_size,
                            "input_size": args.output_size,
                            "orig_w": w,
                            "orig_h": h,
                        },
                        log_file,
                    )
                )
            else:
                # no landmarks or FA failed
                msg = f"SKIPPED: {os.path.join(args.src, rel)} -> {os.path.join(args.dst, rel)}"
                print(msg)
                with open(log_file, "a") as f:
                    f.write(msg + "\n")

    print(f"Running FFHQ alignment...")
    with ProcessPoolExecutor(max_workers=min(args.batch_size, 32)) as executor:
        list(tqdm(executor.map(process_alignment, all_tasks), total=len(all_tasks)))
