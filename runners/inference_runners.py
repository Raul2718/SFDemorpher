"""
This script provides inference capabilities for differential morph detection and face demorphing.
It supports both single-pair inference and batched inference modes.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import face_alignment
import dlib
import json
import traceback
from utils.run_birefnet import load_model as load_birefnet, run_batch_inference as birefnet_run_batch_inference
from utils.model_loader import load_sfdemorpher
from utils.common_utils import setup_seed
from utils.crop_faces import FaceCropper
from utils.align_images import landmarks_consistent, image_align
from configs.paths import DefaultPaths
from models.face_recognition.adaface.model import AdaFace
from models.demorphers.styledemorpher.styledemorpher import StyleDemorpher

FRS_THRESH = json.loads(Path(DefaultPaths.frs_thresholds).read_text())["0.0001"]["adaface"]


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="SFDemorpher - Differential Morph Detection and Demorphing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            # Single pair mode
            python runners/inference_runners.py -s suspected.jpg -t trusted.jpg -d output/ --device cuda:0

            # Batch mode with pairs file
            python runners/inference_runners.py --pairs-file pairs.txt -d output/ --batch-size 8 --device cuda:0

            Pairs file format (one pair per line):
            /path/to/suspected1.jpg,/path/to/trusted1.jpg
            /path/to/suspected2.jpg /path/to/trusted2.jpg
            /path/to/suspected3.jpg,  /path/to/trusted3.jpg  # spaces after comma are ok
            """,
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--pairs-file", type=str, help="Path to text file containing image pairs (batch mode)")
    mode_group.add_argument("--suspected", "-s", type=str, help="Path to suspected document image (single mode)")
    parser.add_argument("--trusted", "-t", type=str, help="Path to trusted reference image (required for single mode)")
    parser.add_argument(
        "--dest", "-d", type=str, required=True, help="Destination directory for output images and scores"
    )
    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
        help="If set, disables BiRefNet background removal and FFHQ alignment.",
    )
    parser.add_argument(
        "--similarity-score",
        action="store_true",
        help="Use raw cosine similarity scores instead of score mapping to (0 = Bona Fide, 1 = Morph)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (e.g., 'cuda:0', 'cpu'). Default: cuda:0 if available",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size for DataLoader (batch mode only). Default: 8"
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Number of DataLoader workers (batch mode only). Default: 4"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to SFDemorpher checkpoint. Default: uses DefaultPaths.sfdemorpher_weights",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sfdemorpher",
        choices=["sfdemorpher", "styledemorpher_stylegan2", "styledemorpher_traditional"],
        help="Demorphing model to use. Default: sfdemorpher",
    )

    return parser.parse_args()


class PadToSquareResize:
    """Resize an image to fit within a square canvas while maintaining aspect ratio.

    Args:
        target_size: The target dimension for the square canvas (pixels).
        fill_color: RGB tuple for the padding color (default: gray).
    """

    def __init__(self, target_size: int, fill_color: Tuple[int, int, int] = (127, 127, 127)):
        self.target_size = target_size
        self.fill_color = fill_color

    def __call__(self, pil_img: Image.Image) -> Image.Image:
        w, h = pil_img.size
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)

        img_resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # Center the resized image on a square canvas
        final_img = Image.new("RGB", (self.target_size, self.target_size), self.fill_color)
        pad_left = (self.target_size - new_w) // 2
        pad_top = (self.target_size - new_h) // 2
        final_img.paste(img_resized, (pad_left, pad_top))

        return final_img


class DemorphingPreprocessor:
    """Preprocesses images for demorphing using background removal and face alignment.

    This class handles:
    1. Background removal using BiRefNet
    2. Face landmark detection using FaceAlignment and dlib
    3. Face alignment using detected landmarks

    Args:
        device: Torch device for computation.
        background_rgb: RGB values for background replacement after removal.
        verify_tol: Tolerance for verifying landmark consistency between detectors.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        background_rgb: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        verify_tol: float = 0.05,
    ):
        self.device = device
        self.background_rgb = background_rgb
        self.verify_tol = verify_tol

        print("Loading BiRefNet...")
        self.birefnet = load_birefnet(torch.device(self.device))

        print("Loading FaceAlignment...")
        self.fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, device=device, face_detector="sfd", flip_input=False
        )

        print("Loading dlib...")
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(DefaultPaths.dlib_shape_predictor)

        # Transform to convert aligned PIL image to normalized tensor [-1, 1]
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    @torch.inference_mode()
    def process_batch(self, batch_tensor: torch.Tensor, orig_sizes: List[Tuple[int, int]]) -> torch.Tensor:
        """Process a batch of images through the preprocessing pipeline.

        Args:
            batch_tensor: Batch of images as tensor in range [-1, 1].
            orig_sizes: Original (width, height) of each image before padding.

        Returns:
            Preprocessed batch with background removed and faces aligned.
        """
        batch_tensor = batch_tensor.to(self.device)

        # Background removal
        bg_removed_tensor = birefnet_run_batch_inference(self.birefnet, batch_tensor, self.background_rgb)

        # Prepare input for face alignment (convert to [0, 255] range)
        fa_input = ((bg_removed_tensor + 1.0) * 127.5).clamp(0, 255)
        landmarks_list = self.fa.get_landmarks_from_batch(fa_input)

        aligned_tensors = []
        for i in range(batch_tensor.size(0)):
            img_np = fa_input[i].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            orig_w, orig_h = orig_sizes[i]

            # Compute the reverse transform from 1024x1024 back to original coordinates
            target_size = 1024
            scale = target_size / max(orig_w, orig_h)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            pad_left = (target_size - new_w) // 2
            pad_top = (target_size - new_h) // 2

            # Get landmarks from FaceAlignment
            lm_fa_in = landmarks_list[i]
            fa_ok = isinstance(lm_fa_in, np.ndarray) and lm_fa_in.size >= (68 * 2)

            # Get landmarks from dlib
            lm_dlib = None
            rects = self.detector(img_np, 1)
            if len(rects) > 0:
                shape = self.predictor(img_np, rects[0])
                lm_dlib = np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)

            # Select landmarks
            chosen_input_coords = None
            if fa_ok:
                if lm_dlib is None:
                    chosen_input_coords = lm_fa_in[:68].astype(np.float32)
                else:
                    # Transform landmarks back to original image coordinates
                    lm_dlib_orig = (lm_dlib - np.array([pad_left, pad_top])) / scale
                    lm_fa_orig = (lm_fa_in[:68] - np.array([pad_left, pad_top])) / scale

                    if landmarks_consistent(lm_dlib_orig, lm_fa_orig, orig_w, orig_h, tol=self.verify_tol):
                        # Use dlib landmarks (in 1024x1024 space) for alignment
                        chosen_input_coords = lm_dlib
                    else:
                        print(f"Landmark inconsistency for item {i}, using FaceAlignment...")
                        chosen_input_coords = lm_fa_in[:68].astype(np.float32)

            # Align image using selected landmarks
            if isinstance(chosen_input_coords, np.ndarray) and chosen_input_coords.size >= (68 * 2):
                try:
                    aligned_pil = image_align(
                        src_file=None, dst_file=None, face_landmarks=chosen_input_coords, pil_img=img_pil
                    )
                    aligned_tensor = self.to_tensor(aligned_pil).to(self.device)
                except Exception as e:
                    print(f"Alignment failed for item {i} ({e}), using unaligned image.")
                    aligned_tensor = bg_removed_tensor[i]
            else:
                print(f"No valid landmarks for item {i}, using unaligned image.")
                aligned_tensor = bg_removed_tensor[i]

            aligned_tensors.append(aligned_tensor)

        return torch.stack(aligned_tensors, dim=0)


@dataclass
class DemorphResult:
    """Stores the result of a demorphing operation.

    Attributes:
        is_success: Whether the demorphing operation completed successfully.
        is_suspected_image_morphed: Boolean indicating if the suspected image is a morph.
        suspected_image_morphed_score: Score based on '--similarity-score' argument.
        demorphed_image: The demorphed image as numpy array, if successful.
        error_message: Error description if the operation failed.
    """

    is_success: bool
    is_suspected_image_morphed: bool
    suspected_image_morphed_score: float
    demorphed_image: Optional[np.ndarray] = None
    error_message: Optional[str] = None


@dataclass
class ImagePair:
    """Represents a pair of images for demorphing analysis.

    Attributes:
        suspected_path: Path to the suspected document image.
        trusted_path: Path to the trusted reference image.
        pair_index: Index of this pair in batch processing (line number from file).
        is_valid: Whether both images exist and pair can be processed.
        error_message: Error description if the pair is invalid.
    """

    suspected_path: str
    trusted_path: str
    pair_index: int = 0
    is_valid: bool = True
    error_message: str = ""


class DemorphingPairDataset(Dataset):
    """Dataset for batched demorphing inference.

    Reads image pairs from a text file. Each line should contain two paths:
    - suspected_image_path and trusted_image_path (separated by comma or space)

    The first image is the suspected document, the second is the trusted reference.

    Args:
        pairs_file: Path to text file containing image pairs.
    """

    def __init__(self, pairs_file: str):
        self.pairs_file = Path(pairs_file)

        if not self.pairs_file.exists():
            raise FileNotFoundError(f"Pairs file not found: {self.pairs_file}")

        self.pairs: List[ImagePair] = []
        self._load_pairs()

        # Preprocessing transform
        self.transform = transforms.Compose(
            [
                PadToSquareResize(1024),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def _load_pairs(self):
        """Load image pairs from the text file."""
        valid_count = 0
        with open(self.pairs_file, "r") as f:
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                # Parse line: support both comma and space separators
                if "," in line:
                    parts = line.split(",")
                else:
                    parts = line.split()

                if len(parts) < 2:
                    print(f"Warning: Skipping invalid line {idx}: {line}")
                    continue

                suspected = parts[0].strip()
                trusted = parts[1].strip()

                # Validate paths exist
                error_msg = ""
                is_valid = True
                if not os.path.exists(suspected):
                    error_msg = f"Suspected image not found: {suspected}"
                    is_valid = False
                elif not os.path.exists(trusted):
                    error_msg = f"Trusted image not found: {trusted}"
                    is_valid = False

                if is_valid:
                    valid_count += 1

                self.pairs.append(
                    ImagePair(
                        suspected_path=suspected,
                        trusted_path=trusted,
                        pair_index=idx,
                        is_valid=is_valid,
                        error_message=error_msg,
                    )
                )

        print(f"Loaded {valid_count} valid image pairs from {self.pairs_file} ({len(self.pairs)} total pairs)")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, str, str, int, Tuple[int, int], Tuple[int, int], bool, str]:
        """Get a single image pair with metadata.

        Returns:
            Tuple of (suspected_tensor, trusted_tensor, suspected_path, trusted_path,
                     pair_index, suspected_orig_size, trusted_orig_size, is_valid, error_message)
        """
        pair = self.pairs[idx]

        if not pair.is_valid:
            # Return dummy tensors for invalid pairs
            dummy_tensor = torch.zeros((3, 1024, 1024))
            return (
                dummy_tensor,
                dummy_tensor,
                pair.suspected_path,
                pair.trusted_path,
                pair.pair_index,
                (0, 0),
                (0, 0),
                pair.is_valid,
                pair.error_message,
            )

        suspected_img = Image.open(pair.suspected_path).convert("RGB")
        trusted_img = Image.open(pair.trusted_path).convert("RGB")

        suspected_orig_size = suspected_img.size
        trusted_orig_size = trusted_img.size

        suspected_tensor = self.transform(suspected_img)
        trusted_tensor = self.transform(trusted_img)

        return (
            suspected_tensor,
            trusted_tensor,
            pair.suspected_path,
            pair.trusted_path,
            pair.pair_index,
            suspected_orig_size,
            trusted_orig_size,
            pair.is_valid,
            pair.error_message,
        )


class DemorphingModels:
    """Manages all models required for demorphing.

    This class loads and manages:
    - SFDemorpher: The main demorphing model
    - AdaFace: Face recognition model for similarity computation
    - FaceCropper: Face cropping utility for FRS input
    - DemorphingPreprocessor: Optional preprocessing pipeline

    Args:
        device: Torch device for computation.
        checkpoint_path: Path to SFDemorpher checkpoint.
        no_preprocessing: If True, skip background removal and alignment.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        checkpoint_path: Optional[str] = None,
        no_preprocessing: bool = False,
        model: str = "sfdemorpher",
    ):
        self.device = device
        self.checkpoint_path = checkpoint_path or DefaultPaths.sfdemorpher_weights
        self.preprocess = not no_preprocessing
        self.model = model

        self.sfdemorpher = None
        self.frs = None
        self.face_cropper = None
        self.preprocessor = None

    def load_all(self):
        """Load all required models."""
        print("Loading models...")

        if self.preprocess:
            self.preprocessor = DemorphingPreprocessor(device=self.device)
            print(f"  - Image preprocessor loaded on {self.device}")

        if self.model == "sfdemorpher":
            self.sfdemorpher = load_sfdemorpher(self.device, self.checkpoint_path)
        else:
            self.sfdemorpher = StyleDemorpher(self.device, demorpher_type=self.model.split("_")[1])
        self.sfdemorpher.eval()
        print(f"  - {self.model} loaded on {self.device}")

        self.frs = AdaFace(device=self.device)
        print(f"  - AdaFace loaded on {self.device}")

        self.face_cropper = FaceCropper(device=self.device, crop_type="mtcnn_aligned_crop")
        print(f"  - FaceCropper loaded on {self.device}")

        print("All models loaded successfully!")


def map_score(score: float) -> float:
    """Map face recognition similarity score to morph detection score.

    The mapping transforms similarity scores such that:
    - Low similarity (different identities) -> low score (~0)
    - High similarity (same identity) -> high score (~1)

    The mapping uses three segments:
    1. [-1.0, -0.3]: Non-linear curve from 0 to 0.05
    2. [-0.3, threshold]: Linear from 0.05 to 0.5
    3. [threshold, 1.0]: Linear from 0.5 to 1.0

    Args:
        score: Raw cosine similarity score in [-1, 1].

    Returns:
        Mapped score in [0, 1] where higher indicates more likely a morph.
    """
    score = max(-1.0, min(1.0, score))

    if score < -0.3:
        # Non-linear segment: slow climb from 0 to 0.05
        mapped_score = 0.05 * (((score + 1.0) / 0.7) ** 2)
    elif score < FRS_THRESH:
        # Linear segment: 0.05 to 0.5
        mapped_score = 0.05 + (0.45 * ((score + 0.3) / (FRS_THRESH + 0.3)))
    else:
        # Linear segment: 0.5 to 1.0
        mapped_score = 0.5 + (0.5 * ((score - FRS_THRESH) / (1.0 - FRS_THRESH)))

    return 1 - mapped_score


@torch.inference_mode()
def demorph_pair_core(
    suspected_tensor: torch.Tensor,
    trusted_tensor: torch.Tensor,
    models: DemorphingModels,
    return_demorphed_image: bool = True,
    suspected_orig_sizes: List[Tuple[int, int]] = None,
    trusted_orig_sizes: List[Tuple[int, int]] = None,
    store_similarity: bool = False,
) -> List[DemorphResult]:
    """Process a batch of image pairs through the demorphing pipeline.

    Args:
        suspected_tensor: Batch of suspected images in [-1, 1] range.
        trusted_tensor: Batch of trusted images in [-1, 1] range.
        models: Loaded DemorphingModels instance.
        return_demorphed_image: If True, include demorphed image in results.
        suspected_orig_sizes: Original sizes of suspected images.
        trusted_orig_sizes: Original sizes of trusted images.
        store_similarity: If True, use raw similarity scores instead of mapped scores.

    Returns:
        List of DemorphResult objects, one per input pair.
    """
    try:
        # Preprocessing
        if models.preprocess:
            suspected_tensor = models.preprocessor.process_batch(suspected_tensor, suspected_orig_sizes)
            trusted_tensor = models.preprocessor.process_batch(trusted_tensor, trusted_orig_sizes)

        # Resize to SFDemorpher input size
        suspected_tensor = F.interpolate(
            suspected_tensor,
            size=(256, 256),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        trusted_tensor = F.interpolate(
            trusted_tensor,
            size=(256, 256),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )

        # SFDemorpher inference
        demorphed_tensor = models.sfdemorpher(suspected_tensor, trusted_tensor)
        demorphed_tensor = demorphed_tensor.clamp(-1, 1)

        # Face recognition similarity
        demorphed_emb = models.frs(models.face_cropper.crop(demorphed_tensor))
        trusted_emb = models.frs(models.face_cropper.crop(trusted_tensor))
        similarity_scores = F.cosine_similarity(demorphed_emb, trusted_emb, dim=1).cpu().numpy()

        # Compile results
        results = []
        for i in range(len(similarity_scores)):
            score = similarity_scores[i]
            is_morphed = score < FRS_THRESH
            if not store_similarity:
                score = map_score(score)
            score = round(score, 6)

            demorphed_image_np = None
            if return_demorphed_image:
                img_t = (demorphed_tensor[i].cpu().clamp(-1, 1) + 1) / 2
                demorphed_pil = transforms.ToPILImage()(img_t)
                demorphed_image_np = np.array(demorphed_pil)

            results.append(
                DemorphResult(
                    is_success=True,
                    is_suspected_image_morphed=bool(is_morphed),
                    suspected_image_morphed_score=score,
                    demorphed_image=demorphed_image_np,
                )
            )

        return results

    except Exception as e:

        traceback.print_exc()
        # Return failed results for all items in batch
        return [
            DemorphResult(
                is_success=False,
                is_suspected_image_morphed=False,
                suspected_image_morphed_score=-1.0,
                error_message=str(e),
            )
        ] * suspected_tensor.size(0)


def _format_pair_name(suspected_path: str, trusted_path: str) -> str:
    """Generate a readable filename from two image paths.

    Args:
        suspected_path: Path to suspected image.
        trusted_path: Path to trusted image.

    Returns:
        Formatted string for use in output filenames.
    """
    suspected_name = Path(suspected_path).stem
    trusted_name = Path(trusted_path).stem
    return f"demorphed_{suspected_name}_by_{trusted_name}"


def save_result(
    result: DemorphResult, output_dir: Path, pair_name: str, pair_index: Optional[int] = None
) -> Tuple[Path, Path]:
    """Save demorphing result.

    Args:
        result: DemorphResult containing the output data.
        output_dir: Base output directory.
        pair_name: Base name for output files (without extension).
        pair_index: Optional index for creating pair_N subdirectories.

    Returns:
        Tuple of (image_path, score_file_path).
    """
    if pair_index is not None:
        output_dir = output_dir / f"pair_{pair_index}"

    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = output_dir / f"{pair_name}.jpg"
    score_path = output_dir / f"{pair_name}_report.txt"

    # Save demorphed image
    if result.demorphed_image is not None:
        img_pil = Image.fromarray(result.demorphed_image)
        img_pil.save(image_path, "JPEG", quality=95)

    # Save score report
    with open(score_path, "w") as f:
        f.write("SFDemorpher Results\n")
        f.write("=" * 40 + "\n\n")

        status = "MORPH DETECTED" if result.is_suspected_image_morphed else "BONA FIDE"
        f.write(f"Result: {status if result.is_success else 'Failed'}\n")
        f.write(f"Score: {result.suspected_image_morphed_score:.6f}\n")
        f.write(f"Processing Status: {'Success' if result.is_success else 'Failed'}\n")

        if result.error_message:
            f.write(f"Error: {result.error_message}\n")

    return image_path, score_path


def run_single_inference(
    suspected_path: str,
    trusted_path: str,
    dest_dir: str,
    models: DemorphingModels = None,
    device: str = "cuda:0",
    store_similarity: bool = False,
) -> DemorphResult:
    """Run inference on a single image pair.

    Args:
        suspected_path: Path to suspected morph image.
        trusted_path: Path to trusted reference image.
        dest_dir: Destination directory for output.
        models: Loaded DemorphingModels instance.
        device: Torch device for computation.
        store_similarity: If True, use raw similarity scores.

    Returns:
        DemorphResult for the processed pair.
    """
    print(f"\nProcessing pair:")
    print(f"  Suspected: {suspected_path}")
    print(f"  Trusted: {trusted_path}")

    if not os.path.exists(suspected_path):
        raise FileNotFoundError(f"The suspected document image path does not exist: '{suspected_path}'")

    if not os.path.exists(trusted_path):
        raise FileNotFoundError(f"The trusted reference image path does not exist: '{trusted_path}'")

    suspected_pil = Image.open(suspected_path).convert("RGB")
    trusted_pil = Image.open(trusted_path).convert("RGB")

    transform = transforms.Compose(
        [
            PadToSquareResize(1024),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    suspected_tensor = transform(suspected_pil).unsqueeze(0).to(device)
    trusted_tensor = transform(trusted_pil).unsqueeze(0).to(device)

    suspected_orig_size = suspected_pil.size
    trusted_orig_size = trusted_pil.size

    results = demorph_pair_core(
        suspected_tensor=suspected_tensor,
        trusted_tensor=trusted_tensor,
        models=models,
        return_demorphed_image=True,
        suspected_orig_sizes=[suspected_orig_size],
        trusted_orig_sizes=[trusted_orig_size],
        store_similarity=store_similarity,
    )

    result = results[0]
    pair_name = _format_pair_name(suspected_path, trusted_path)

    output_dir = Path(dest_dir)
    image_path, score_path = save_result(result, output_dir, pair_name)

    print(f"\nResults saved:")
    print(f"  Image: {image_path}")
    print(f"  Report: {score_path}")
    print(f"  Score: {result.suspected_image_morphed_score:.4f}")

    return result


def run_batch_inference(
    pairs_file: str,
    dest_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    models: DemorphingModels = None,
    device: str = "cuda:0",
    store_similarity: bool = False,
) -> List[DemorphResult]:
    """Run inference on multiple image pairs from a file.

    Args:
        pairs_file: Path to file containing image pair paths.
        dest_dir: Destination directory for outputs.
        batch_size: Number of pairs to process per batch.
        num_workers: Number of DataLoader worker processes.
        models: Loaded DemorphingModels instance.
        device: Torch device for computation.
        store_similarity: If True, use raw similarity scores.

    Returns:
        List of DemorphResult objects for all processed pairs.
    """
    dataset = DemorphingPairDataset(pairs_file)
    if len(dataset) == 0:
        return []

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=lambda items: {
            "suspected": torch.stack([item[0] for item in items]),
            "trusted": torch.stack([item[1] for item in items]),
            "suspected_paths": [item[2] for item in items],
            "trusted_paths": [item[3] for item in items],
            "pair_indices": [item[4] for item in items],
            "suspected_orig_sizes": [item[5] for item in items],
            "trusted_orig_sizes": [item[6] for item in items],
            "is_valid": [item[7] for item in items],
            "error_messages": [item[8] for item in items],
        },
    )

    all_results = []
    output_dir = Path(dest_dir)

    for batch in tqdm(dataloader, desc="Processing pairs"):
        # Handle invalid pairs by creating error folders for them
        for i, (is_valid, error_msg) in enumerate(zip(batch["is_valid"], batch["error_messages"])):
            if not is_valid:
                # Create folder with error information for invalid pairs
                pair_name = _format_pair_name(batch["suspected_paths"][i], batch["trusted_paths"][i])
                error_result = DemorphResult(
                    is_success=False,
                    is_suspected_image_morphed=False,
                    suspected_image_morphed_score=-1.0,
                    error_message=error_msg,
                )
                save_result(error_result, output_dir, pair_name, batch["pair_indices"][i])
                all_results.append(error_result)

        # Process valid pairs through the model
        valid_indices = [i for i, v in enumerate(batch["is_valid"]) if v]
        if valid_indices:
            batch_valid = {
                "suspected": batch["suspected"][valid_indices].to(device),
                "trusted": batch["trusted"][valid_indices].to(device),
                "suspected_orig_sizes": [batch["suspected_orig_sizes"][i] for i in valid_indices],
                "trusted_orig_sizes": [batch["trusted_orig_sizes"][i] for i in valid_indices],
            }
            batch_results = demorph_pair_core(
                suspected_tensor=batch_valid["suspected"],
                trusted_tensor=batch_valid["trusted"],
                models=models,
                return_demorphed_image=True,
                suspected_orig_sizes=batch_valid["suspected_orig_sizes"],
                trusted_orig_sizes=batch_valid["trusted_orig_sizes"],
                store_similarity=store_similarity,
            )

            for result_idx, i in enumerate(valid_indices):
                pair_name = _format_pair_name(batch["suspected_paths"][i], batch["trusted_paths"][i])
                save_result(batch_results[result_idx], output_dir, pair_name, batch["pair_indices"][i])
                all_results.append(batch_results[result_idx])

    return all_results


def main():
    args = parse_args()

    # Validate single mode inputs
    if args.suspected and not args.trusted:
        print("Error: --trusted (-t) is required when using --suspected (-s)")
        sys.exit(1)

    # Setup device
    if "cuda" in args.device:
        if args.device == "cuda":
            args.device = "cuda:0"
        torch.cuda.set_device(args.device)

    device = args.device
    print(f"Using device: {device}")

    # Initialize and load models
    models = DemorphingModels(
        device=device, checkpoint_path=args.checkpoint, no_preprocessing=args.no_preprocessing, model=args.model
    )
    models.load_all()

    # Run inference based on mode
    if args.pairs_file:
        results = run_batch_inference(
            pairs_file=args.pairs_file,
            dest_dir=args.dest,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            models=models,
            device=device,
            store_similarity=args.similarity_score,
        )
    else:
        result = run_single_inference(
            suspected_path=args.suspected,
            trusted_path=args.trusted,
            dest_dir=args.dest,
            models=models,
            device=device,
            store_similarity=args.similarity_score,
        )
        results = [result]

    # Print summary
    if results:
        successful = sum(1 for r in results if r.is_success)
        failed = len(results) - successful
        print(f"\n{'='*50}")
        print("SUMMARY")
        print(f"{'='*50}")
        print(f"Total pairs processed: {len(results)}")
        print(f"Successful: {successful}")
        if failed > 0:
            print(f"Failed: {failed} (check pair folders for error details)")


if __name__ == "__main__":
    setup_seed(42)
    main()
