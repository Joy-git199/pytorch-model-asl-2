from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from src.models.mlp_classifier import LandmarkMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a hand sign image.")
    parser.add_argument("--image-path", type=str, required=True, help="Path to input image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/best_model.pt",
        help="Path to model checkpoint saved by training.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Top-K predictions to print.")
    return parser.parse_args()


def extract_landmarks(image_path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_hands = mp.solutions.hands

    # static_image_mode=True is suitable for independent image inference.
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands:
        result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        raise RuntimeError("No hand landmarks detected in this image.")

    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in result.multi_hand_landmarks[0].landmark],
        dtype=np.float32,
    )
    return coords


def load_model_and_labels(checkpoint_path: str | Path, device: torch.device) -> tuple[LandmarkMLP, list[str]]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    class_to_idx = ckpt.get("class_to_idx")
    if not class_to_idx:
        raise ValueError("Checkpoint does not contain class_to_idx mapping.")

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    labels = [idx_to_class[i] for i in range(len(idx_to_class))]

    model = LandmarkMLP(input_dim=63, num_classes=len(labels))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, labels


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, labels = load_model_and_labels(args.checkpoint, device)
    landmarks = extract_landmarks(args.image_path)
    x = torch.from_numpy(landmarks.reshape(1, -1)).float().to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top_k = max(1, min(args.top_k, len(labels)))
    confs, indices = torch.topk(probs, k=top_k)

    print(f"Image: {args.image_path}")
    print(f"Checkpoint: {args.checkpoint}")
    print("Top predictions:")
    for rank, (idx, conf) in enumerate(zip(indices.tolist(), confs.tolist()), start=1):
        print(f"{rank}. {labels[idx]}  ({conf:.4f})")


if __name__ == "__main__":
    main()
