from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch.utils.data import Dataset


class LandmarkAugmenter:
    """
    On-the-fly augmentation for hand landmarks shaped (21, 3).

    Why this works:
    - Gaussian noise simulates imperfect landmark tracking jitter.
    - Wrist-centered rotation simulates different camera/wrist angles.
    - Wrist-centered scaling simulates hand distance from camera.
    """

    def __init__(
        self,
        noise_std_range: tuple[float, float] = (0.003, 0.015),
        rotation_deg: float = 15.0,
        scale_range: tuple[float, float] = (0.9, 1.1),
        p_noise: float = 0.9,
        p_rotate: float = 0.9,
        p_scale: float = 0.9,
    ) -> None:
        self.noise_std_range = noise_std_range
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.p_noise = p_noise
        self.p_rotate = p_rotate
        self.p_scale = p_scale

    def __call__(self, landmarks: np.ndarray) -> np.ndarray:
        if landmarks.shape != (21, 3):
            raise ValueError(f"Expected landmarks shape (21, 3), got {landmarks.shape}")

        aug = landmarks.astype(np.float32).copy()
        wrist = aug[0].copy()  # MediaPipe hand landmark index 0 = wrist

        # Move to wrist-centered coordinates so rotation/scaling preserve wrist anchor.
        centered = aug - wrist

        if random.random() < self.p_rotate:
            angle_deg = random.uniform(-self.rotation_deg, self.rotation_deg)
            angle_rad = math.radians(angle_deg)
            c, s = math.cos(angle_rad), math.sin(angle_rad)
            rot_z = np.array(
                [
                    [c, -s, 0.0],
                    [s, c, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            centered = centered @ rot_z.T

        if random.random() < self.p_scale:
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            centered = centered * scale

        aug = centered + wrist

        if random.random() < self.p_noise:
            std = random.uniform(self.noise_std_range[0], self.noise_std_range[1])
            noise = np.random.normal(loc=0.0, scale=std, size=aug.shape).astype(np.float32)
            aug = aug + noise

        return aug


class HandLandmarkDataset(Dataset):
    """
    Loads image paths from gesture folders and returns hand landmarks (21, 3).

    MediaPipe is used instead of raw pixels to reduce dimensionality and focus the
    model on hand geometry. This typically speeds up training and improves robustness
    to background variation.
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        static_image_mode: bool = True,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.class_to_idx: dict[str, int] = {}

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        class_dirs = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_dir.name: i for i, cls_dir in enumerate(class_dirs)}

        for cls_dir in class_dirs:
            class_idx = self.class_to_idx[cls_dir.name]
            for img_path in cls_dir.rglob("*"):
                if img_path.suffix.lower() in self.VALID_EXTENSIONS:
                    self.samples.append((img_path, class_idx))

        if len(self.samples) == 0:
            raise ValueError(f"No image files found in: {self.root_dir}")

        # Per-dataset MediaPipe handle to avoid repeated graph construction.
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _extract_landmarks(self, image_path: Path) -> np.ndarray:
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            return np.zeros((21, 3), dtype=np.float32)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32
            )
            return coords

        # Fallback if no hand is detected.
        return np.zeros((21, 3), dtype=np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, label = self.samples[idx]
        landmarks = self._extract_landmarks(image_path)  # shape: (21, 3)

        # Augmentation happens here during training; each call can be different.
        if self.transform is not None:
            landmarks = self.transform(landmarks)

        # Flatten to (63,) for MLP input.
        x = torch.from_numpy(landmarks.reshape(-1)).float()
        y = torch.tensor(label, dtype=torch.long)
        return x, y

    def close(self) -> None:
        if hasattr(self, "_hands") and self._hands is not None:
            self._hands.close()
