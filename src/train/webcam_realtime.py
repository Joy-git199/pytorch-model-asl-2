from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from src.models.mlp_classifier import LandmarkMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time sign prediction from webcam.")
    parser.add_argument("--checkpoint", type=str, default="outputs/best_model.pt")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Number of recent predictions to average for stable output.",
    )
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    return parser.parse_args()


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


def landmarks_to_tensor(hand_landmarks) -> torch.Tensor:
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    return torch.from_numpy(coords.reshape(1, -1)).float()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = load_model_and_labels(args.checkpoint, device)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    pred_history: deque[np.ndarray] = deque(maxlen=max(1, args.smooth_window))

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            text = "No hand detected"
            text_color = (40, 40, 230)

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                x = landmarks_to_tensor(hand_landmarks).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()

                pred_history.append(probs)
                smooth_probs = np.mean(np.stack(pred_history, axis=0), axis=0)

                pred_idx = int(np.argmax(smooth_probs))
                pred_conf = float(smooth_probs[pred_idx])
                text = f"{labels[pred_idx]} ({pred_conf:.2%})"
                text_color = (30, 180, 30)

            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                text_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press 'q' to quit",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("ASL Real-time Prediction", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
