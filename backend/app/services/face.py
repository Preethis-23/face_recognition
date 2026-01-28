from __future__ import annotations

from typing import Iterable, List, Optional, Tuple
import cv2
import numpy as np


def _detect_first_face_bgr(image: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    return image[y : y + h, x : x + w]


def encode_image(image_bytes: bytes) -> List[float]:
    npimg = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image data")
    face_roi = _detect_first_face_bgr(image)
    if face_roi is None:
        raise ValueError("No face detected in the image")
    face_resized = cv2.resize(face_roi, (100, 100))
    gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
    norm = gray.astype("float32") / 255.0
    embedding = norm.flatten()
    return embedding.tolist()


def match_embedding(
    embedding: Iterable[float],
    known_embeddings: List[Tuple[int, Iterable[float]]],
    tolerance: float = 0.35,
) -> Tuple[Optional[int], float]:
    """Return (user_id, distance). Lower distance is better."""
    if not known_embeddings:
        return None, 1.0

    known_ids = [item[0] for item in known_embeddings]
    known_vectors = np.array([item[1] for item in known_embeddings])
    target = np.array(embedding)
    distances = np.linalg.norm(known_vectors - target, axis=1)
    min_idx = int(np.argmin(distances))
    min_distance = float(distances[min_idx])
    matched_user = known_ids[min_idx] if min_distance <= tolerance else None
    return matched_user, min_distance
