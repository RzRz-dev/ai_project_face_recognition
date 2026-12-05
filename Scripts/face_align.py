
import cv2
import numpy as np

SIZE = 112

ARCFACE_REF = np.array(
    [
        [38.2946, 51.6963],  # ojo izquierdo
        [73.5318, 51.5014],  # ojo derecho
        [56.0252, 71.7366],  # punta de la nariz
        [41.5493, 92.3655],  # comisura boca izquierda
        [70.7299, 92.2041],  # comisura boca derecha
    ],
    dtype=np.float32,
)


def to_5_points(pts):
    """Acepta 5 puntos o 68 (esquema dlib) y devuelve los 5 de referencia."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 5:
        return pts
    if len(pts) == 68:
        return np.array(
            [pts[36:42].mean(0), pts[42:48].mean(0), pts[30], pts[48], pts[54]],
            dtype=np.float32,
        )
    raise ValueError(f"Se esperaban 5 o 68 puntos, llegaron {len(pts)}")


def landmarks_valid(pts5, min_eye_dist=8.0):
    """Chequeos de cordura: detecta landmarks corruptos o en orden equivocado."""
    pts5 = np.asarray(pts5, dtype=np.float32).reshape(5, 2)
    if not np.isfinite(pts5).all():
        return False
    le, re_, nose, lm, rm = pts5
    if np.linalg.norm(re_ - le) < min_eye_dist:
        return False
    if re_[0] <= le[0] or rm[0] <= lm[0]:  # izquierda debe quedar a la izquierda
        return False
    eyes_y = (le[1] + re_[1]) / 2
    mouth_y = (lm[1] + rm[1]) / 2
    return eyes_y < nose[1] < mouth_y  # ojos arriba, nariz en medio, boca abajo


def align_face(img, pts5):
    """Transformacion de similitud (rotacion + escala + traslacion) hacia la plantilla."""
    pts5 = np.asarray(pts5, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(pts5, ARCFACE_REF, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0)


def crop_bbox(img, x, y, w, h):
    """Respaldo sin landmarks: recorta un cuadrado centrado en el bbox y lo escala a 112x112."""
    side = max(float(w), float(h))
    if side < 2:
        return None
    cx, cy = x + w / 2.0, y + h / 2.0
    s = SIZE / side
    M = np.array([[s, 0, -(cx - side / 2) * s], [0, s, -(cy - side / 2) * s]], dtype=np.float32)
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=0)
