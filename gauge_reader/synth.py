"""Synthetic dial-thermometer images with YOLO-pose labels.

Each dial is drawn flat on a local canvas, then mapped into the scene with a
single homography that is applied to both the pixels and the keypoints, so the
labels always match the picture.

Image coordinates throughout: x right, y down, angles clockwise from +x.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import GaugeSpec

LOCAL = 512                 # local dial canvas width
LOCAL_H = int(LOCAL * 1.7)  # extra room below the dial for the stem
CX, CY = LOCAL / 2, LOCAL / 2
R_BEZEL = 250.0
R_FACE = 212.0
R_TICK_OUT = 200.0
R_TICK_IN_MAJOR = 172.0
R_TICK_IN_MINOR = 186.0
R_LABEL = 145.0

BRANDS = ["SENSE", "THERMO", "TEMPRO", "ACME", "WIKA-X", "DIALTEK", "MEGA"]


@dataclass
class GaugeInstance:
    bbox_xyxy: tuple[float, float, float, float]
    kpts: list[tuple[float, float, int]]  # center, tip, min, max as (x, y, visibility)
    value: float


@dataclass
class Sample:
    image: np.ndarray  # H x W x 3, BGR uint8
    instances: list[GaugeInstance]


# ---------------------------------------------------------------- drawing

def _polar(r: float, deg: float) -> tuple[float, float]:
    a = math.radians(deg)
    return CX + r * math.cos(a), CY + r * math.sin(a)


def _ip(p) -> tuple[int, int]:
    return int(round(p[0] * 16)), int(round(p[1] * 16))


def _line(img, p, q, color, th):
    cv2.line(img, _ip(p), _ip(q), color, th, cv2.LINE_AA, shift=4)


def _text_center(img, text, center, scale, color, th, font=cv2.FONT_HERSHEY_SIMPLEX):
    (w, h), _ = cv2.getTextSize(text, font, scale, th)
    org = (int(center[0] - w / 2), int(center[1] + h / 2))
    cv2.putText(img, text, org, font, scale, color, th, cv2.LINE_AA)


def _draw_dial(rng: np.random.Generator, spec: GaugeSpec, sweep: float, frac: float, stem: bool):
    """Return (bgr, alpha, local keypoints [center, tip, min, max])."""
    img = np.zeros((LOCAL_H, LOCAL, 3), np.uint8)
    alpha = np.zeros((LOCAL_H, LOCAL), np.uint8)

    if stem:  # probe stem + threaded fitting under the dial
        w = int(rng.uniform(10, 18))
        x0 = int(CX - w / 2)
        cv2.rectangle(img, (x0, int(CY + R_BEZEL - 10)), (x0 + w, LOCAL_H - 1), (190, 190, 195), -1)
        cv2.rectangle(alpha, (x0, int(CY + R_BEZEL - 10)), (x0 + w, LOCAL_H - 1), 255, -1)
        fw = int(rng.uniform(40, 60))
        y0 = int(CY + R_BEZEL - 5)
        cv2.rectangle(img, (int(CX - fw / 2), y0), (int(CX + fw / 2), y0 + 70), (170, 170, 175), -1)
        cv2.rectangle(alpha, (int(CX - fw / 2), y0), (int(CX + fw / 2), y0 + 70), 255, -1)
        for yy in range(y0 + 30, y0 + 70, 6):
            cv2.line(img, (int(CX - fw / 2), yy), (int(CX + fw / 2), yy), (120, 120, 125), 1)

    # stainless bezel: radial brightness bands
    base = rng.uniform(150, 215)
    c = (int(CX), int(CY))
    for i, r in enumerate(np.linspace(R_BEZEL, R_FACE, 14)):
        g = int(np.clip(base + 40 * math.sin(i / 13 * math.pi * rng.uniform(1.5, 3)), 60, 250))
        cv2.circle(img, c, int(r), (g, g, min(255, g + 4)), -1, cv2.LINE_AA)
    cv2.circle(alpha, c, int(R_BEZEL), 255, -1, cv2.LINE_AA)
    cv2.circle(img, c, int(R_BEZEL), (90, 90, 95), 2, cv2.LINE_AA)

    face = int(rng.uniform(232, 255))
    cv2.circle(img, c, int(R_FACE), (face, face, face - int(rng.uniform(0, 12))), -1, cv2.LINE_AA)

    ink = (int(rng.uniform(0, 40)),) * 3
    a_min = 90.0 + (360.0 - sweep) / 2.0
    span = spec.max_value - spec.min_value

    n_major = 10
    n_minor = 5
    for i in range(n_major * n_minor + 1):
        deg = a_min + sweep * i / (n_major * n_minor)
        major = i % n_minor == 0
        r_in = R_TICK_IN_MAJOR if major else R_TICK_IN_MINOR
        _line(img, _polar(r_in, deg), _polar(R_TICK_OUT, deg), ink, 4 if major else 1)
        if major:
            v = spec.min_value + span * i / (n_major * n_minor)
            _text_center(img, f"{v:g}", _polar(R_LABEL, deg), 0.95, ink, 2)

    cv2.circle(img, c, int(R_TICK_OUT), ink, 1, cv2.LINE_AA)
    _text_center(img, BRANDS[int(rng.integers(len(BRANDS)))], (CX, CY - 85), 1.0, ink, 2,
                 cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC)
    if rng.random() < 0.8:
        _text_center(img, "THERMOMETER", (CX, CY + 45), 0.7, ink, 2)
    # degree sign + C
    cv2.circle(img, (int(CX - 22), int(CY + 105)), 6, ink, 2, cv2.LINE_AA)
    _text_center(img, "C", (CX + 6, CY + 118), 1.6, ink, 3)
    for sx in (-45, 45):  # screw heads
        cv2.circle(img, (int(CX + sx), int(CY)), 7, (150, 150, 150), -1, cv2.LINE_AA)

    # needle with counterweight tail
    deg = a_min + sweep * frac
    tip_r = rng.uniform(0.92, 0.99) * R_TICK_OUT
    tail_r = rng.uniform(0.25, 0.38) * R_FACE
    tip = _polar(tip_r, deg)
    perp = deg + 90
    hw = rng.uniform(4, 7)
    base_l = _polar(hw, perp)
    base_r = _polar(hw, perp + 180)
    needle = np.array([tip, base_l, _polar(tail_r, deg + 180 + 12), _polar(tail_r, deg + 180 - 12), base_r])
    needle_color = (int(rng.uniform(0, 30)), int(rng.uniform(0, 30)), int(rng.uniform(0, 30)))
    if rng.random() < 0.2:
        needle_color = (20, 20, int(rng.uniform(150, 220)))  # red needle
    cv2.fillPoly(img, [np.round(needle * 16).astype(np.int32)], needle_color, cv2.LINE_AA, shift=4)
    cv2.circle(img, c, int(rng.uniform(10, 16)), (15, 15, 15), -1, cv2.LINE_AA)
    cv2.circle(img, c, 3, (120, 120, 120), -1, cv2.LINE_AA)

    # glass glare
    if rng.random() < 0.5:
        glare = img.copy()
        cv2.ellipse(glare, c, (int(R_FACE * 0.9), int(R_FACE * 0.45)), rng.uniform(-60, 60), 180, 300,
                    (255, 255, 255), -1, cv2.LINE_AA)
        img = cv2.addWeighted(glare, rng.uniform(0.1, 0.35), img, 1.0 - rng.uniform(0.1, 0.35), 0)

    kpts = np.array([(CX, CY), tip, _polar(R_TICK_IN_MAJOR, a_min), _polar(R_TICK_IN_MAJOR, a_min + sweep)])
    return img, alpha, kpts


# ---------------------------------------------------------------- scene

def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    kind = rng.integers(4)
    if kind == 0:
        bg = np.full((size, size, 3), rng.integers(0, 256, 3), np.uint8)
    elif kind == 1:
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, size)[:, None, None]
        bg = (a * (1 - t) + b * t).astype(np.uint8).repeat(size, axis=1)
    elif kind == 2:
        bg = rng.integers(0, 256, (size // 16, size // 16, 3)).astype(np.uint8)
        bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        bg = np.full((size, size, 3), rng.integers(60, 200, 3), np.uint8)
        for _ in range(int(rng.integers(5, 25))):  # pipes, panels, clutter
            p1 = tuple(int(v) for v in rng.integers(0, size, 2))
            p2 = tuple(int(v) for v in rng.integers(0, size, 2))
            col = tuple(int(v) for v in rng.integers(0, 256, 3))
            if rng.random() < 0.5:
                cv2.rectangle(bg, p1, p2, col, -1)
            else:
                cv2.line(bg, p1, p2, col, int(rng.integers(2, 30)))
    return bg


def _homography(rng: np.random.Generator, diameter: float, center: tuple[float, float]) -> np.ndarray:
    s = diameter / (2 * R_BEZEL)
    rot = rng.uniform(-15, 15)
    A = cv2.getRotationMatrix2D((CX, CY), rot, s)
    A[0, 2] += center[0] - CX
    A[1, 2] += center[1] - CY
    H = np.vstack([A, [0, 0, 1]])
    # mild perspective: jitter the dial square's corners
    src = np.float32([[CX - R_BEZEL, CY - R_BEZEL], [CX + R_BEZEL, CY - R_BEZEL],
                      [CX + R_BEZEL, CY + R_BEZEL], [CX - R_BEZEL, CY + R_BEZEL]])
    dst = cv2.perspectiveTransform(src[None], H)[0]
    dst += rng.uniform(-0.03, 0.03, dst.shape).astype(np.float32) * diameter
    return cv2.getPerspectiveTransform(src, dst)


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float64)[None], H)[0]


def render_sample(rng: np.random.Generator, spec: GaugeSpec, size: int = 640,
                  n_gauges: int | None = None) -> Sample:
    """Render one scene with 0-2 gauges (10% / 80% / 10% when n_gauges is None)."""
    if n_gauges is None:
        u = rng.random()
        n_gauges = 0 if u < 0.1 else (2 if u > 0.9 else 1)

    img = _background(rng, size).astype(np.float32)
    instances: list[GaugeInstance] = []
    for gi in range(n_gauges):
        if n_gauges == 1:
            diameter = rng.uniform(0.3, 0.9) * size
            margin = diameter * 0.45
            center = (rng.uniform(margin, size - margin), rng.uniform(margin, size - margin))
        else:  # side by side, each in its own half
            diameter = rng.uniform(0.25, 0.45) * size
            half = size / 2
            margin = diameter * 0.55
            center = (gi * half + rng.uniform(margin, half - margin),
                      rng.uniform(margin, size - margin))

        sweep = rng.uniform(250, 290)
        frac = rng.uniform(0, 1)
        value = spec.min_value + frac * (spec.max_value - spec.min_value)
        dial, alpha, kp_local = _draw_dial(rng, spec, sweep, frac, stem=rng.random() < 0.6)

        H = _homography(rng, diameter, center)
        warped = cv2.warpPerspective(dial, H, (size, size), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(alpha, H, (size, size), flags=cv2.INTER_LINEAR)[..., None] / 255.0
        img = img * (1 - mask) + warped.astype(np.float32) * mask

        ring = np.array([_polar(R_BEZEL, d) for d in range(0, 360, 5)])
        ring_img = _apply(H, ring)
        x1, y1 = np.clip(ring_img.min(0), 0, size - 1)
        x2, y2 = np.clip(ring_img.max(0), 0, size - 1)
        kp = _apply(H, kp_local)
        kpts = []
        for x, y in kp:
            inside = 0 <= x < size and 0 <= y < size
            kpts.append((float(x), float(y), 2 if inside else 0))
        instances.append(GaugeInstance((float(x1), float(y1), float(x2), float(y2)), kpts, float(value)))

    # photometric noise
    img = img * rng.uniform(0.6, 1.3) + rng.uniform(-40, 40)
    img += rng.normal(0, rng.uniform(0, 8), img.shape)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5, 7]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))])
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return Sample(out, instances)


def to_yolo_lines(sample: Sample, class_id: int) -> list[str]:
    """YOLO-pose label lines: cls cx cy w h (x y v)*4, normalized to image size."""
    h, w = sample.image.shape[:2]
    lines = []
    for inst in sample.instances:
        x1, y1, x2, y2 = inst.bbox_xyxy
        f = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        parts = [str(class_id)] + [f"{v:.6f}" for v in f]
        for x, y, v in inst.kpts:
            if v == 0:
                parts += ["0.000000", "0.000000", "0"]
            else:
                parts += [f"{min(max(x / w, 0), 1):.6f}", f"{min(max(y / h, 0), 1):.6f}", str(v)]
        lines.append(" ".join(parts))
    return lines
