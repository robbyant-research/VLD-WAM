"""Pixel/RNG-equivalent Plus kernels without a Wand/ImageMagick dependency.

Load the pinned upstream environment with only its Wand definitions replaced.
Fog, Gaussian blur, noise timing and the simulator remain upstream.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import importlib.abc
import importlib.util
import math
import os
from pathlib import Path
import sys

import numpy as np
from numba import njit

ACCELERATION_VERSION = "exact_motion_glass_zoom_v1"
MOTION_REFERENCE = "ImageMagick 6.9.11-60 Q16 non-HDRI"
MOTION = ((5, 2), (8, 3), (10, 4), (12, 5), (15, 6),
          (18, 8), (20, 10), (25, 12), (30, 15), (35, 20))
GLASS = (
    (0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2),
    (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1),
)
ZOOM = (
    (1.11, .01), (1.16, .01), (1.21, .02), (1.26, .02), (1.31, .03),
    (1.36, .01), (1.41, .01), (1.46, .02), (1.51, .02), (1.56, .03),
)


def _motion_blur_kernel(radius, sigma, angle):
    width = 2 * math.ceil(radius) + 1
    normalizer = math.sqrt(2.0 * math.pi) * sigma
    weights = []
    total = 0.0
    for index in range(width):
        weight = math.exp(-(index * index) / (2.0 * sigma * sigma)) / normalizer
        weights.append(weight)
        total += weight
    weights = np.asarray([weight / total for weight in weights], dtype=np.float64)

    # Preserve ImageMagick's evaluation order at half-pixel boundaries.
    radians = math.pi * angle / 180.0
    point_x, point_y = width * math.sin(radians), width * math.cos(radians)
    magnitude = float(np.hypot(point_x, point_y))
    offsets = np.empty((width, 2), dtype=np.int64)
    for index in range(width):
        offsets[index, 0] = math.ceil(index * point_y / magnitude - 0.5)
        offsets[index, 1] = math.ceil(index * point_x / magnitude - 0.5)
    return weights, offsets


@njit(cache=True)
def _apply_motion_blur_q16(image, weights, offsets):
    height, width, channels = image.shape
    output = np.empty_like(image)
    for y in range(height):
        for x in range(width):
            for channel in range(channels):
                value = 0.0
                for index in range(weights.shape[0]):
                    sample_x = min(max(x + offsets[index, 0], 0), width - 1)
                    sample_y = min(max(y + offsets[index, 1], 0), height - 1)
                    value += weights[index] * (float(image[sample_y, sample_x, channel]) * 257.0)
                # Match non-HDRI Q16 accumulation and the 8-bit PNG export.
                output[y, x, channel] = int(value + 0.5) // 257
    return output


def motion_blur(image, severity=1, angle=None):
    """ImageMagick 6 Q16 motion blur for the benchmark's opaque uint8 RGB."""
    radius, sigma = MOTION[severity - 1]
    if angle is None:
        angle = np.random.uniform(-45, 45)
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Motion blur requires uint8 RGB [H,W,3]")
    weights, offsets = _motion_blur_kernel(radius, sigma, angle)
    return _apply_motion_blur_q16(image, weights, offsets)


@njit(cache=True)
def _glass_shuffle(image, offsets, delta):
    for iteration in range(offsets.shape[0]):
        for hi in range(offsets.shape[1]):
            h = image.shape[0] - delta - hi
            for wi in range(offsets.shape[2]):
                w = image.shape[1] - delta - wi
                dx, dy = offsets[iteration, hi, wi]
                # Upstream's tuple assignment aliases NumPy views: it copies
                # the neighbor into this pixel, rather than swapping pixels.
                image[h, w] = image[h + dy, w + dx]


def glass_blur(image, severity=1, *, gaussian):
    sigma, delta, iterations = GLASS[severity - 1]
    image = np.uint8(gaussian(np.array(image) / 255., sigma=sigma, channel_axis=-1) * 255)
    height, width = image.shape[:2]
    offsets = np.random.randint(-delta, delta, (iterations, height - 2 * delta, width - 2 * delta, 2))
    _glass_shuffle(image, offsets, delta)
    return np.clip(gaussian(image / 255., sigma=sigma, channel_axis=-1), 0, 1) * 255


def zoom_blur(image, severity=1, *, clipped_zoom, executor):
    stop, step = ZOOM[severity - 1]
    factors = np.arange(1, stop, step)
    image = (np.array(image) / 255.).astype(np.float32)
    out = np.zeros_like(image)
    # map yields in input order, retaining the official float32 summation.
    for zoomed in executor.map(lambda factor: clipped_zoom(image, factor), factors):
        out += zoomed
    return np.clip((image + out) / (len(factors) + 1), 0, 1) * 255


def _load_env_wrapper():
    """Remove only the pinned wrapper's Wand imports/definitions, in memory."""
    from libero import libero
    from evaluation.libero.benchmark import ENV_WRAPPER_SHA256

    filename = Path(libero.__file__).parent / "envs/env_wrapper.py"
    source = filename.read_bytes()
    if hashlib.sha256(source).hexdigest() != ENV_WRAPPER_SHA256["LIBERO-Plus"]:
        raise ValueError("Install the pinned official LIBERO-Plus checkout linked in README.md.")
    name = "libero.libero.envs.env_wrapper"
    if name in sys.modules:
        return sys.modules[name]

    tree = ast.parse(source, filename=str(filename))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module.startswith("wand.")
        or isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in ("MotionImage", "motion_blur")
        or isinstance(node, ast.Assign) and any(isinstance(part, ast.Name) and part.id == "wandlibrary" for part in ast.walk(node))
    )]

    class Loader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == name:
                return importlib.util.spec_from_file_location(fullname, filename, loader=self)

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.motion_blur = motion_blur
            exec(compile(tree, str(filename), "exec"), module.__dict__)

    # A scoped loader preserves the upstream package's circular-import order;
    # it never reads/writes bytecode for this adapted module or edits the file.
    loader = Loader()
    sys.meta_path.insert(0, loader)
    try:
        return importlib.import_module(name)
    finally:
        sys.meta_path.remove(loader)


def accelerate():
    """Load the official environment and replace its three noise kernels."""
    env_wrapper = _load_env_wrapper()

    if getattr(env_wrapper, "_vld_sensor_accelerated", False):
        return
    executor = ThreadPoolExecutor(max_workers=int(os.environ.get("LIBERO_ZOOM_WORKERS", "16")))
    env_wrapper.motion_blur = motion_blur
    env_wrapper.glass_blur = partial(glass_blur, gaussian=env_wrapper.gaussian)
    env_wrapper.zoom_blur = partial(zoom_blur, clipped_zoom=env_wrapper.clipped_zoom, executor=executor)
    env_wrapper._vld_sensor_accelerated = True
