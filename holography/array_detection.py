"""Shared native CCD spot extraction and regular 9×9 grid ordering."""
import cv2
import numpy as np
from PIL import Image

from .config import HolographyConfig
from .geometry_exposure import ArrayFrame


def _flat_core(frame, diff, x, y, radius):
    """A flat top can produce several maxima along its rim, even below white."""
    patch = frame.raw[y-radius:y+radius+1, x-radius:x+radius+1]
    level = .99*min(frame.white, patch.max())
    if frame.raw[y, x] < level:
        return None
    pad = 4*radius
    x0, y0 = max(0, x-pad), max(0, y-pad)
    area = np.s_[y0:y+pad+1, x0:x+pad+1]
    mask = (frame.raw[area] >= level) & (diff[area] > .025*frame.white)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    i = labels[y-y0, x-x0]
    if not i:
        return None
    left, top, w, h, size = stats[i]
    limit = frame.config.geometry_spot_max_fwhm or 2*radius
    if (left == 0 or top == 0 or left+w == mask.shape[1] or top+h == mask.shape[0]
            or max(w, h) > min(2.2*limit, 3*min(w, h))
            or size < radius**2 or not .4*w*h <= size < .95*w*h):
        return None
    # Suppress thin lobes attached to the core without using the expected layout.
    depth = cv2.distanceTransform(np.uint8(labels == i), cv2.DIST_L2, 5)
    # A wide plateau has no unique peak. Give its interior equal weight.
    m = cv2.moments(np.minimum(depth, radius/2)**4)
    return np.array([x0+m['m10']/m['m00'], y0+m['m01']/m['m00']])


def candidates(raw, background, folder, c):
    preview = background is None
    if preview:
        background = np.broadcast_to(np.uint8(0), raw.shape[:2])
    frame = ArrayFrame(raw, background, folder, c)
    diff = frame.raw.astype(np.float32) - frame.background
    scale = min(1., 2400/max(diff.shape))
    small = cv2.resize(diff, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(small, (0, 0), 1.) - cv2.GaussianBlur(small, (0, 0), 6.)
    peak = cv2.dilate(local, np.ones((11, 11), np.uint8))
    y, x = np.where((local == peak) & (local > max(1., .025*local.max())))
    # A circular rim can have eight equal peaks by symmetry.
    order = np.argsort(-local[y, x])[:8*c.array_count]
    centers = []
    frame.report['flat_cores'] = 0
    radius = round(4/scale)
    yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
    for i in order:
        cx, cy = np.rint((np.array([x[i], y[i]])+.5)/scale-.5).astype(int)
        if not (radius <= cx < diff.shape[1]-radius and radius <= cy < diff.shape[0]-radius):
            continue
        center = _flat_core(frame, diff, cx, cy, radius)
        flat = center is not None
        if not flat:
            crop = diff[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
            base = np.median(np.concatenate((crop[0], crop[-1], crop[1:-1, 0], crop[1:-1, -1])))
            weight = np.maximum(crop-base-.15*(crop.max()-base), 0)
            if weight.sum() <= 0:
                continue
            center = np.array([cx, cy]) + [(weight*a).sum()/weight.sum() for a in (xx, yy)]
            # The iterative wing fit is reserved for reference-subtracted measurements.
            if not preview:
                center = frame.refine(center, radius)
        if center is not None and all(np.linalg.norm(center-q) > radius for q in centers):
            centers.append(center)
            frame.report['flat_cores'] += int(flat)
        if len(centers) >= 3*c.array_count:
            break
    if folder is not None:
        preview = np.uint8(np.clip(local*(255/max(1., local.max())), 0, 255))
        Image.fromarray(preview).save(folder/'difference.png')
        marked = cv2.cvtColor(preview, cv2.COLOR_GRAY2RGB)
        for p in centers:
            cv2.circle(marked, tuple(np.rint(p*scale).astype(int)), 6, (0, 255, 0), 1)
        Image.fromarray(marked).save(folder/'centers.png')
        frame.save()
    if len(centers) < .75*c.array_count:
        if frame.report['rejected']:
            raise ValueError(f"有效峰不足，{frame.report['rejected']} 个饱和候选无法可靠拟合，请降低曝光或衰减入射光。")
        raise ValueError('有效峰不足，请检查曝光、饱和、焦距与背景差分图。')
    return np.asarray(centers) + frame.origin


def regular_grid(camera):
    """Order measured centres without detecting blobs a second time."""
    if len(camera) >= 81:
        params = cv2.CirclesGridFinderParameters()
        for count in dict.fromkeys((81, len(camera))):
            xy = camera[:count].astype(np.float32).reshape(-1, 1, 2)
            for extra in (0, cv2.CALIB_CB_CLUSTERING):
                found, grid = cv2.findCirclesGrid(xy, (9, 9), cv2.CALIB_CB_SYMMETRIC_GRID | extra,
                                                  None, params)
                if found:
                    return grid.reshape(9, 9, 2).astype(float)
    raise ValueError('未识别到完整的 9×9 亮点，请检查焦面、曝光和边缘是否入镜。')


def detect(raw, background, folder, config=None):
    if config is None:
        # The DMD reference spans the full sensor, independent of the SLM ROI.
        white = np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype, np.integer) else max(1., raw.max())
        config = HolographyConfig(camera_white=float(white))
    return regular_grid(candidates(raw, background, folder, config))
