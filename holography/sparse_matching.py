"""Robust matching of asymmetric focal patterns, without a SciPy dependency."""
import cv2
import numpy as np
from PIL import Image

from .diagnostics import gray_channel
from .geometry import fit_mapping, project
from .sparse import marker_groups, points


def candidates(raw, background, folder, c):
    frame = gray_channel(raw)
    if frame.max() > c.camera_white*1.01:
        raise ValueError('采集值超过相机白电平，请核对 CCD 位深及白电平设置。')
    diff = frame.astype(np.float32) - gray_channel(background)
    scale = min(1., 2400/max(diff.shape))
    small = cv2.resize(diff, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(small, (0, 0), 1.) - cv2.GaussianBlur(small, (0, 0), 6.)
    peak = cv2.dilate(local, np.ones((11, 11), np.uint8))
    y, x = np.where((local == peak) & (local > max(1., .025*local.max())))
    order = np.argsort(-local[y, x])[:5*c.array_count]
    centers = []
    radius = round(4/scale)
    yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
    for i in order:
        cx, cy = np.rint((np.array([x[i], y[i]])+.5)/scale-.5).astype(int)
        if not (radius <= cx < diff.shape[1]-radius and radius <= cy < diff.shape[0]-radius):
            continue
        region = np.s_[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
        crop = diff[region]
        if frame[region].max() >= c.camera_white:
            continue
        # A bright flat-topped spot can fill over half the centroid window.
        # Estimate the local floor from its perimeter, excluding the peak.
        base = np.median(np.concatenate((crop[0], crop[-1], crop[1:-1, 0], crop[1:-1, -1])))
        weight = np.maximum(crop-base-.15*(crop.max()-base), 0)
        if weight.sum() <= 0:
            continue
        center = np.array([cx, cy]) + [(weight*a).sum()/weight.sum() for a in (xx, yy)]
        if all(np.linalg.norm(center-q) > radius for q in centers):
            centers.append(center)
        if len(centers) >= 3*c.array_count:
            break
    preview = np.uint8(np.clip(local*(255/max(1., local.max())), 0, 255))
    Image.fromarray(preview).save(folder/'difference.png')
    marked = cv2.cvtColor(preview, cv2.COLOR_GRAY2RGB)
    for p in centers:
        cv2.circle(marked, tuple(np.rint(p*scale).astype(int)), 6, (0, 255, 0), 1)
    Image.fromarray(marked).save(folder/'centers.png')
    if len(centers) < .75*c.array_count:
        raise ValueError('有效峰不足，请检查曝光、饱和、焦距与背景差分图。')
    return np.asarray(centers)


def nearest(predicted, camera, gate):
    dist = np.linalg.norm(predicted[:, None]-camera, axis=2)
    idx = dist.argmin(1)
    rows = np.arange(len(idx))
    keep = (dist[rows, idx] <= gate) & (dist.argmin(0)[idx] == rows)
    return rows[keep], idx[keep]


def marker_hypotheses(p, camera):
    """Locate the eight marker spots alone, before matching the interior.

    Each ordered right-angle triplet proposes an origin and two axes. Extrapolate
    its arms to the far corners, then check both doublets and the single spot.
    Work in fractions of the actual target width and height, also for frame 2.
    """
    groups = marker_groups(len(p))
    (o, x, y), (r, rx), (b, by), (opposite,) = groups.values()
    ids = np.array([o, x, y, r, rx, b, by, opposite])
    if len(camera) < len(ids):
        return
    span = np.ptp(p, axis=0)
    unit = (p-p[o])/span
    arms = unit[x, 0], unit[y, 1]
    cells = int(np.sqrt(len(p)))-1
    dist = np.linalg.norm(camera[:, None]-camera, axis=2)
    np.fill_diagonal(dist, np.inf)
    neighbours = np.argsort(dist, axis=1)[:, :5]
    # Enumerate both axis assignments, including reflections. No brightness
    # ordering, camera origin, or absolute magnification is assumed.
    h, v = np.where(~np.eye(neighbours.shape[1], dtype=bool))
    origins = np.repeat(np.arange(len(camera)), len(h))
    pairs = np.stack((neighbours[:, h], neighbours[:, v]), axis=-1).reshape(-1, 2)
    vectors = camera[pairs]-camera[origins, None]
    lengths = np.linalg.norm(vectors, axis=2)
    dot = (vectors[:, 0]*vectors[:, 1]).sum(1)
    plausible = np.abs(dot) < .45*lengths.prod(1)
    # A local estimate can amplify subpixel noise across several cells.
    # Re-anchor on actual outer corners before checking the short arms.
    seen = set()
    for origin, axes in zip(origins[plausible], vectors[plausible]):
        ends = axes/np.asarray(arms)[:, None]
        lengths = np.linalg.norm(ends, axis=1)
        scale = lengths/span
        if scale.max() > 2*scale.min():
            continue
        a = camera[origin]
        error = np.linalg.norm(camera[None]-a-ends[:, None], axis=2)
        right, bottom = error.argmin(1)
        if np.any(error.min(1) > .12*lengths):
            continue
        key = (origin, right, bottom)
        if key in seen or len(set(key)) != 3:
            continue
        seen.add(key)
        basis = camera[[right, bottom]]-a
        spacing = np.linalg.norm(basis, axis=1)/cells
        predicted = a + unit @ basis
        # Less than the 0.16-cell difference between the two arm codes.
        rows, cols = nearest(predicted[ids], camera, .105*spacing.min())
        if len(rows) != len(ids):
            continue
        matrix = fit_mapping(p[ids], camera[cols], 'affine')
        yield project(matrix, p), .22*spacing.min()


def hypotheses(p, camera):
    # Vote with long baselines in both handednesses. Refine the best votes
    # with free affine/target-model fits; ordering of camera spots is unknown.
    q = camera[:2*len(p)]
    tree = cv2.flann_Index(camera.astype('f'), dict(algorithm=1, trees=1))
    i, j = np.where(~np.eye(len(q), dtype=bool))
    distinct = np.linalg.norm(q[i]-q[j], axis=1) > 1e-6
    i, j = i[distinct], j[distinct]
    dst = q[:, 0]+1j*q[:, 1]
    src = p[:, 0]+1j*p[:, 1]
    n = int(np.sqrt(len(p)))
    spacing = min(np.ptp(p, axis=0))/(n-1)
    for a, b in [(0, -1), (n-1, -n), (n+1, -n-2), (n, -n-1)]:
        for z in (src, src.conj()):
            ratio = (dst[j]-dst[i])/(z[b]-z[a])
            gate = .28*spacing*abs(ratio)
            pred = dst[i, None]+ratio[:, None]*(z-z[a])
            xy = np.stack((pred.real, pred.imag), -1)
            _, d = tree.knnSearch(xy.reshape(-1, 2).astype('f'), 1, params=dict(checks=12))
            score = np.maximum(0, 1-d.reshape(pred.shape)/gate[:, None]**2).sum(1)
            for k in np.argsort(-score)[:4]:
                yield xy[k], gate[k]


def frame_fits(c, p, camera, seeds):
    # A frame is fitted independently. Two-frame geometry still has to pass
    # the held-out displacement check below.
    tol = c.geometry_tolerance
    for predicted, gate in seeds:
        for step in range(3):
            a, b = nearest(predicted, camera, gate)
            if len(a) < max(6, len(p)//3):
                break
            _, mask = cv2.estimateAffine2D(p[a], camera[b], method=cv2.RANSAC,
                                           ransacReprojThreshold=max(tol, gate*.35))
            if mask is None or mask.sum() < 6:
                break
            keep = mask.ravel().astype(bool)
            matrix = fit_mapping(p[a[keep]], camera[b[keep]], c.geometry_mapping)
            predicted = project(matrix, p)
            gate = max(2*tol, gate*.65)
        else:
            # Validation frame is never used to estimate the transform.
            a, b = nearest(predicted, camera, 2*tol)
            if len(a) < .75*len(p) or np.any(np.ptp(p[a], axis=0) < .95*np.ptp(p, axis=0)):
                continue
            matrix = fit_mapping(p[a], camera[b], c.geometry_mapping)
            train = np.linalg.norm(project(matrix, p[a])-camera[b], axis=1)
            yield matrix, train, a, b


def alignment_points(c, raw, background, folder):
    """One unshifted target layout per trial. Keep physical IDs across frames."""
    camera = candidates(raw, background, folder, c)
    p = points(c)
    tol = c.geometry_tolerance
    for source, generate in (('corner_markers', marker_hypotheses), ('point_set', hypotheses)):
        trials = [t for t in frame_fits(c, p, camera, generate(p, camera)) if t[1].max() <= tol]
        if trials:
            break
    if not trials:
        raise ValueError(f'{folder.name} 未找到覆盖两轴的可靠点阵，请检查曝光、衍射和角标。')
    matrix, errors, ids, hits = min(trials, key=lambda t: (-len(t[2]), np.mean(t[1]**2)))
    predicted = project(matrix, p)
    for other, *_ in trials:
        if np.linalg.norm(predicted-project(other, p), axis=1).max() > 2*tol:
            raise ValueError(f'{folder.name} 有多个有效点阵，无法确定对准中心。')
    ordered = np.full_like(p, np.nan)
    ordered[ids] = camera[hits]
    save_matches(folder, c, matrix, raw.shape, p[ids], camera[hits], False)
    info = dict(orientation_source=source, matched_ids=(ids+1).tolist(),
                fit_rms_px=float(np.sqrt(np.mean(errors**2))), matrix=matrix.tolist())
    return ordered, info


def fit_trials(c, p, v, grids, seeds):
    camera, verification = grids
    trials = []
    for matrix, train, a, b in frame_fits(c, p, camera, seeds):
        # Validation frame is never used to estimate the transform.
        u, w = nearest(project(matrix, v), verification, 3*c.geometry_tolerance)
        if len(u) < .75*len(v) or np.any(np.ptp(v[u], axis=0) < .95*np.ptp(v, axis=0)):
            continue
        valid = np.linalg.norm(project(matrix, v[u])-verification[w], axis=1)
        trials.append((matrix, train, valid, [p[a], v[u]], [camera[b], verification[w]]))
    return trials


def solve_sparse(c, grids, diagnostics=None):
    p, v = points(c), points(c, True)
    tol = c.geometry_tolerance
    source = 'corner_markers'
    trials = fit_trials(c, p, v, grids, marker_hypotheses(p, grids[0]))
    if not any(max(t[1].max(), t[2].max()) <= tol for t in trials):
        # Keep the previous robust point-set solver for obscured corners.
        source = 'point_set'
        trials.extend(fit_trials(c, p, v, grids, hypotheses(p, grids[0])))
    if not trials:
        raise ValueError('无法匹配至少 75% 的点及完整跨度，请检查杂散峰、失焦、曝光和第二幅位移。')
    trials.sort(key=lambda t: (max(t[1].max(), t[2].max()) > tol,
                               -len(t[1])-len(t[2]), np.mean(t[1]**2)))
    best = trials[0]
    for other in trials[1:]:
        if max(other[1].max(), other[2].max()) <= tol and np.max(
                np.linalg.norm(project(best[0], p)-project(other[0], p), axis=1)) > 2*tol:
            raise ValueError('发现多个有效点阵映射，请排除高阶复制像后重试。')
    if diagnostics is not None:
        diagnostics['orientation_source'] = source
        diagnostics['matched_markers'] = []
        for layout, matched in zip((p, v), best[3]):
            present = (layout[:, None] == matched).all(2).any(1)
            diagnostics['matched_markers'].append({
                name: [i+1 for i in group if present[i]]
                for name, group in marker_groups(len(layout)).items()
            })
    return best


def save_matches(folder, config, matrix, shape, physical, measured, shifted):
    """Draw the predicted outline and stable physical IDs without extra light."""
    with Image.open(folder/'difference.png') as image:
        canvas = np.array(image.convert('RGB'))
    scale = np.array(canvas.shape[:2][::-1])/np.array(shape[:2][::-1])
    def pixel(q):
        return np.rint((q+.5)*scale-.5).astype(np.int32)
    layout = points(config, shifted)
    groups = marker_groups(len(layout))
    corners = [g[0] for g in groups.values()]
    tags = dict(zip(corners, ('O', '+X', '+Y', 'XY')))
    markers = {idx for group in groups.values() for idx in group}
    predicted = pixel(project(matrix, layout))
    cv2.polylines(canvas, [predicted[[corners[i] for i in (0, 1, 3, 2)]]], True, (255, 210, 0), 1)
    for i, xy in enumerate(layout):
        hit = np.flatnonzero((physical == xy).all(axis=1))
        center = pixel(measured[hit[0]]) if len(hit) else predicted[i]
        color = (50, 220, 255) if i in markers else (65, 255, 110)
        if not len(hit):
            color = (255, 70, 70)
        if i in tags:
            cv2.putText(canvas, tags[i], tuple(center+[-7, 25]), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(center), 7, color, 1)
        cv2.putText(canvas, str(i+1), tuple(center+[8, -6]), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, color, 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(folder/'matches.png')
