"""Reachable panel translations, in native panel pixels and raw CCD pixels."""
from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=64)
def rotated_size(size, angle):
    if angle % 180 == 0:
        return size
    with Image.new('1',size) as image, image.rotate(-angle,expand=True) as rotated:
        return rotated.size


def panel_bounds(config, hardware, key, orientation=None, *, probe=False):
    """Return integer changes from the original offset, accounting for rotation."""
    settings = hardware['settings']
    display = hardware.get('displays',{}).get(key)
    if display is None:
        if key == 'dmd':
            return np.zeros((2,2),int)
        raise ValueError(f'缺少 {key.upper()} 的面板尺寸。')
    angle = (orientation or {}).get(key+'RotationSpinBox',settings.get(key+'RotationSpinBox',0))
    if key=='dmd':
        size = (config.align_dmd_width,config.align_dmd_height) if probe else (config.reference_width,config.reference_height)
    else:
        size = config.alignment_probe(key).shape(key)[::-1] if probe else config.shape(key)[::-1]
    pixels = tuple(int(np.ceil(v)) for v in size)
    free = np.array([display['width'],display['height']],int)-rotated_size(pixels,angle)
    if np.any(free<0):
        raise ValueError(f'{key.upper()} 旋转后的有效区大于面板，请查看原位坐标并调整方向或图像尺寸。')
    reserve = np.minimum(config.align_edge_margin,free//2) if not probe else 0
    offset = [settings.get(key+'Offset'+axis+'SpinBox',0) for axis in 'XY']
    return np.array([-(free//2)+reserve,free-free//2-reserve])-offset


def closest_move(error, jacobian, bounds):
    """Minimize CCD residual for an integer panel offset inside the rectangle."""
    low,high = bounds
    x = np.arange(low[0],high[0]+1)
    rest = error + x[:,None]*jacobian[:,0]
    y = np.clip(np.rint(-(rest@jacobian[:,1])/np.sum(jacobian[:,1]**2)),low[1],high[1]).astype(int)
    best = np.argmin(np.linalg.norm(rest+y[:,None]*jacobian[:,1],axis=1))
    return np.array([x[best],y[best]])


def common_origin(center, dmd_axes, bounds, layers, tolerance):
    """Prefer the current DMD origin, then the smallest viable integer DMD move."""
    low,high = bounds
    models = [(np.asarray(row['center_ccd_px']),np.asarray(row['response_ccd_per_panel_px']),
               np.asarray(row['move_bounds'])) for row in layers.values()]
    def reachable(targets,strict=False):
        valid = np.ones(len(targets),bool)
        for origin,jac,box in models:
            offset = (targets-origin) @ np.linalg.inv(jac).T
            rounded = np.clip(np.rint(offset),*box)
            error = origin+rounded@jac.T-targets
            good = np.linalg.norm(error,axis=1)<=tolerance
            if strict:
                valid &= good & np.all((offset>=box[0]) & (offset<=box[1]),axis=1)
                continue
            # For skew axes, nearest in panel pixels need not be nearest on the CCD.
            slack = tolerance*np.linalg.norm(np.linalg.inv(jac),axis=1)
            near = np.all((offset>=box[0]-slack)&(offset<=box[1]+slack),axis=1)
            for i in np.flatnonzero(valid & near & ~good):
                move = closest_move(origin-targets[i],jac,box)
                good[i] = np.linalg.norm(origin+jac@move-targets[i])<=tolerance
            valid &= good
        return valid
    if np.all(low<=0) and np.all(high>=0) and reachable(center[None,:])[0]:
        return [0,0]
    x = np.arange(low[0],high[0]+1)
    ys = sorted(range(low[1],high[1]+1),key=abs)
    for strict in (True,False):
        best, cost = None, np.inf
        for y in ys:
            if y*y>=cost:
                break
            xs = x[x*x+y*y<cost]
            candidates = np.column_stack((xs,np.full_like(xs,y)))
            valid = candidates[reachable(center+candidates@dmd_axes.T,strict)]
            if len(valid):
                norms = (valid**2).sum(axis=1)
                i = norms.argmin()
                best,cost = valid[i].tolist(),norms[i]
        if best is not None:
            return best
    # No common origin within tolerance. Distance to each continuous panel
    # rectangle is a lower bound for its closest integer-pixel correction.
    best = np.clip([0,0],low,high)
    def worst_error(target):
        return max(np.linalg.norm(origin-target+jac@closest_move(origin-target,jac,box))
                   for origin,jac,box in models)
    cost = (worst_error(center+dmd_axes@best),best@best)
    for y in ys:
        moves = np.column_stack((x,np.full_like(x,y)))
        targets = center+moves@dmd_axes.T
        lower = np.zeros(len(x))
        for origin,jac,box in models:
            delta = targets-origin
            panel = delta@np.linalg.inv(jac).T
            outside = np.any((panel<box[0])|(panel>box[1]),axis=1)
            if not outside.any():
                continue
            edges = []
            for axis in (0,1):
                col = jac[:,1-axis]
                for bound in box[:,axis]:
                    rest = delta[outside]-bound*jac[:,axis]
                    along = np.clip(rest@col/(col@col),*box[:,1-axis])
                    edges.append(np.linalg.norm(rest-along[:,None]*col,axis=1))
            lower[outside] = np.maximum(lower[outside],np.min(edges,axis=0))
        for i in np.argsort(lower):
            if lower[i]>cost[0]+1e-9:
                break
            rank = (worst_error(targets[i]),moves[i]@moves[i])
            if rank<cost:
                best,cost = moves[i],rank
    return best.tolist()
