"""Measure relative illumination on a panel from locally applied blazed gratings."""
import json

import cv2
import numpy as np
from PIL import Image

from .diagnostics import gray_channel
from .lut import phase_to_gray


def scan_plan(config, hardware, key):
    display = hardware['displays'][key]
    pw, ph = display['width'], display['height']
    height, width = config.shape(key)
    settings = hardware['settings']
    # Match the GUI's expanded, clockwise nearest-neighbour aperture. Flips
    # leave the support of a uniformly filled rectangle unchanged.
    angle = settings.get(key+'RotationSpinBox', 0)
    mask = np.asarray(Image.new('L', (width, height), 1).rotate(-angle, expand=True))
    mh, mw = mask.shape
    origin = np.array([(pw-mw)//2 + settings[key+'OffsetXSpinBox'],
                       (ph-mh)//2 + settings[key+'OffsetYSpinBox']])
    lower = np.maximum(0, origin-config.align_limit)
    upper = np.minimum([pw-mw, ph-mh], origin+config.align_limit)
    if np.any(upper < lower):
        raise ValueError(f'{key.upper()} 在允许补偿范围内无法完整容纳有效区，请检查旋转、初始偏移或有效区大小。')
    n = config.align_scan_count
    x = np.rint(np.linspace(lower[0],upper[0]+mw,n+1)).astype(int)
    y = np.rint(np.linspace(lower[1],upper[1]+mh,n+1)).astype(int)
    if min(np.diff(x).min(),np.diff(y).min()) < 16:
        raise ValueError('扫描小块不足 16 px，请减少每轴分区数或增大有效区。')
    return (pw,ph), origin, mask, x, y


def response(frame, background, threshold, white):
    if frame.shape != background.shape:
        raise ValueError('照明扫描期间相机尺寸发生变化。')
    frame = gray_channel(frame).astype(np.float32)
    diff = frame - gray_channel(background).astype(np.float32)
    diff -= np.median(diff)
    diff = cv2.blur(diff,(3,3))
    pos = np.maximum(diff-threshold,0)
    if np.count_nonzero((frame >= white) & (pos > 0)) > 0.02 * max(1,np.count_nonzero(pos)):
        raise ValueError('扫描衍射信号饱和，请降低固定曝光后重测。')
    return float(pos.sum(dtype=np.float64))


def scan_layer(config, hardware, key, folder, background, noise_frame, capture_tile):
    size, origin, mask, xs, ys = scan_plan(config,hardware,key)
    noise = gray_channel(noise_frame).astype(np.float32)-gray_channel(background).astype(np.float32)
    noise -= np.median(noise)
    threshold = max(0.5, float(np.percentile(cv2.blur(noise,(3,3)),99.9)))
    noise_sum = response(noise_frame,background,threshold,config.camera_white)
    n = config.align_scan_count
    scores = np.zeros((n,n))
    folder.mkdir(parents=True,exist_ok=True)
    table = dict(panel_size=size, x_edges=xs.tolist(), y_edges=ys.tolist(),
                 original_top_left=origin.tolist(), noise_sum=noise_sum)
    out = folder/'illumination.json'
    # The phase grating has the same native pitch and phase depth at every cell.
    ramp = phase_to_gray(np.arange(size[0])*2*np.pi/8,config,key)
    for iy,(y,yy) in enumerate(zip(ys,ys[1:])):
        for ix,(x,xx) in enumerate(zip(xs,xs[1:])):
            phase = np.zeros(size[::-1],np.uint8)
            phase[y:yy,x:xx] = ramp[x:xx]
            image = capture_tile(f'{key}_scan_{iy:02d}_{ix:02d}',phase)
            signal = response(image,background,threshold,config.camera_white)
            scores[iy,ix] = max(0,signal-noise_sum)/((xx-x)*(yy-y))
        out.write_text(json.dumps(dict(table,completed_rows=iy+1,response=scores[:iy+1].tolist()),indent=2),encoding='utf-8')
    # Positive signal must exceed repeated-flat noise on more than a single tile.
    minimum = max(9*threshold,3*noise_sum)
    if np.count_nonzero(scores*np.outer(np.diff(ys),np.diff(xs)) > minimum) < 2:
        raise ValueError(f'{key.upper()} 未测出可靠的局部光栅响应，请检查照明、衍射级是否入镜和固定曝光。')
    # Estimate the integral under the *whole* oriented aperture at each feasible
    # top-left position. Display-space coordinates already include prior offsets.
    cx,cy = (xs[:-1]+xs[1:]-1)/2,(ys[:-1]+ys[1:]-1)/2
    # A tile average represents its centre. Carry its measured slope across
    # the outer half-cell; a constant rim biases the optimum towards an edge.
    extended = np.pad(scores,1,mode='reflect',reflect_type='odd').astype(np.float32)
    def coordinates(edges,centres):
        knots = np.r_[2*centres[0]-centres[1],centres,2*centres[-1]-centres[-2]]
        return np.interp(np.arange(edges[0],edges[-1]),knots,np.arange(n+2)).astype(np.float32)
    xx,yy = coordinates(xs,cx),coordinates(ys,cy)
    mx,my = np.meshgrid(xx,yy)
    field = np.maximum(cv2.remap(extended,mx,my,cv2.INTER_LINEAR),0.)
    quality = cv2.matchTemplate(field,mask.astype(np.float32),cv2.TM_CCORR)
    peak = float(quality.max())
    if peak <= 0:
        raise ValueError(f'{key.upper()} 没有可用的照明覆盖。')
    quality /= peak
    # Uniform response gives no reason to move. For a localized maximum,
    # choose the middle of the best connected plateau, never between two lobes.
    best = (quality >= .999).astype(np.uint8)
    if best.all():
        top = np.clip(origin-[xs[0],ys[0]], [0,0], np.array(quality.shape[::-1])-1)
    else:
        count, _ = cv2.connectedComponents(best)
        if count != 2:
            raise ValueError(f'{key.upper()} 发现多个分离的最佳位置，请缩小搜索范围或检查杂散光。')
        ytop,xtop = np.nonzero(best)
        i = np.argmin((xtop-xtop.mean())**2+(ytop-ytop.mean())**2)
        top = np.array([xtop[i],ytop[i]])
    delta = (top+[xs[0],ys[0]]-origin).astype(int).tolist()
    table.update(response=scores.tolist(),coarse_delta_px=delta,relative_to_original_px=True)
    out.write_text(json.dumps(table,indent=2),encoding='utf-8')
    heat = cv2.resize(np.uint8(255*scores/scores.max()),(320,320),interpolation=cv2.INTER_NEAREST)
    Image.fromarray(heat).save(folder/'response.png')
    def coverage(shift):
        x,y = origin+shift-[xs[0],ys[0]]
        if not (0 <= x < quality.shape[1] and 0 <= y < quality.shape[0]):
            return 0.
        return float(quality[y,x])
    return delta, coverage
