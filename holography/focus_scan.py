"""Compare phase-only focus distances on the same CCD field and exposure."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import count
import json
from time import sleep

import cv2
import numpy as np

from .array_detection import candidates, regular_grid
from .diagnostics import gray_channel
from .geometry_exposure import ExposureNotReady, lock_array_exposure, verify_locked_exposure
from .sparse import generate_array
from .sparse_matching import match_layout


@dataclass
class FocusTrack:
    xy: np.ndarray = None
    distance: float = 0.
    exposure: float = None
    background: np.ndarray = None
    ids: np.ndarray = None
    alignment_retry: int = 0


def estimate_roi(config, xy, raw_shape, *, ids=None, target_um=None):
    """Rough target-plane ROI from the spots seen at the locked focus.

    Preview only: a single-frame affine fit never confirms X/Y orientation,
    never validates a calibration and is never applied or written back.
    """
    from .geometry import fit_mapping, project, roi_info
    from .geometry_limits import array_axes
    from .sparse import points
    xy = np.ascontiguousarray(xy, dtype=float)
    if config.array_count == 81:
        physical = np.stack(np.meshgrid(*array_axes(config)), axis=-1).reshape(-1, 2)
    else:
        physical = points(config)
        if ids is not None:
            physical = physical[np.asarray(ids, int)]
    if xy.shape != physical.shape or len(xy) < 6:
        raise ValueError('聚焦点阵数量与探针配置不一致。')
    _, mask = cv2.estimateAffine2D(physical, xy, method=cv2.RANSAC,
                                   ransacReprojThreshold=config.geometry_tolerance)
    if mask is None:
        raise ValueError('无法拟合聚焦点阵。')
    keep = mask.ravel().astype(bool)
    probe_extent = np.array([config.target_width_um,config.target_height_um])
    if keep.sum() < .75*config.array_count or np.any(np.ptp(physical[keep],axis=0) < .95*probe_extent):
        raise ValueError('有效点未覆盖点阵两轴，ROI 待复核。')
    matrix = fit_mapping(physical[keep], xy[keep], 'affine')
    errors = np.linalg.norm(project(matrix,physical[keep])-xy[keep],axis=1)
    if np.sqrt(np.mean(errors**2)) > config.geometry_tolerance:
        raise ValueError('点阵重投影误差超限。')
    probe = [float(config.target_width_um), float(config.target_height_um)]
    target = [float(v) for v in (target_um or probe)]
    # The probe may have been narrowed by sampling bandwidth; extrapolate the
    # outline to the requested target size and say so instead of shrinking it.
    outline = replace(config, target_width_um=target[0], target_height_um=target[1])
    info = roi_info(matrix, outline, raw_shape)
    center = project(matrix, [[0., 0.]])[0]
    estimate = dict(layer=config.mode, array_count=int(config.array_count), matched=len(xy),
                    method='affine', validated=False, preliminary=True,
                    raw_shape=list(raw_shape[:2]),
                    quad_ccd_px=info['quad'], center_ccd_px=[float(v) for v in center],
                    coverage=info['coverage'], probe_span_um=probe, target_size_um=target,
                    extrapolated=any(a > b*(1+1e-9) for a, b in zip(target, probe)))
    estimate.update(inliers=int(keep.sum()),rms_px=float(np.sqrt(np.mean(errors**2))),matrix=matrix.tolist())
    if config.array_count in (25,49) and ids is not None:
        estimate['axes_ccd_px'] = project(matrix,[[0,0],[.2*target[0],0],[0,.2*target[1]]]).tolist()
    try:
        scale = config.observation_fov_scale
        outer = roi_info(matrix, replace(outline, target_width_um=target[0]*scale,
                                         target_height_um=target[1]*scale), raw_shape)
        estimate['fov_ccd_px'] = outer['quad']
        estimate['fov_scale'] = float(scale)
    except ValueError:
        pass
    return estimate


@lru_cache(maxsize=36)
def spot_mask(radius):
    v, u = np.mgrid[-radius:radius+1, -radius:radius+1]
    disk = u*u+v*v <= radius**2
    return disk, u[disk], v[disk]


def concentration(raw, background, xy, *, track_white=None):
    """Median inverse effective spot area. In tracking mode update a copy of the centers."""
    distances = np.linalg.norm(xy[:, None]-xy, axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(1)
    radii = np.full(len(xy), int(np.clip(.4*np.median(nearest), 5, 40)))
    if track_white is not None:
        # The asymmetric corner markers are much closer than the normal pitch.
        radii = np.minimum(radii, np.maximum(5, (.4*nearest).astype(int)))
    scores = []
    image, base = gray_channel(raw), gray_channel(background)
    for i, (x, y) in enumerate(np.rint(xy).astype(int)):
        radius = radii[i]
        if not (radius<=x<image.shape[1]-radius and radius<=y<image.shape[0]-radius):
            continue
        disk, u, v = spot_mask(radius)
        area = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        patch = image[area].astype(float)-base[area]
        border = patch[~disk]
        signal = patch[disk]-np.median(border)
        power = np.maximum(signal-.1*max(0.,signal.max()), 0)
        total = power.sum()
        if total <= 0:
            continue
        if track_white is not None:
            if signal.max() < max(.02*track_white, 5*border.std()):
                continue
            dx, dy = np.dot(u, power)/total, np.dot(v, power)/total
            if dx*dx+dy*dy > (.65*radius)**2:
                continue
            xy[i] = x+dx, y+dy
        scores.append(np.sum(power**2)/total**2)
    if len(scores)<.75*len(xy):
        raise ValueError('有效光斑不足，无法比较聚焦程度。')
    return float(np.median(scores))


def focus_changed(raw, background, centers, white, reference):
    """Compare a fresh frame to the fixed lock, so slow motion accumulates."""
    if raw.shape != background.shape or raw.dtype != background.dtype:
        raise ValueError('相机格式已变化，请重新开始聚焦测试。')
    xy = centers.copy()
    try:
        score = concentration(raw, background, xy, track_white=white)
    except ValueError:
        return True
    shift = np.median(np.linalg.norm(xy-centers, axis=1))
    return abs(score-reference) > .12*reference or shift >= 2.


def scan_focus(config, job, root, capture, emit, *, rpc=None):
    """Calibration returns a distance once. The standalone test holds until cancelled."""
    testing = job.get('focus_only', False)
    key = config.mode
    field = key+'_distance_mm'
    start = getattr(config, field)
    path = root/'focus_scan.json'
    root.mkdir(parents=True, exist_ok=True)
    direct = replace(config, array_mode='direct')

    @lru_cache(maxsize=24 if testing else 1)
    def phase(distance):
        image = generate_array(replace(direct, **{field:distance}))
        pad = np.subtract(config.array_shape(key), image.shape)
        return np.pad(image, [(n//2, n-n//2) for n in pad]) if pad.any() else image

    aligning = config.operation == 'alignment'
    track = FocusTrack() if testing or aligning else None
    for cycle in count(1):
        try:
            report = scan_round(config, job, root, capture, emit, phase, track)
        except ExposureNotReady as exc:
            if not testing and not aligning:
                raise
            report = dict(layer=key, initial_mm=start, selected_mm=None, warning=str(exc), samples=[])
        selected = report['selected_mm']
        if testing:
            report['cycle'] = cycle
            if selected is None:
                # Retry a lost lock nearby. After an empty sweep, interleave the
                # next coarse grid so a narrow focus between probes is not skipped.
                retry = track.distance if report.get('tracking') else 0.
                if not track.distance and report.get('samples') and not any('score' in r for r in report['samples']):
                    retry = min(config.focus_bounds()[1], start+config.focus_coarse_step_mm/2)
                track = FocusTrack(distance=retry)
                report.update(passed=False, error_mm=None, tolerance_mm=config.focus_tolerance_mm)
                report.setdefault('warning', '未识别到点阵，请调整光路或曝光')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)
        if not testing:
            if aligning and track.alignment_retry < 2 and (selected is None or report.get('warning')):
                ranked = [r for r in report['samples'] if r.get('score',0)>0]
                if ranked and cycle == 1:
                    track = FocusTrack(alignment_retry=1,distance=max(ranked,key=lambda r:r['score'])['distance_mm'])
                    emit('log',message=f'{key.upper()} 焦点待复核，从 {track.distance:g} mm 附近重新精扫。')
                else:
                    track = FocusTrack(alignment_retry=2,distance=min(config.focus_bounds()[1],start+config.focus_coarse_step_mm/2))
                    emit('log',message=f'{key.upper()} 焦点待复核，重新搜索配置范围。')
                continue
            if selected is None:
                raise ValueError(f'{key.upper()} 聚焦未确认：'+(report.get('warning') or '扫描范围内未找到可匹配的点阵，请核对初始距离和曝光。'))
            if aligning and report.get('warning'):
                raise ValueError(f'{key.upper()} 聚焦未确认：'+report['warning'])
            if aligning:
                emit('log', message=f'{key.upper()} 理论 {start:.3f} mm，实测聚焦 {selected:.3f} mm，偏差 {selected-start:+.3f} mm。')
            emit('log', message=f'{key.upper()} 扫描选用 {selected:g} mm，接下来验证正式点阵。')
            if not aligning and abs(selected-start) >= start*.0999:
                emit('log', message='最佳样本在扫描边界，建议核对初始距离。')
            return replace(config, **{field:selected})
        if selected is None:
            emit('focus_repeat', cycle=cycle, selected_mm=None, warning=report['warning'], tracking=False)
            if not report.get('tracking'):
                sleep(1)
            continue

        # The GUI samples the unchanged SLM in memory. No phase uploads or frame
        # files while stationary. Its reply resumes the search only after motion.
        reply = rpc(dict(request_type='focus_hold', centers=track.xy.tolist(),
                         white=config.camera_white, report=report))
        if reply.get('error'):
            raise ValueError(reply['error'])
        emit('focus_repeat', cycle=cycle, selected_mm=selected, error_mm=report['error_mm'],
             warning='光斑变化，正在重新聚焦', tracking=True)


def scan_round(config, job, root, capture, emit, phase, track=None):
    """Compare fresh samples at one exposure. Only standalone tests retain a track."""
    key = config.mode
    start = getattr(config, key+'_distance_mm')
    tracking = track is not None and track.xy is not None
    low, high = config.focus_bounds() if track is not None else (.9*start, 1.1*start)
    if tracking:
        exposure = actual = track.exposure
        background = track.background
    else:
        def preflight(image, name, value):
            return capture(image, 'exposure_focus_'+name, value)
        probe = track.distance if track and track.distance else start
        exposure = lock_array_exposure(config, job, root, preflight, [phase(probe)], emit)
        background, actual = capture(np.zeros_like(phase(start)), 'focus_background', exposure)
        verify_locked_exposure(exposure, actual)
    records = []
    seen = set()
    winner = best_xy = best_ids = None
    scores = {}

    def sample(distance):
        nonlocal winner, best_xy, best_ids
        distance = round(max(low, min(high, distance)), 3)
        if not .1 <= distance <= 10000 or distance in seen:
            return
        seen.add(distance)
        if track is not None:
            emit('focus_sample', distance_mm=distance, best_mm=winner and winner['distance_mm'])
        # Bound raw-frame storage even with very fine steps and a wide search.
        slot = len(records)
        if track is not None and slot >= 8:
            records[slot-8].pop('capture')
            slot %= 8
        row = {'distance_mm':distance, 'capture':f'focus_{slot+1:02d}'}
        records.append(row)
        try:
            image = phase(distance)
        except ValueError as exc:
            row['error'] = str(exc)
            return
        raw, value = capture(image, row['capture'], exposure)
        verify_locked_exposure(actual, value)
        try:
            if tracking or (track is not None and best_xy is not None):
                if raw.shape != background.shape or raw.dtype != background.dtype:
                    raise ValueError('相机格式已变化')
                xy = (best_xy if best_xy is not None else track.xy).copy()
                ids = best_ids if best_xy is not None else track.ids
            else:
                camera = candidates(raw, background, None, config)
                if config.array_count == 81:
                    xy = regular_grid(camera).reshape(-1, 2)
                    ids = None
                else:
                    _, _, ids, xy, _ = match_layout(config, camera)
                xy = xy.astype(float, copy=False)
            score = concentration(raw, background, xy, track_white=config.camera_white if track else None)
            row.update(matched=len(xy), score=score*len(xy)/config.array_count)
            scores[distance] = row['score']
            if winner is None or row['score'] > winner['score']:
                winner, best_xy, best_ids = row, xy, ids
            emit('log', message=f"{key.upper()} {distance:g} mm，匹配 {len(xy)} 点，集中度评分 {row['score']:.4f}。")
        except ValueError as exc:
            row['error'] = str(exc)
            emit('log', message=f'{key.upper()} {distance:g} mm，跳过：{exc}')

    if track is None:
        # Single-SLM geometry uses its original five probes.
        for offset in (0, -5, 5, -10, 10):
            sample(start*(1+offset/100))
        if winner:
            middle = winner['distance_mm']
            for delta in (-start*.025, start*.025):
                sample(middle+delta)
        return dict(layer=key, initial_mm=start, selected_mm=winner and winner['distance_mm'],
                    exposure_us=actual, samples=records)

    coarse = config.focus_coarse_step_mm
    retry = track.alignment_retry
    fine = min(coarse, config.focus_fine_step_mm)
    center = track.distance or start
    if retry == 1 and track.distance:
        radius = coarse
        coarse = max(fine,coarse/4)
        low,high = max(low,round(center-radius,3)),min(high,round(center+radius,3))
    sample(center)
    if not tracking:
        # As soon as the array is visible, stay near it. On a flat, defocused
        # plateau continue outwards until there is a direction to follow.
        for n in count(1):
            if retry < 2 and winner and center not in scores:
                break
            sample(center-n*coarse)
            if retry < 2 and winner and center not in scores:
                break
            sample(center+n*coarse)
            if low in seen and high in seen:
                break
            if retry < 2 and winner and (len(scores)<len(records) or min(scores.values()) < .995*winner['score']):
                break

    step = min(coarse, max(2*fine, coarse/4)) if tracking else coarse
    expanding = tracking
    while winner:
        middle = winner['distance_mm']
        sample(middle-step)
        sample(middle+step)
        if winner['distance_mm'] != middle:
            if expanding:
                step = min(coarse, step*2)
            continue
        if step <= fine:
            break
        expanding = False
        step = fine if step <= 2.5*fine else step/2

    if winner:
        # Fit effective area, not intensity. Only an actually tested phase can win.
        z = winner['distance_mm']
        left, right = scores.get(round(z-step,3)), scores.get(round(z+step,3))
        if left and right:
            a, b, c = 1/left, 1/winner['score'], 1/right
            if a+c > 2*b:
                sample(z+.5*step*(a-c)/(a+c-2*b))

    selected = winner and winner['distance_mm']
    report = dict(layer=key, initial_mm=start, selected_mm=selected, exposure_us=actual, samples=records,
                  tracking=tracking, step_mm=step, bounds_mm=[low, high], coarse_step_mm=coarse)
    if not winner:
        return report
    flat = len(scores)>1 and min(scores.values()) >= .995*winner['score']
    if tracking and flat:
        # A large axial move can leave all local probes on the same blur plateau.
        report.update(selected_mm=None, warning='局部清晰度无明显变化，扩大搜索范围')
        return report
    # The last trial is usually off focus. Always redisplay and measure the
    # chosen phase before claiming a lock, even outside the target tolerance.
    emit('focus_sample', distance_mm=selected, best_mm=selected)
    peak = winner['score']*config.array_count/winner['matched']
    aligning = config.operation == 'alignment'
    def verify_focus():
        good = 0
        for _ in range(3 if aligning or (job or {}).get('focus_only') else 1):
            raw,value = capture(phase(selected),'focus_hold',exposure)
            verify_locked_exposure(actual,value)
            xy = best_xy.copy()
            try:
                reference = concentration(raw,background,xy,track_white=config.camera_white)
            except ValueError:
                continue
            if abs(reference-peak)<=.1*peak:
                good += 1
                if good >= (2 if aligning else 1):
                    return raw,xy,reference
        return None

    held = verify_focus()
    if held is None and aligning and config.geometry_auto_exposure:
        emit('log',message=f'{key.upper()} 在 {selected:g} mm 保持焦距，重新测光并复拍。')
        camera = dict(job['hardware']['camera'],exposure=actual)
        retry_job = dict(job,hardware=dict(job['hardware'],camera=camera))
        exposure = lock_array_exposure(config,retry_job,root,
            lambda img,name,v:capture(img,'exposure_verify_'+name,v),[phase(selected)],emit)
        background,actual = capture(np.zeros_like(phase(selected)),'focus_background',exposure)
        verify_locked_exposure(exposure,actual)
        report['exposure_us'] = actual
        held = verify_focus()
    if held is None:
        report.update(selected_mm=None, warning='最佳光斑复拍不稳定')
        return report
    raw,best_xy,reference = held
    warning = ''
    if selected in (low, high):
        warning = '最佳点在扫描边界，请核对扫描范围'
    elif not all(any(0 < sign*(z-selected) <= step+.001 for z in scores) for sign in (-1,1)):
        warning = '峰值两侧有效样本不足，暂留最佳光斑'
    elif flat or any(score == winner['score'] and abs(z-selected)>step+.001 for z,score in scores.items()):
        warning = '清晰度变化过小，距离待确认'
    track.xy, track.distance, track.ids = best_xy, selected, best_ids
    track.background, track.exposure = background, actual
    error = round(selected-start, 3)
    report.update(error_mm=error, tolerance_mm=config.focus_tolerance_mm, warning=warning,
                  reference_score=reference, passed=not warning and abs(error)<config.focus_tolerance_mm)
    def held_roi():
        # Re-identify IDs in the held frame; tracking centroids are for focus scoring.
        camera = candidates(raw,background,None,config)
        if config.array_count == 81:
            final_xy, final_ids = regular_grid(camera).reshape(-1,2), None
        else:
            _, _, final_ids, final_xy, _ = match_layout(config,camera)
        return estimate_roi(config, final_xy, raw.shape[:2], ids=final_ids,
                            target_um=(job or {}).get('focus_target_um'))
    for attempt in range(2):
        try:
            estimate = held_roi()
            estimate['distance_mm'] = selected
            report['roi_estimate'] = estimate
            break
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            if attempt or not ((job or {}).get('focus_only') and key=='slm2'):
                report['roi_warning'] = str(exc)
                break
        emit('log',message='SLM2 保持最佳焦距，复核曝光并重拍 ROI。')
        if config.geometry_auto_exposure:
            camera = dict(job['hardware']['camera'],exposure=actual)
            retry_job = dict(job,hardware=dict(job['hardware'],camera=camera))
            try:
                exposure = lock_array_exposure(config,retry_job,root,
                    lambda img,name,v:capture(img,'exposure_focus_roi_'+name,v),[phase(selected)],emit)
            except ExposureNotReady as exc:
                # Return the camera to the previous lock after an unsuccessful preflight.
                raw,value = capture(phase(selected),'focus_hold',actual)
                verify_locked_exposure(actual,value)
                report['roi_warning'] = str(exc)
                break
        background,actual = capture(np.zeros_like(phase(selected)),
                                    'focus_background',exposure)
        verify_locked_exposure(exposure,actual)
        raw,value = capture(phase(selected),'focus_hold',exposure)
        verify_locked_exposure(actual,value)
        try:
            xy = best_xy.copy()
            reference = concentration(raw,background,xy,track_white=config.camera_white)
        except ValueError as exc:
            # A failed ROI retake is not evidence of motion. Resume the existing
            # focus monitor at its verified exposure and let it confirm any drift.
            if actual != track.exposure:
                track.background,value = capture(np.zeros_like(phase(selected)),'focus_background',track.exposure)
                verify_locked_exposure(track.exposure,value)
                _,value = capture(phase(selected),'focus_hold',track.exposure)
                verify_locked_exposure(track.exposure,value)
            else:
                track.background = background
            report['roi_warning'] = str(exc)
            break
        track.xy,track.exposure,track.background = xy,actual,background
        report.update(reference_score=reference,exposure_us=actual)
    return report
