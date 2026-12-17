"""Compare phase-only focus distances on the same CCD field and exposure."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import count
import json
from time import sleep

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
    step: float = 0.
    exposure: float = None
    background: np.ndarray = None
    age: int = 0


def concentration(raw, background, xy, *, track_white=None):
    """Median inverse effective spot area. In tracking mode update a copy of the centers."""
    distances = np.linalg.norm(xy[:, None]-xy, axis=2)
    np.fill_diagonal(distances, np.inf)
    radius = int(np.clip(.4*np.median(distances.min(1)), 5, 40))
    v, u = np.mgrid[-radius:radius+1, -radius:radius+1]
    r2 = u*u+v*v
    disk = r2 <= radius**2
    scores = []
    image, base = gray_channel(raw), gray_channel(background)
    for i, (x, y) in enumerate(np.rint(xy).astype(int)):
        if not (radius<=x<image.shape[1]-radius and radius<=y<image.shape[0]-radius):
            continue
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
            dx, dy = np.dot(u[disk], power)/total, np.dot(v[disk], power)/total
            if dx*dx+dy*dy > (.65*radius)**2:
                continue
            xy[i] = x+dx, y+dy
        scores.append(np.sum(power**2)/total**2)
    if len(scores)<.75*len(xy):
        raise ValueError('有效光斑不足，无法比较聚焦程度。')
    return float(np.median(scores))


def scan_focus(config, job, root, capture, emit):
    """Calibration scans once. A standalone test owns the hardware until it passes or is stopped."""
    testing = job.get('focus_only', False)
    key = config.mode
    field = key+'_distance_mm'
    start = getattr(config, field)
    path = root/'focus_scan.json'
    root.mkdir(parents=True, exist_ok=True)
    direct = replace(config, array_mode='direct')

    # The phase depends only on the fixed test settings and trial distance.
    # Never reuse a CCD measurement across rounds.
    @lru_cache(maxsize=24 if testing else 1)
    def phase(distance):
        image = generate_array(replace(direct, **{field:distance}))
        pad = np.subtract(config.array_shape(key), image.shape)
        return np.pad(image, [(n//2, n-n//2) for n in pad]) if pad.any() else image

    track = FocusTrack() if testing else None
    streak = 0
    for cycle in count(1):
        try:
            report = scan_round(config, job, root, capture, emit, phase, track)
        except ExposureNotReady as exc:
            if not testing:
                raise
            report = dict(layer=key, initial_mm=start, selected_mm=None, warning=str(exc), samples=[])
        selected = report['selected_mm']
        if testing:
            report['cycle'] = cycle
            if selected is None:
                # On loss, expand from the last lock once, then retry from the target.
                track = FocusTrack(distance=track.distance if report.get('tracking') else 0.)
                report.update(passed=False, error_mm=None, tolerance_mm=config.focus_tolerance_mm)
                report.setdefault('warning', '未识别到点阵，请调整光路或曝光')
            streak = streak+1 if report['passed'] else 0
            report['passed'] = streak >= 2
            if streak == 1:
                report['warning'] = '已进入误差范围，正在复核'
        # Reuse the same capture slots and keep the last complete report on cancellation.
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)
        if not testing:
            if selected is None:
                raise ValueError(f'{key.upper()} 扫描范围内未找到可匹配的点阵，请核对初始距离和曝光。')
            emit('log', message=f'{key.upper()} 扫描选用 {selected:g} mm，接下来验证正式点阵。')
            if abs(selected-start) >= start*.0999:
                emit('log', message='最佳样本在扫描边界，建议核对初始距离。')
            return replace(config, **{field:selected})
        if report['passed']:
            emit('result', path=str(path), message=f"{key.upper()} 第 {cycle} 轮达标，聚焦 {selected:g} mm，误差 {report['error_mm']:+g} mm。")
            return report
        emit('focus_repeat', cycle=cycle, selected_mm=selected, error_mm=report['error_mm'],
             warning=report['warning'], tracking=track.xy is not None)
        if selected is None and not report.get('tracking'):
            sleep(1)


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
        exposure = lock_array_exposure(config, job, root, preflight, [phase(start)], emit)
    if not tracking or track.age >= 10:
        background, actual = capture(np.zeros_like(phase(start)), 'focus_background', exposure)
        verify_locked_exposure(exposure, actual)
        if track is not None:
            track.age = 0
    records = []
    seen = set()
    winner = best_xy = None
    runner_up = 0.

    def bracketed(interval):
        peak = winner['distance_mm']
        return all(any('score' in r and 0 < side*(r['distance_mm']-peak) <= interval+.001
                       for r in records) for side in (-1, 1))

    def sample(distance):
        nonlocal winner, best_xy, runner_up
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
            if tracking:
                if raw.shape != background.shape or raw.dtype != background.dtype:
                    raise ValueError('相机格式已变化')
                xy = track.xy.copy()
                score = concentration(raw, background, xy, track_white=config.camera_white)
            else:
                camera = candidates(raw, background, None, config)
                if config.array_count == 81:
                    xy = regular_grid(camera).reshape(-1, 2)
                else:
                    _, _, _, xy, _ = match_layout(config, camera)
                score = concentration(raw, background, xy)
            row.update(matched=len(xy), score=score*len(xy)/config.array_count)
            if winner is None or row['score'] > winner['score']:
                runner_up = winner['score'] if winner else 0.
                winner, best_xy = row, xy
            else:
                runner_up = max(runner_up, row['score'])
            emit('log', message=f"{key.upper()} {distance:g} mm，匹配 {len(xy)} 点，集中度评分 {row['score']:.4f}。")
        except ValueError as exc:
            row['error'] = str(exc)
            emit('log', message=f'{key.upper()} {distance:g} mm，跳过：{exc}')

    tolerance = config.focus_tolerance_mm
    step = start*.025
    if tracking:
        step = track.step/2 if track.step > tolerance/2 else track.step
        for direction in (0, -1, 1):
            sample(track.distance + direction*step)
            if 'error' in records[-1]:
                break
        # If the peak moved one step, bracket it with just one extra frame.
        if len(records) == 3 and 'error' not in records[-1] and winner['distance_mm'] != track.distance:
            sample(2*winner['distance_mm'] - track.distance)
    else:
        if track is None:
            # Geometry and alignment retain the original five fixed probes.
            for offset in (0, -5, 5, -10, 10):
                sample(start*(1+offset/100))
        else:
            center = track.distance or start
            coarse = config.focus_coarse_step_mm
            sample(center)
            for n in count(1):
                sample(center-n*coarse)
                sample(center+n*coarse)
                if low in seen and high in seen:
                    break
                # Only stop early for a distinct peak bracketed by valid neighbors.
                if winner and winner['score'] > 1.02*runner_up and bracketed(coarse):
                    break
            step = min(coarse, start-low, high-start)/2
        if winner:
            middle = winner['distance_mm']
            if track is not None and middle in (low, high):
                # A clipped last interval can be shorter than the nominal step.
                step = min(abs(z-middle) for z in seen if z != middle)/2
            for delta in (-step, step):
                sample(middle+delta)
    if track is not None and winner:
        tied = [r['distance_mm'] for r in records if r.get('score') == winner['score']]
        if len(tied) == 2 and abs(tied[0]-tied[1]) <= step+.001:
            # An exactly halfway peak otherwise gives the same tie on every rescan.
            sample(sum(tied)/2)
            step /= 2
    selected = winner['distance_mm'] if winner else None
    report = dict(layer=key, initial_mm=start, selected_mm=selected, exposure_us=actual, samples=records)
    if track is None:
        return report
    report.update(tracking=tracking, step_mm=step, bounds_mm=[low, high],
                  coarse_step_mm=config.focus_coarse_step_mm)
    if winner:
        error = round(selected-start, 3)
        warning = ''
        if tracking and any('error' in r for r in records):
            warning = '局部点阵丢失'
        elif selected in (low, high):
            warning = '最佳点在扫描边界，请核对目标距离'
        elif winner['score'] == runner_up:
            warning = '未找到唯一的清晰度峰值'
        elif not bracketed(step):
            warning = '峰值两侧有效样本不足'
        if warning:
            track.xy = None
            if tracking:
                report.update(selected_mm=None, warning=warning+'，重新全范围搜索')
                return report
        else:
            track.xy = best_xy.astype(float, copy=False)
            track.distance, track.step = selected, step
            track.background, track.exposure = background, actual
            track.age += 1
        report.update(error_mm=error, tolerance_mm=tolerance, warning=warning,
                      passed=not warning and step <= tolerance/2 and abs(error) < tolerance)
    return report
