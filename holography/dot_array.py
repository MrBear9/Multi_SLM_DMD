"""Single-SLM focal array calibration in target-plane micrometres."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .diagnostics import save_capture_preview
from .geometry import fit_mapping, project, roi_info, signature, validate_profile
from .array_detection import candidates, detect
from .acquisition import load_capture
from .geometry_exposure import ExposureNotReady, lock_array_exposure, verify_locked_exposure
from .sparse import generate_array
from .geometry_limits import array_axes as axes
from .probe_phase import array_phase


def orientations(grid):
    for flip in (grid, grid[:,::-1]):
        for k in range(4):
            yield np.rot90(flip,k).reshape(-1,2)


def solve(config, grids):
    physical = [np.stack(np.meshgrid(*axes(config,s)),axis=-1).reshape(-1,2) for s in (False,True)]
    r,c = np.indices((9,9)).reshape(2,-1)
    train = (r>0)&(r<8)&(c>0)&(c<8)
    anchors = np.isin(r,[2,6]) & np.isin(c,[2,6])
    trials = []
    for first in orientations(grids[0]):
        matrix = fit_mapping(physical[0][train],first[train],config.geometry_mapping)
        predicted = project(matrix,physical[1])
        for second in orientations(grids[1]):
            difference = np.linalg.norm(second-predicted, axis=1)
            trials.append((np.sqrt(np.mean(difference[anchors]**2)), matrix, first, second))
    trials.sort(key=lambda v:v[0])
    error,matrix,first,second = trials[0]
    if error > config.geometry_tolerance or trials[1][0]-error <= config.geometry_tolerance:
        raise ValueError('第二幅点阵未能唯一确认 X/Y 方向。请检查是否刷新相位、光路漂移或点间距过小。')
    err1,err2 = [np.linalg.norm(project(matrix,p)-q,axis=1) for p,q in zip(physical,(first,second))]
    return matrix, err1[train], np.r_[err1[~train],err2[~anchors]], physical, (first,second)


def run_array(job, config, rpc, emit):
    key = config.mode
    root = Path(job['output'])
    sparse = config.array_count != 81
    from .sparse_matching import solve_sparse
    def capture(pattern, name, exposure_us):
        folder = root/'captures'/name
        folder.mkdir(parents=True,exist_ok=True)
        path, raw_path = folder/(key+'.png'), folder/'raw.npy'
        Image.fromarray(pattern).save(path)
        payload = dict(paths={key:str(path)},capture_path=str(raw_path))
        if name.startswith('exposure_'):
            payload['probe_roi'] = config.geometry_search_roi
        if exposure_us is not None:
            payload['exposure_us'] = exposure_us
        result = rpc(payload)
        if result.get('error'):
            raise ValueError(result['error'])
        raw = load_capture(result, config)
        if Path(result['path']) != raw_path:
            np.save(raw_path,raw)
        if not job.get('focus_only'):
            save_capture_preview(folder,raw,config.camera_white)
            emit('preview',kind='camera_raw',path=str(raw_path))
        actual = result.get('exposure_us')
        if not name.startswith('exposure_'):
            verify_locked_exposure(exposure_us,actual)
            if job.get('focus_only') and result.get('saturated_fraction', 0.) >= .001:
                raise ExposureNotReady('点阵过曝，重新检查曝光和光路')
        return raw,actual

    if config.array_focus_scan:
        from .focus_scan import scan_focus
        scan = scan_focus(config, job, root/'focus', capture, emit)
        if job.get('focus_only'):
            return scan
        config = scan
    patterns = []
    for index, name in enumerate(('array', 'direction')):
        def progress(event, **data):
            if event == 'progress':
                emit(event, value=30*index+round(.3*data['value']),
                     message=f'第 {index+1} 幅 '+data['message'])
        patterns.append(generate_array(config, root/name, progress, shifted=bool(index)))

    exposure = lock_array_exposure(config,job,root,capture,patterns,emit)
    if exposure is not None:
        emit('geometry_exposure_locked',exposure_us=exposure)
    background,_ = capture(np.zeros_like(patterns[0]),'background',exposure)
    grids = []
    for i, pattern in enumerate(patterns):
        label = ('array','direction')[i]
        raw,_ = capture(pattern,label,exposure)
        if raw.shape != background.shape:
            raise ValueError('点阵采集期间相机尺寸发生变化。')
        folder = root/'captures'/label
        extract = candidates if sparse else detect
        grids.append(extract(raw, background, folder, config))
        emit('progress', value=75+15*i if config.array_mode != 'direct' else 45*(i+1), message=f'已提取第 {i+1} 幅点阵候选。')
    details = {}
    if sparse:
        solution = solve_sparse(config, grids, details)
        method = '四角标记' if details['orientation_source'] == 'corner_markers' else '整幅点集（角标未通过）'
        emit('log', message='方向定位方式：'+method)
    else:
        solution = solve(config, grids)
    matrix,training,validation,physical,measured = solution
    roi = roi_info(matrix,config,raw.shape)
    passed = max(training.max(),validation.max()) <= config.geometry_tolerance and roi['coverage'] >= .99999
    profile = dict(schema=1,array_mode=config.array_mode,locked_exposure_us=exposure,
                   array_count=config.array_count,probe_shape=list(patterns[0].shape),kind='holography_geometry',method='dot_array',validated=bool(passed),
                   matrix=matrix.tolist(),hardware=job.get('hardware'),signature=signature(config),
                   raw_shape=list(raw.shape[:2]),roi=roi,training_errors_px=training.tolist(),
                   validation_errors_px=validation.tolist(),target_validation={'passed':bool(passed)},
                   physical_um=[p.tolist() for p in physical],camera_px=[p.tolist() for p in measured])
    if config.array_focus_scan:
        profile['focus_distance_mm'] = getattr(config, key+'_distance_mm')
    if sparse:
        from .sparse_matching import save_matches
        for i, label in enumerate(('array', 'direction')):
            save_matches(root/'captures'/label, config, matrix, raw.shape,
                         physical[i], measured[i], bool(i))
        profile.update(**details,
                       validation_rms_px=float(np.sqrt(np.mean(validation**2))))
    path = root/'geometry.json'
    path.write_text(json.dumps(profile,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if not passed:
        raise ValueError(f'点阵误差或覆盖未通过：验证最大 {validation.max():.2f} px，拟合最大 {training.max():.2f} px，覆盖 {roi["coverage"]:.1%}。详见 geometry.json。')
    validate_profile(profile,config)
    emit('result',path=str(path),message=f'{config.array_count} 点标定完成，验证 {len(validation)} 点，最大误差 {validation.max():.2f} px。请核对后应用。')
    return profile
