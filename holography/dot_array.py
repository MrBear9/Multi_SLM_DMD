"""Single-SLM focal array calibration in target-plane micrometres."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .diagnostics import save_capture_preview
from .geometry import fit_mapping, project, roi_info, signature, validate_profile
from .array_detection import candidates, detect
from .acquisition import load_capture
from .geometry_exposure import ExposureNotReady, lock_array_exposure, verify_locked_exposure
from .sparse import generate_array, points
from .sparse_matching import alignment_points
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


def staged_solution(config, fine, matrix, grid):
    """Only the measured 49-point correspondences determine the final matrix."""
    matrix = np.asarray(matrix)
    keep = np.isfinite(fine).all(axis=1)
    fitted = points(replace(config,array_count=49))[keep]
    measured = fine[keep]
    training = np.linalg.norm(project(matrix,fitted)-measured,axis=1)
    held = np.stack(np.meshgrid(*axes(config)),axis=-1).reshape(-1,2)
    predicted = project(matrix,held)
    # Order the independent grid using the measured axes. Never refit or recenter it.
    ordered = min(orientations(grid),key=lambda xy:np.sum((predicted-xy)**2))
    errors = np.linalg.norm(predicted-ordered,axis=1)
    if errors.max() > config.geometry_tolerance:
        raise ValueError(f'9×9 独立验证未通过，最大误差 {errors.max():.2f} px，限值 {config.geometry_tolerance:g} px。')
    return matrix,training,errors,(fitted,held),(measured,ordered)


def staged_details(coarse):
    return dict(stages=[25,49,81],coarse=coarse,orientation_source='coarse_25')


def array_profile(config, hardware, shape, solution, details, exposure, target=None):
    matrix,training,validation,physical,measured = solution
    target = target or config
    distance = config.mode+'_distance_mm'
    target = replace(target, **{distance:getattr(config,distance)})
    roi = roi_info(matrix,target,shape)
    passed = max(training.max(),validation.max()) <= config.geometry_tolerance and roi['coverage'] >= .99999
    profile = dict(schema=1,array_mode=config.array_mode,locked_exposure_us=exposure,
                   array_count=config.array_count,probe_shape=list(config.array_shape(config.mode)),
                   kind='holography_geometry',method='dot_array',validated=bool(passed),
                   matrix=matrix.tolist(),hardware=hardware,signature=signature(target),
                   raw_shape=list(shape[:2]),roi=roi,training_errors_px=training.tolist(),
                   validation_errors_px=validation.tolist(),target_validation={'passed':bool(passed)},
                   physical_um=[p.tolist() for p in physical],camera_px=[p.tolist() for p in measured],
                   validation_rms_px=float(np.sqrt(np.mean(validation**2))),**details)
    if (config.target_width_um,config.target_height_um) != (target.target_width_um,target.target_height_um):
        profile['probe_span_um'] = [config.target_width_um,config.target_height_um]
        profile['target_validation'] = dict(passed=False,extrapolated=True)
    if config.array_focus_scan:
        profile['focus_distance_mm'] = getattr(config, config.mode+'_distance_mm')
    return profile


def run_array(job, config, rpc, emit):
    key = config.mode
    target = config
    if not job.get('focus_only'):
        config = config.dot_probe()
        h,w = config.shape(key)
        emit('log',message=f'{key.upper()} 点阵口径 {w}×{h} px，跨度 {config.target_width_um:g}×{config.target_height_um:g} μm，'
             f'目标 ROI {target.target_width_um:g}×{target.target_height_um:g} μm。超出点阵的部分为外推估算。')
    root = Path(job['output'])
    staged = config.array_count == 0
    sparse = config.array_count in (25,49)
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
        # The capture callback also updates this instance when the first frame reveals its depth.
        count = config.array_count
        config = config.calibration_probes()[0]
        scan = scan_focus(config, job, root/'focus', capture, emit, rpc=rpc)
        if job.get('focus_only'):
            return scan
        config = replace(scan,array_count=count)
    patterns = []
    names = ('coarse_25','fine_49','verify_81') if staged else ('array','direction')
    probes = config.calibration_probes() if staged else (config,config)
    for index, (name,probe) in enumerate(zip(names,probes)):
        def progress(event, **data):
            if event == 'progress':
                emit(event, value=round(60*(index+data['value']/100)/len(names)),
                     message=f'第 {index+1} 幅 '+data['message'])
        patterns.append(generate_array(probe, root/name, progress, shifted=not staged and bool(index)))

    exposure = lock_array_exposure(config,job,root,capture,patterns,emit)
    if exposure is not None:
        emit('geometry_exposure_locked',exposure_us=exposure)
    background,_ = capture(np.zeros_like(patterns[0]),'background',exposure)
    grids,details = [],{}
    for i, (label,pattern) in enumerate(zip(names,patterns)):
        if staged:
            emit('log',message=('25 点粗标定，确定方向','49 点精标定，拟合映射','9×9 独立验证')[i])
        raw,_ = capture(pattern,label,exposure)
        if raw.shape != background.shape:
            raise ValueError('点阵采集期间相机尺寸发生变化。')
        folder = root/'captures'/label
        probe = replace(config,array_count=probes[i].array_count)
        if staged and i < 2:
            if i == 0:
                _,coarse = alignment_points(probe,raw,background,folder)
            else:
                fine,fit = alignment_points(probe,raw,background,folder,coarse['matrix'])
        else:
            extract = candidates if sparse else detect
            grids.append(extract(raw, background, folder, probe))
        emit('progress', value=60+round(35*(i+1)/len(names)), message=f'已提取第 {i+1} 幅点阵候选。')
    if staged:
        solution = staged_solution(config,fine,fit['matrix'],grids[0])
        details = staged_details(coarse)
    elif sparse:
        solution = solve_sparse(config, grids, details)
        method = '四角标记' if details['orientation_source'] == 'corner_markers' else '整幅点集（角标未通过）'
        emit('log', message='方向定位方式：'+method)
    else:
        solution = solve(config, grids)
    matrix,training,validation,physical,measured = solution
    profile = array_profile(config,job.get('hardware'),raw.shape,solution,details,exposure,target)
    if sparse:
        from .sparse_matching import save_matches
        for i, label in enumerate(('array', 'direction')):
            save_matches(root/'captures'/label, config, matrix, raw.shape,
                         physical[i], measured[i], bool(i))
    path = root/'geometry.json'
    path.write_text(json.dumps(profile,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if not profile['validated']:
        raise ValueError(f"点阵误差或覆盖未通过：验证最大 {validation.max():.2f} px，拟合最大 {training.max():.2f} px，覆盖 {profile['roi']['coverage']:.1%}。详见 geometry.json。")
    validate_profile(profile,replace(target,**{key+'_distance_mm':getattr(config,key+'_distance_mm')}))
    label = '25 → 49 → 9×9' if staged else f'{config.array_count} 点'
    emit('result',path=str(path),message=f'{label} 标定完成，验证 {len(validation)} 点，最大误差 {validation.max():.2f} px。请核对后应用。')
    return profile
