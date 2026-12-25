"""Measure panel-offset response in the raw camera frame, relative to the DMD."""
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .dot_array import array_profile, detect, orientations, staged_details, staged_solution
from .geometry import project, roi_info, validate_profile
from .acquisition import load_capture
from .sparse import generate_array
from .geometry_exposure import lock_array_exposure, verify_locked_exposure
from .diagnostics import save_capture_preview
from .illumination_scan import scan_layer


LAYERS = ('slm1', 'slm2')
DMD_AXIS = np.linspace(.14, .86, 9)


def dmd_array(width,height):
    image = np.zeros((height,width),np.uint8)
    for y in DMD_AXIS*(height-1):
        for x in DMD_AXIS*(width-1):
            cv2.circle(image,(round(x*16),round(y*16)),max(24,round(min(width,height)*.014*16)),
                       255,-1,shift=4)
    return image


def detect_reference(raw, background, folder, probe):
    try:
        return detect(raw,background,folder,probe)
    except ValueError:
        # A sharply imaged binary disk can be wider than the spot detector's
        # integration window. Retry at a smaller scale, retaining raw CCD coordinates.
        h,w = raw.shape[:2]
        scale = 480/max(h,w)
        if scale >= 1 or background.shape != raw.shape:
            raise
        size = (round(w*scale),round(h*scale))
        images = [cv2.resize(frame,size,interpolation=cv2.INTER_AREA) for frame in (raw,background)]
        grid = detect(*images,folder,probe)
        return (grid+.5)*[w/size[0],h/size[1]]-.5


def dmd_reference_quad(grid):
    """Estimate the displayed image boundary, not just the inner 72% dot span."""
    uv = np.stack(np.meshgrid(DMD_AXIS, DMD_AXIS), axis=-1).reshape(-1, 2)
    xy = grid.reshape(-1, 2)
    matrix, _ = cv2.findHomography(uv, xy, 0)
    if matrix is None:
        return None
    try:
        error = np.linalg.norm(project(matrix, uv)-xy, axis=1)
        pitch = min(np.median(np.linalg.norm(np.diff(grid, axis=i), axis=2)) for i in (0, 1))
        quad = project(matrix, [[0,0], [1,0], [1,1], [0,1]])
        if error.max() < .25*pitch and cv2.isContourConvex(np.float32(quad)):
            return quad.tolist()
    except ValueError:
        pass
    return None


def grid_center(grid):
    return grid[4, 4] if grid.ndim == 3 else grid[len(grid)//2]


def movement(base, grid, tolerance):
    if base.ndim == 2:
        # Both sparse frames are ordered by physical spot ID. Missing
        # measurements must never be replaced by fitted coordinates.
        diffs = grid-base
        diffs = diffs[np.isfinite(diffs).all(axis=1)]
        if len(diffs) < .5*len(base):
            raise ValueError('两幅点阵共同识别的点不足，不能估计平移。')
    else:
        base = base.reshape(81,2)
        centered = base-base.mean(axis=0)
        ordered = min(orientations(grid),key=lambda pts:np.mean((pts-pts.mean(axis=0)-centered)**2))
        diffs = ordered-base
    shift = np.median(diffs,axis=0)
    if np.percentile(np.linalg.norm(diffs-shift,axis=1),90)>tolerance:
        raise ValueError('试移后点阵形状改变，不能可靠换算为面板平移。')
    return shift


def compensation(base, probes, reference, step, limit, tolerance):
    columns = []
    for negative,positive in probes:
        minus,plus = (movement(base,g,tolerance) for g in (negative,positive))
        if np.linalg.norm(minus+plus)>2*tolerance:
            raise ValueError('正反试移不一致，请检查光路或采集稳定性。')
        columns.append((plus-minus)/(2*step))
    jacobian = np.column_stack(columns)
    singular = np.linalg.svd(jacobian,compute_uv=False)
    if singular[-1]*step <= tolerance or singular[0]/singular[-1] > 20:
        raise ValueError('X/Y 试移响应过小或方向无法区分，请增大试移量或检查光路。')
    error = grid_center(base)-reference
    delta = np.zeros(2,dtype=int) if np.linalg.norm(error)<=tolerance else np.rint(np.linalg.solve(jacobian,-error)).astype(int)
    if np.abs(delta).max()>limit:
        raise ValueError('所需补偿超过本次最大补偿量，请先粗调光路或核对点阵。')
    return dict(center_ccd_px=grid_center(base).tolist(),error_ccd_px=error.tolist(),
                response_ccd_per_panel_px=jacobian.tolist(),delta_panel_px=delta.tolist())


def run_alignment(job, config, rpc, emit):
    root = Path(job['output'])
    patterns = root/'patterns'
    patterns.mkdir(exist_ok=True)
    def save(name,image):
        path = patterns/(name+'.png')
        Image.fromarray(image).save(path)
        return str(path)
    dmd = dmd_array(config.align_dmd_width,config.align_dmd_height)
    reference = save('dmd_array',dmd)
    dark = save('dmd_dark',np.zeros_like(dmd))
    white = save('dmd_white',np.full_like(dmd,255))
    flat = {key:save(key+'_flat',np.zeros(config.shape(key),np.uint8)) for key in LAYERS}
    staged = config.array_count == 0
    probes_by_layer = {key: config.alignment_probe(key) for key in LAYERS}
    dmd_config = replace(config, array_count=81, geometry_search_roi={}, geometry_spot_max_fwhm=0.)
    probe = probes_by_layer['slm1']
    probe_size = [probe.target_width_um, probe.target_height_um]
    label = '25 → 49 → 9×9' if staged else f'{config.array_count} 点'
    emit('log', message=f'{label} 对准点阵跨度 {probe_size[0]:.1f} × {probe_size[1]:.1f} μm（两片 SLM 共用）。')
    frames = 0
    total_frames = 17 + 2*config.align_scan_count**2 + 2*int(config.geometry_auto_exposure) + 4*staged
    exposure = None
    def capture(name, dmd_path, key=None, shift=None, tile=None, trial=None, probe_path=None):
        nonlocal frames
        folder = root/'captures'/name
        folder.mkdir(parents=True)
        paths = dict(flat,dmd=dmd_path)
        if key and tile is None:
            paths[key] = probe_path
        path = folder/'raw.npy'
        payload = dict(paths=paths,capture_path=str(path))
        if 'exposure_' in name:
            payload['probe_roi'] = config.geometry_search_roi if key else {}
        if tile is not None:
            paths[key] = save(name,tile)
            payload['native_scan_layer'] = key
        if shift is not None:
            payload['panel_delta'] = {key:list(shift)}
        requested = trial if trial is not None else exposure
        if requested is not None:
            payload['exposure_us'] = requested
        result = rpc(payload)
        if result.get('error'):
            raise ValueError(result['error'])
        raw = load_capture(result, config, dmd_config, *probes_by_layer.values())
        if Path(result['path']) != path:
            np.save(path,raw)
        save_capture_preview(folder,raw,config.camera_white)
        emit('preview',kind='camera_raw',path=str(path))
        actual = result.get('exposure_us')
        if trial is not None or 'focus_' in name:
            return raw,actual
        verify_locked_exposure(exposure,actual)
        frames += 1
        emit('progress',value=min(99,frames*100//total_frames),message=name)
        return raw
    def grid(name, dmd_path, bg, key=None, shift=None, count=None, prior=None):
        count = (count or fine_count) if key else 81
        raw = capture(name,dmd_path,key,shift,probe_path=phases[count] if key else None)
        if raw.shape != bg.shape:
            raise ValueError('对准期间采集分辨率发生变化。')
        folder = root/'captures'/name
        info = {}
        probe = replace(probes_by_layer[key],array_count=count) if key else dmd_config
        if count != 81:
            from .sparse_matching import alignment_points
            points, info = alignment_points(probe,raw,bg,folder,prior)
            centers = points[np.isfinite(points).all(axis=1)].tolist()
            source = {'corner_markers':'角标','coarse_25':'25 点引导'}.get(info['orientation_source'],'整幅匹配')
            emit('log', message=f'{name} · {source} · {len(centers)}/{len(points)} 点，拟合 RMS {info["fit_rms_px"]:.2f} px')
        else:
            detector = detect if key else detect_reference
            points = detector(raw,bg,folder,probe)
            centers = points.tolist()
        middle = grid_center(points)
        if not np.isfinite(middle).all() and name.endswith(('_base', '_verify')):
            raise ValueError(f'{name} 中心光斑缺失，无法验证实际中心位置，请检查饱和或遮挡。')
        measurement = dict(dmd_pattern=Path(dmd_path).name,active_slm=key,array_count=count,
                           delta_panel_px=list(shift or (0,0)),
                           center_ccd_px=middle.tolist() if np.isfinite(middle).all() else None,
                           centers_ccd_px=centers, **info)
        (folder/'measurement.json').write_text(json.dumps(measurement,indent=2),encoding='utf-8')
        return points,info

    # The DMD reference, illumination raster and final reference share one lock.
    def dmd_trial(pattern, name, value):
        return capture('dmd_'+name, pattern, trial=value)
    reference_exposure = lock_array_exposure(dmd_config, job, root,
                                             dmd_trial, [reference, white], emit)
    exposure = reference_exposure
    dark_frame = capture('dark',dark)
    ref_grid,_ = grid('dmd_reference',reference,dark_frame)
    center = ref_grid[4,4]
    background = capture('flat_illumination',white)
    noise_frame = capture('flat_repeat',white)
    baseline = job['hardware']['settings']
    layers = {}
    scans = {}
    for key in LAYERS:
        emit('log',message=f'{key.upper()} 将逐块加载局部光栅，测量 DMD 照明在面板上的分布。')
        scans[key] = scan_layer(config,job['hardware'],key,root/key,background,noise_frame,
                                lambda name,tile: capture(name,white,key,tile=tile))
        emit('log',message=f'{key.upper()} 粗偏移 {scans[key][0]} 面板 px。')
    for key in LAYERS:
        coarse, coverage = scans[key]
        step = min(config.align_step,config.align_limit-max(map(abs,coarse)))
        if step < 1:
            raise ValueError(f'{key.upper()} 粗偏移位于搜索边界，请扩大最大补偿量后重测。')
        exposure = None
        def trial_capture(phase,name,value):
            path = save(key+'_'+name,phase) if isinstance(phase,np.ndarray) else phase
            return capture(key+'_'+name,white,key,coarse,trial=value,probe_path=path)
        c = probes_by_layer[key]
        if config.array_focus_scan:
            from .focus_scan import scan_focus
            probes_by_layer[key] = c.calibration_probes()[0]
            scanned = scan_focus(probes_by_layer[key],job,root/key/'focus',trial_capture,emit)
            c = probes_by_layer[key] = replace(scanned,array_count=config.array_count)
        def progress(event, **data):
            if event == 'progress':
                emit('progress', value=frames*100//total_frames, message=key.upper()+' · '+data['message'])
        # Reuse exactly one fine phase for all shifts and the compensated measurement.
        fine_count = 49 if staged else config.array_count
        phases = {}
        for probe in c.calibration_probes():
            name = key+'_'+str(probe.array_count) if staged else key
            folder = patterns/name
            phase = generate_array(probe,folder,progress)
            phases[probe.array_count] = save(name+'_array',phase) if config.array_mode=='direct' else str(folder/'optimized.png')
        exposure = lock_array_exposure(c,job,root/key,trial_capture,list(phases.values()),emit)
        bg = background if exposure is None else capture(key+'_background_locked',white)
        prior = None
        if staged:
            emit('log',message=key.upper()+' · 25 点定向，49 点精修并测量面板试移响应。')
            _,initial = grid(key+'_coarse_25',white,bg,key,coarse,25)
            prior = initial['matrix']
        base,_ = grid(key+'_base',white,bg,key,coarse,prior=prior)
        probes = []
        for axis in range(2):
            pair = []
            for sign in (-1,1):
                shift = coarse.copy()
                shift[axis] += sign*step
                moved,_ = grid(f'{key}_{"xy"[axis]}_{sign:+d}',white,bg,key,shift)
                pair.append(moved)
            probes.append(pair)
        row = compensation(base,probes,center,step,2*config.align_limit,config.align_tolerance_px)
        fine = row['delta_panel_px']
        delta = [a+b for a,b in zip(coarse,fine)]
        if max(map(abs,delta)) > config.align_limit:
            raise ValueError(f'{key.upper()} 总补偿超出最大补偿量，请扩大搜索范围或粗调光路。')
        ratio = coverage(delta)
        if ratio < .90:
            raise ValueError(f'{key.upper()} 精对准将使估计照明响应降至扫描最佳位置的 {ratio:.1%}，请核对光路。')
        row.update(locked_exposure_us=exposure,coarse_delta_px=coarse,fine_delta_px=fine,delta_panel_px=delta,
                   fine_step_px=step,relative_illumination_score=ratio)
        if config.array_focus_scan:
            row['focus_distance_mm'] = getattr(c,key+'_distance_mm')
        checked,info = grid(key+'_verify',white,bg,key,delta)
        movement(base,checked,config.align_tolerance_px)
        if fine_count != 81:
            row.update(base_matched=int(np.isfinite(base[:, 0]).sum()),
                       verified_matched=int(np.isfinite(checked[:, 0]).sum()))
        residual = float(np.linalg.norm(grid_center(checked)-center))
        if residual > config.align_tolerance_px:
            raise ValueError(f'{key.upper()} 补偿复拍残差 {residual:.2f} CCD px 超限，不能应用。')
        if staged:
            emit('log',message=key.upper()+' · 在补偿位置独立验证 9×9 全部 81 点。')
            held,_ = grid(key+'_verify_81',white,bg,key,delta,81)
            solution = staged_solution(c,checked,info['matrix'],held)
            if np.linalg.norm(grid_center(held)-center)>config.align_tolerance_px:
                raise ValueError(key.upper()+' 9×9 中心相对 DMD 基准超限。')
            profile = array_profile(c,None,bg.shape,solution,staged_details(initial),exposure)
            profile['alignment_layer'] = key
            validate_profile(profile,c,raw_shape=bg.shape)
            row.update(geometry=profile,verification_max_px=max(profile['validation_errors_px']))
        elif fine_count == 81:
            row['verified_quad_ccd_px'] = checked[[0,0,8,8], [0,8,8,0]].tolist()
        else:
            row['verified_quad_ccd_px'] = roi_info(info['matrix'],c,bg.shape)['quad']
        row['verified_center_ccd_px'] = grid_center(checked).tolist()
        previous = [baseline[key+'Offset'+axis+'SpinBox'] for axis in 'XY']
        row.update(previous_panel_px=previous, proposed_panel_px=[a+b for a,b in zip(previous,delta)],
                   verified_error_ccd_px=residual)
        layers[key] = row
    exposure = reference_exposure
    repeat,_ = grid('dmd_reference_verify',reference,dark_frame)
    movement(ref_grid,repeat,config.align_tolerance_px)
    if np.linalg.norm(repeat[4,4]-center)>config.align_tolerance_px:
        raise ValueError('DMD 基准中心复拍发生漂移，请稳定光路后重测。')
    report = dict(schema=1,kind='dmd_slm_alignment',reference_ccd_px=center.tolist(),layers=layers,
                  raw_shape=list(dark_frame.shape[:2]), reference_quad_ccd_px=dmd_reference_quad(ref_grid),
                  reference_exposure_us=reference_exposure, probe_size_um=probe_size,
                  array_count=config.array_count, array_mode=config.array_mode,
                  status='verified_pending_confirmation',hardware=job['hardware'])
    if staged:
        # The profiles were measured at the proposed offsets, not the restored originals.
        settings = dict(baseline)
        for key,row in layers.items():
            for axis,value in zip('XY',row['proposed_panel_px']):
                settings[key+'Offset'+axis+'SpinBox'] = value
        for row in layers.values():
            row['geometry']['hardware'] = dict(job['hardware'],settings=settings)
    path = root/'alignment.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    emit('result',path=str(path),message='两片 SLM 补偿复拍通过，等待确认。')
    return report
