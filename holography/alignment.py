"""Measure panel-offset response in the raw camera frame, relative to the DMD."""
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .dot_array import array_profile, detect, orientations, staged_details, staged_solution
from .geometry import project, roi_info, validate_profile
from .dmd_imaging import focal_length, imaging_probe, lens, match_reference, paired_reference, reference_pattern, reference_span, scan_reference
from .acquisition import load_capture
from .sparse import generate_array, points
from .geometry_exposure import lock_array_exposure, verify_locked_exposure
from .diagnostics import save_capture_preview
from .focus_scan import scan_focus
from .sparse_matching import alignment_points
from .alignment_moves import closest_move, common_origin, panel_bounds, rotated_size


LAYERS = ('slm1', 'slm2')
DMD_AXIS = np.linspace(.14, .86, 9)


class CaptureFailure(ValueError):
    """A hardware or transport failure stops all remaining measurements."""


def dmd_reference_quad(grid, pattern_size=None, image_size=None):
    """Project the centred input rectangle through the measured DMD grid."""
    uv = np.stack(np.meshgrid(DMD_AXIS, DMD_AXIS), axis=-1).reshape(-1, 2)
    xy = grid.reshape(-1, 2)
    matrix, _ = cv2.findHomography(uv, xy, 0)
    if matrix is None:
        return None
    try:
        error = np.linalg.norm(project(matrix, uv)-xy, axis=1)
        pitch = min(np.median(np.linalg.norm(np.diff(grid, axis=i), axis=2)) for i in (0, 1))
        bounds = np.array([[0,0], [1,0], [1,1], [0,1]],float)
        if pattern_size is not None and image_size is not None:
            bounds = .5 + (bounds-.5)*np.asarray(image_size)/np.asarray(pattern_size)
        denominator = np.c_[bounds,np.ones(4)] @ matrix[2]
        if denominator.min()*denominator.max() <= 0:
            return None
        quad = project(matrix, bounds)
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


def compensation(base, probes, reference, step, bounds, tolerance, trial_bounds=None):
    columns = []
    travel = np.tile([-step,step],(2,1))
    if trial_bounds is not None:
        travel[:,0] = np.maximum(-step,trial_bounds[0])
        travel[:,1] = np.minimum(step,trial_bounds[1])
    for (negative,positive),(lo,hi) in zip(probes,travel):
        if hi == lo:
            raise ValueError('当前有效区在面板上没有试移余量，请参照原位坐标粗调。')
        minus,plus = (movement(base,g,tolerance) for g in (negative,positive))
        response = (plus-minus)/(hi-lo)
        if np.linalg.norm(minus-lo*response)>tolerance:
            raise ValueError('正反试移不一致，请检查光路或采集稳定性。')
        columns.append(response)
    jacobian = np.column_stack(columns)
    singular = np.linalg.svd(jacobian,compute_uv=False)
    if singular[-1]*step <= tolerance or singular[0]/singular[-1] > 20:
        raise ValueError('X/Y 试移响应过小或方向无法区分，请增大试移量或检查光路。')
    box = np.array([[-bounds,-bounds],[bounds,bounds]] if np.isscalar(bounds) else bounds)
    row = dict(center_ccd_px=grid_center(base).tolist(),response_ccd_per_panel_px=jacobian.tolist(),move_bounds=box.tolist())
    plan_move(row,reference,tolerance)
    return row


def plan_move(row,reference,tolerance):
    error = np.asarray(row['center_ccd_px'])-reference
    jac = np.asarray(row['response_ccd_per_panel_px'])
    box = np.asarray(row['move_bounds'])
    delta = np.rint(np.linalg.solve(jac,-error)).astype(int)
    move = closest_move(error,jac,box)
    if np.linalg.norm(error)<=tolerance and np.all(box[0]<=0) and np.all(box[1]>=0):
        move[:] = 0
    row.update(error_ccd_px=error.tolist(),required_delta_panel_px=delta.tolist(),
               limited_axes=((delta<box[0])|(delta>box[1])).tolist(),delta_panel_px=move.tolist())


def local_axes(matrix):
    origin, x, y = project(matrix,[[0,0],[1,0],[0,1]])
    return np.column_stack((x-origin,y-origin))


def panel_axes(settings, key):
    angle = np.deg2rad(settings.get(key+'RotationSpinBox',0))
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    flips = [bool(settings.get(key+axis+'FlipCheckBox')) for axis in ('Horizontal','Vertical')]
    return rotation @ np.diag(1-2*np.array(flips,int))


def panel_orientation(settings, key, measured, reference):
    """Compose the relative optical rotation/reflection with the existing panel transform."""
    relative = np.linalg.solve(local_axes(measured),local_axes(reference))
    u,_,vt = np.linalg.svd(relative)
    v = bool(settings.get(key+'VerticalFlipCheckBox',False))
    desired = panel_axes(settings,key) @ u @ vt
    h = bool((np.linalg.det(desired)<0) != v)
    angle = np.degrees(np.arctan2(desired[1,0],desired[0,0])) + (180 if h else 0)
    return {key+'RotationSpinBox':round((angle+180)%360-180,1),
            key+'HorizontalFlipCheckBox':h,key+'VerticalFlipCheckBox':v}


def axis_residual(matrix, reference, span):
    axes, target = local_axes(matrix),local_axes(reference)
    # Compare directions at the measured half-span, independent of optical magnification.
    target *= np.linalg.norm(axes,axis=0)/np.linalg.norm(target,axis=0)
    return float(np.max(np.linalg.norm((axes-target)*np.asarray(span)/2,axis=0)))


def coarse_roi_moves(config, hardware, matrices, centers, *, centered=()):
    """Estimate panel moves from the current ROI maps, without a trial displacement."""
    settings = hardware['settings']
    reference = matrices['dmd']
    center = np.asarray(centers['dmd'])
    axes = local_axes(reference) @ panel_axes(settings,'dmd').T
    def from_measurement(key,response):
        if key in centered:
            return response @ [settings.get(key+'Offset'+axis+'SpinBox',0) for axis in 'XY']
        return np.zeros(2)
    center = center+from_measurement('dmd',axes)
    layers = {}
    for key in LAYERS:
        matrix = matrices[key]
        orientation = panel_orientation(settings,key,matrix,reference)
        display = hardware['displays'][key]
        size = rotated_size(config.shape(key)[::-1],orientation[key+'RotationSpinBox'])
        blocked = size[0]>display['width'] or size[1]>display['height']
        if blocked:
            orientation = {name:settings.get(name,False if name.endswith('CheckBox') else 0.) for name in orientation}
        # SLM maps use target-plane micrometres. In the 1:1 path a shifted
        # pupil moves the focus by one physical panel pitch per panel pixel.
        response = local_axes(matrix) @ panel_axes(settings,key).T * getattr(config,key+'_pitch_um')
        layers[key] = dict(center_ccd_px=np.asarray(centers[key])+from_measurement(key,response),response_ccd_per_panel_px=response,
                           move_bounds=panel_bounds(config,hardware,key,orientation),orientation=orientation,
                           rotation_blocked=blocked)
    move = common_origin(center,axes,panel_bounds(config,hardware,'dmd'),layers,config.align_tolerance_px)
    target = center+axes@move
    for row in layers.values():
        plan_move(row,target,config.align_tolerance_px)
        row['remaining_ccd_px'] = row['error_ccd_px']+row['response_ccd_per_panel_px']@row['delta_panel_px']
    return move,layers


def run_alignment(job, config, rpc, emit):
    root = Path(job['output'])
    patterns = root/'patterns'
    patterns.mkdir(exist_ok=True)
    steps = root/'steps'
    steps.mkdir(exist_ok=True)
    sequence = 0
    def save(name,image):
        path = patterns/(name+'.png')
        Image.fromarray(image).save(path)
        return str(path)

    config = replace(config,array_count=0,array_focus_scan=True)
    width,height = reference_span(config.align_dmd_width,config.align_dmd_height)
    hardware = job['hardware']
    dmd = imaging_probe(replace(config,mode='slm2',array_count=49,geometry_mapping='affine',
                        target_width_um=width,target_height_um=height,geometry_tolerance=config.align_tolerance_px),
                        hardware.get('displays',{}).get('slm2'))
    emit('log',message=f'DMD 辅助成像：SLM2 透镜有效口径 {dmd.slm2_width}×{dmd.slm2_height} px。')
    reference = save('dmd_reference',reference_pattern(dmd))
    shifted = save('dmd_shifted',reference_pattern(dmd,True))
    shape = (config.align_dmd_height,config.align_dmd_width)
    dark = save('dmd_dark',np.zeros(shape,np.uint8))
    white = save('dmd_white',np.full(shape,255,np.uint8))
    flat = {key:save(key+'_flat',np.zeros(config.shape(key),np.uint8)) for key in LAYERS}
    baseline = job['hardware']['settings']
    orientation, location = {}, [0,0]
    probes = {key:config.alignment_probe(key) for key in LAYERS}
    exposure = None
    dmd_move = [0,0]

    def capture(name,dmd_path,key=None,phase=None,*,trial=None,relay=False):
        nonlocal sequence
        paths = dict(flat,dmd=dmd_path)
        folder = root/'captures'/name
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/'raw.npy'
        payload = dict(paths=paths,capture_path=str(path),alignment_protocol=3)
        if key:
            paths[key] = phase
            if relay:
                payload['dmd_relay'] = True
                payload['dmd_delta'] = dmd_move
            else:
                payload['panel_delta'] = {key:list(location)}
                if orientation:
                    payload['panel_orientation'] = orientation
        request = trial if trial is not None else exposure
        if request is not None:
            payload['exposure_us'] = request
        if 'exposure_' in name:
            payload['probe_roi'] = {} if relay else config.geometry_search_roi
        result = rpc(payload)
        if result.get('error'):
            raise CaptureFailure(result['error'])
        raw = load_capture(result,config,dmd,*probes.values())
        sequence += 1
        snapshot = steps/f'{sequence:04d}_{name}.png'
        ok, png = cv2.imencode('.png',raw,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise OSError(f'无法编码 CCD 采集图：{snapshot}')
        pending = snapshot.with_suffix('.part')
        png.tofile(str(pending))
        pending.replace(snapshot)
        actual = result.get('exposure_us')
        shutter = f'{actual:g} μs' if actual is not None else '未读回'
        emit('log',message=f'CCD {snapshot.relative_to(root).as_posix()} · 曝光 {shutter}')
        if Path(result['path']) != path:
            np.save(path,raw)
        if trial is None:
            verify_locked_exposure(exposure,result.get('exposure_us'))
        save_capture_preview(folder,raw,config.camera_white)
        emit('preview',kind='camera_raw',path=str(path))
        return raw,result.get('exposure_us')

    nominal = focal_length(dmd)
    lens_path = save('dmd_lens',lens(dmd,nominal))
    def relay(name, pattern, trial=None):
        return capture(name,pattern,'slm2',lens_path,trial=trial,relay=True)
    raw_shape = None
    def capture_reference(dark_name,name,pattern):
        nonlocal raw_shape
        def acquire_pair():
            bg,_ = relay(dark_name,dark)
            return relay(name,pattern)[0],bg
        raw,bg = paired_reference(acquire_pair,dmd.camera_white)
        raw_shape = list(raw.shape[:2])
        return raw,bg
    measurement_errors = []
    try:
        def meter():
            nonlocal exposure
            exposure = lock_array_exposure(config,job,root,
                lambda pattern,name,value: relay('dmd_'+name,pattern,value),[reference],emit,dark_phase=dark)
        meter()
        samples = []
        def acquire(f, displaced):
            save('dmd_lens',lens(dmd,f))
            emit('log',message=f'DMD 辅助成像 · SLM2 透镜 {f:.3f} mm')
            return capture_reference('dmd_dark','dmd_shifted' if displaced else 'dmd_reference',shifted if displaced else reference)
        hint = job.get('dmd_focus_hint_mm')
        attempt = 0
        while True:
            first = len(samples)
            best,warning,match = scan_reference(dmd,acquire,samples,hint,
                meter if config.geometry_auto_exposure else None,full_sweep=attempt==2)
            if not warning or attempt == 2:
                break
            has_peak = any(row.get('concentration',0)>0 for row in samples[first:])
            attempt = attempt+1 if has_peak else 2
            hint = best if attempt == 1 else nominal+dmd.dmd_focus_coarse_step_mm/2
            search = '在候选焦距附近精扫' if attempt == 1 else '扩大至配置范围'
            emit('log',message=f'DMD 在 {best:.3f} mm 待复核：{warning}。{search}。')
            if config.geometry_auto_exposure:
                meter()
        ref_exposure = exposure
        focus = dict(theory_mm=nominal,selected_mm=best,error_mm=best-nominal,samples=samples)
        (root/'dmd_focus.json').write_text(json.dumps(focus,indent=2),encoding='utf8')
        if warning:
            raise ValueError('DMD 辅助成像基准未通过：'+warning)
        ref_matrix,_,ref_ids,ref_xy,_ = match
        center_id = dmd.array_count//2
        if center_id not in ref_ids:
            raise ValueError('DMD 辅助点阵缺少中心光斑，无法建立对准基准。')
        center = ref_xy[ref_ids==center_id][0]
        image_size = [config.reference_width,config.reference_height]
        outline = replace(dmd,target_width_um=image_size[0],target_height_um=image_size[1])
        ref_quad = roi_info(ref_matrix,outline,raw_shape)['quad']
        emit('log',message=f'DMD 辅助透镜实测 {best:.3f} mm，理论 {nominal:.3f} mm，偏差 {best-nominal:+.3f} mm。')
        reference_data = dict(reference_ccd_px=center.tolist(),reference_pattern_size_px=list(shape[::-1]),
            reference_size_px=image_size,reference_quad_ccd_px=ref_quad,reference_centers_ccd_px=ref_xy.tolist(),
            reference_matched_ids=(ref_ids+1).tolist(),reference_matrix=ref_matrix.tolist(),reference_focus=focus,
            reference_exposure_us=ref_exposure,raw_shape=raw_shape,hardware=job['hardware'])
    except CaptureFailure:
        raise
    except (ValueError,cv2.error) as exc:
        message = f'DMD 基准未确认：{exc}'
        measurement_errors.append(message)
        emit('log',message=message+'；继续测量两片 SLM 的原位坐标。')
        center = None
        reference_data = dict(hardware=hardware,reference_error=message)
    coordinates = {}
    staged = {}

    def checkpoint_coordinates():
        path = root/'coordinates.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(reference_data,schema=1,kind='dmd_slm_coordinates',layers=coordinates,
                                        fov_scale=config.observation_fov_scale),
                                   ensure_ascii=False,indent=2),encoding='utf8')
        temp.replace(path)
        emit('alignment_coordinates',path=str(path))

    if center is not None:
        checkpoint_coordinates()

    def grid(name,count,prior=None):
        name = key+'_'+name
        raw,_ = capture(name,white,key,phases[count])
        target = root/'captures'/name
        probe = replace(c,array_count=count)
        if count == 81:
            return detect(raw,bg,target,probe),{}
        xy,info = alignment_points(probe,raw,bg,target,prior)
        if not np.isfinite(grid_center(xy)).all():
            raise ValueError(name+' 中心光斑未识别。')
        (target/'measurement.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        return xy,info

    for key in LAYERS:
        try:
            emit('progress',value=15 if key=='slm1' else 40,message=key.upper()+' 原位聚焦与坐标标定（DMD 整屏白光）')
            exposure = None
            location,orientation = [0,0],{}
            folder = root/key
            folder.mkdir(exist_ok=True)
            c = probes[key]
            distance = key+'_distance_mm'
            theory = getattr(c,distance)
            def trial_capture(phase,name,value):
                path = save(key+'_trial',phase) if isinstance(phase,np.ndarray) else phase
                return capture(key+'_'+name,white,key,path,trial=value)
            focus_probe = replace(config,array_count=25).focus_probe(key)
            focus_probe = replace(focus_probe,array_mode=c.array_mode,focus_fine_step_mm=max(.01,c.focus_fine_step_mm/2))
            scan = scan_focus(focus_probe,job,folder/'focus',trial_capture,emit)
            c = probes[key] = replace(c,**{distance:getattr(scan,distance)})
            selected = getattr(c,distance)
            phases = {}
            for probe in c.calibration_probes():
                name = f'{key}_{probe.array_count}'
                phase = generate_array(probe,patterns/name,emit)
                phases[probe.array_count] = save(name+'_array',phase) if c.array_mode=='direct' else str(patterns/name/'optimized.png')
            exposure = lock_array_exposure(c,job,folder,trial_capture,list(phases.values()),emit)
            bg,_ = capture(key+'_background_locked',white)
            _,initial = grid('direction_25',25)
            fine,info = grid('original_49',49,initial['matrix'])
            held,_ = grid('original_81',81)
            _,_,errors,_,_ = staged_solution(c,fine,info['matrix'],held)
            target = replace(config.alignment_target(key),**{distance:selected})
            xy = grid_center(fine)
            coordinates[key] = dict(matrix=info['matrix'],center_ccd_px=xy.tolist(),
                error_ccd_px=(xy-center).tolist() if center is not None else None,quad_ccd_px=roi_info(info['matrix'],target,bg.shape)['quad'],
                matched_ids=info['matched_ids'],centers_ccd_px=fine[np.asarray(info['matched_ids'])-1].tolist(),
                target_size_um=[target.target_width_um,target.target_height_um], probe_span_um=[c.target_width_um,c.target_height_um],
                focus_distance_mm=selected,theory_distance_mm=theory,verification_max_px=float(errors.max()))
            reference_data.setdefault('raw_shape',list(bg.shape[:2]))
            checkpoint_coordinates()
            emit('log',message=f'{key.upper()} 原位中心 ({xy[0]:.2f}, {xy[1]:.2f}) CCD px，坐标已保存。')
            staged[key] = phases,exposure,target
        except CaptureFailure:
            raise
        except (ValueError, cv2.error) as exc:
            message = f'{key.upper()} 原位坐标未确认：{exc}'
            measurement_errors.append(message)
            emit('log',message=message)
    if measurement_errors:
        raise ValueError('；'.join(measurement_errors)+'。已测坐标保存在 coordinates.json。')

    layers = {}
    trials = {}
    for key in LAYERS:
        emit('progress',value=65 if key=='slm1' else 80,message=key.upper()+' 方向和平移补偿复拍')
        phases,exposure,_ = staged[key]
        c = probes[key]
        location = [0,0]
        orientation = panel_orientation(baseline,key,coordinates[key]['matrix'],ref_matrix)
        bg,_ = capture(key+'_alignment_background',white)
        _,coarse = grid('coarse_25',25)
        base,_ = grid('base',49,coarse['matrix'])
        bounds = panel_bounds(config,hardware,key,orientation)
        trial_bounds = panel_bounds(config,hardware,key,orientation,probe=True)
        step = config.align_step
        pairs = []
        for axis in range(2):
            pair = []
            for sign in (-1,1):
                location = [0,0]
                change = int(np.clip(sign*step,trial_bounds[0][axis],trial_bounds[1][axis]))
                location[axis] = change
                moved = grid(f'{"xy"[axis]}_{sign:+d}',49)[0] if change else base
                pair.append(moved)
            pairs.append(pair)
        try:
            row = compensation(base,pairs,center,step,bounds,config.align_tolerance_px,trial_bounds)
        except ValueError as exc:
            raise ValueError(f'{key.upper()} 平移标定：{exc}') from exc
        layers[key] = row
        trials[key] = orientation,base,coarse

    dmd_axes = local_axes(ref_matrix) @ panel_axes(baseline,'dmd').T
    box = panel_bounds(config,hardware,'dmd')
    trial_box = panel_bounds(config,hardware,'dmd',probe=True)
    box = np.array([np.maximum(box[0],trial_box[0]),np.minimum(box[1],trial_box[1])])
    dmd_move = common_origin(center,dmd_axes,box,layers,config.align_tolerance_px)
    def check_relay_position(name):
        raw,bg = capture_reference(name+'_dark',name+'_reference',reference)
        matrix,_,ids,xy,_ = match_reference(dmd,raw,bg)
        predicted = project(ref_matrix,points(dmd)[ids])+dmd_axes@dmd_move
        if center_id not in ids or np.linalg.norm(predicted-xy,axis=1).max()>config.align_tolerance_px:
            raise ValueError('DMD 加载区域复拍位置与预测不符。')
        return xy[ids==center_id][0],matrix,ids,xy

    if any(dmd_move):
        exposure = ref_exposure
        try:
            center,ref_matrix,ref_ids,ref_xy = check_relay_position('dmd_moved')
            emit('log',message=f'DMD 加载区域平移 {dmd_move} px，共同原点复拍 ({center[0]:.2f}, {center[1]:.2f}) CCD px。')
        except CaptureFailure:
            raise
        except (ValueError,cv2.error) as exc:
            emit('log',message=f'共同原点未通过实拍验证（{exc}），恢复 DMD 原位复拍，再做限内补偿。')
            dmd_move = [0,0]
            center,ref_matrix,ref_ids,ref_xy = check_relay_position('dmd_restored')
    for key,row in layers.items():
        phases,exposure,target = staged[key]
        c = probes[key]
        distance = key+'_distance_mm'
        selected,theory = getattr(c,distance),coordinates[key]['theory_distance_mm']
        orientation,base,coarse = trials[key]
        span = [c.target_width_um,c.target_height_um]
        plan_move(row,center,config.align_tolerance_px)
        bg,_ = capture(key+'_verify_background',white)
        location = row['delta_panel_px']
        checked,info = grid('verify',49)
        movement(base,checked,config.align_tolerance_px)
        residual = float(np.linalg.norm(grid_center(checked)-center))
        remaining = grid_center(checked)-center
        axis_error = axis_residual(info['matrix'],ref_matrix,span)
        limited = any(row['limited_axes'])
        if limited:
            predicted = row['error_ccd_px'] + np.asarray(row['response_ccd_per_panel_px']) @ location
            if np.linalg.norm(predicted-remaining)>config.align_tolerance_px or residual>np.linalg.norm(row['error_ccd_px'])+config.align_tolerance_px:
                raise ValueError(f'{key.upper()} 限幅补偿复拍与试移预测不符，请核对光路。')
            emit('log',message=f"{key.upper()} 面板所需 {row['required_delta_panel_px']} px，限内试移 {location} px；"
                               f'复拍中心相对 DMD ({remaining[0]:+.2f}, {remaining[1]:+.2f}) CCD px。')
        if axis_error>config.align_tolerance_px or (not limited and residual>config.align_tolerance_px):
            raise ValueError(f'{key.upper()} 补偿复拍中心偏差 {residual:.2f} px，方向偏差 {axis_error:.2f} px，超过允许误差。')
        held,_ = grid('verify_81',81)
        solution = staged_solution(c,checked,info['matrix'],held)
        if np.linalg.norm(grid_center(held)-(grid_center(checked) if limited else center))>config.align_tolerance_px:
            raise ValueError(key.upper()+' 9×9 验证中心超限。')
        profile = array_profile(c,None,bg.shape,solution,staged_details(coarse),exposure,target)
        profile.update(alignment_layer=key, theory_distance_mm=theory, configured_distance_mm=getattr(config,distance))
        if limited and residual>config.align_tolerance_px:
            profile['alignment_guidance'] = dict(limited_axes=row['limited_axes'],remaining_ccd_px=remaining.tolist())
        validate_profile(profile,target,raw_shape=bg.shape)
        previous = [baseline[key+'Offset'+axis+'SpinBox'] for axis in 'XY']
        row.update(geometry=profile, previous_panel_px=previous, proposed_panel_px=[a+b for a,b in zip(previous,location)],
            orientation=orientation, verified_axis_error_px=axis_error, verified_error_ccd_px=residual,
            remaining_ccd_px=remaining.tolist(),aligned=residual<=config.align_tolerance_px,
            verified_center_ccd_px=grid_center(checked).tolist(), verified_matched=int(np.isfinite(checked[:,0]).sum()),
            locked_exposure_us=exposure,focus_distance_mm=selected,theory_distance_mm=theory,focus_error_mm=selected-theory,
            verification_max_px=max(profile['validation_errors_px']))
    exposure = ref_exposure
    repeat,final_bg = capture_reference('dmd_dark_verify','dmd_reference_verify',reference)
    _,_,ids,xy,_ = match_reference(dmd,repeat,final_bg)
    if (center_id not in ids or np.linalg.norm(xy[ids==center_id][0]-center)>config.align_tolerance_px
            or np.linalg.norm(project(ref_matrix,points(dmd)[ids])-xy,axis=1).max()>config.align_tolerance_px):
        raise ValueError('DMD 基准复拍发生漂移，请稳定光路后重测。')
    settings = dict(baseline)
    for axis,value in zip('XY',dmd_move):
        if value:
            settings['dmdOffset'+axis+'SpinBox'] += value
    for key,row in layers.items():
        settings.update(row['orientation'])
        for axis,value in zip('XY',row['proposed_panel_px']):
            settings[key+'Offset'+axis+'SpinBox'] = value
    for row in layers.values():
        row['geometry']['hardware'] = dict(job['hardware'],settings=settings)
    aligned = all(row['aligned'] for row in layers.values())
    report = dict(reference_data,schema=3,kind='dmd_slm_alignment',layers=layers,original_coordinates=coordinates,
        original_reference_ccd_px=reference_data['reference_ccd_px'],reference_ccd_px=center.tolist(),
        reference_quad_ccd_px=roi_info(ref_matrix,outline,raw_shape)['quad'],reference_matrix=ref_matrix.tolist(),
        reference_centers_ccd_px=ref_xy.tolist(),reference_matched_ids=(ref_ids+1).tolist(),dmd_delta_panel_px=dmd_move,
        array_count=0,array_mode=config.array_mode,aligned=aligned,
        status='verified_pending_confirmation' if aligned else 'partial_pending_confirmation')
    path = root/'alignment.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    emit('result',path=str(path),message='三套坐标及补偿复拍完成。'+('已对准。' if aligned else '存在剩余偏移，请查看标红项。'))
    return report
