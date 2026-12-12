"""Measure panel-offset response in the raw camera frame, relative to the DMD."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .dot_array import detect, orientations
from .probe_phase import array_phase
from .diagnostics import save_capture_preview
from .illumination_scan import scan_layer


LAYERS = ('slm1', 'slm2')


def dmd_array(width,height):
    image = np.zeros((height,width),np.uint8)
    for y in np.linspace(.14,.86,9)*(height-1):
        for x in np.linspace(.14,.86,9)*(width-1):
            cv2.circle(image,(round(x*16),round(y*16)),max(24,round(min(width,height)*.014*16)),
                       255,-1,shift=4)
    return image


def movement(base, grid, tolerance):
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
    error = base[4,4]-reference
    delta = np.zeros(2,dtype=int) if np.linalg.norm(error)<=tolerance else np.rint(np.linalg.solve(jacobian,-error)).astype(int)
    if np.abs(delta).max()>limit:
        raise ValueError('所需补偿超过本次最大补偿量，请先粗调光路或核对点阵。')
    return dict(center_ccd_px=base[4,4].tolist(),error_ccd_px=error.tolist(),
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
    phases = {}
    for key in LAYERS:
        c = config.alignment_probe(key)
        phases[key] = save(key+'_array',array_phase(c))
    probe_size = [c.target_width_um, c.target_height_um]
    emit('log', message=f'对准点阵跨度 {probe_size[0]:.1f} × {probe_size[1]:.1f} μm（两片 SLM 共用）。')
    frames = 0
    total_frames = 17 + 2*config.align_scan_count**2
    def capture(name, dmd_path, key=None, shift=None, tile=None):
        nonlocal frames
        folder = root/'captures'/name
        folder.mkdir(parents=True)
        paths = dict(flat,dmd=dmd_path)
        if key:
            paths[key] = phases[key]
        path = folder/'raw.npy'
        payload = dict(paths=paths,capture_path=str(path))
        if tile is not None:
            paths[key] = save(name,tile)
            payload['native_scan_layer'] = key
        if shift is not None:
            payload['panel_delta'] = {key:list(shift)}
        result = rpc(payload)
        if result.get('error'):
            raise ValueError(result['error'])
        raw = np.load(result['path'],allow_pickle=False)
        if Path(result['path']) != path:
            np.save(path,raw)
        save_capture_preview(folder,raw,config.camera_white)
        emit('preview',kind='camera_raw',path=str(path))
        frames += 1
        emit('progress',value=min(99,frames*100//total_frames),message=name)
        return raw
    def grid(name, dmd_path, bg, key=None, shift=None):
        raw = capture(name,dmd_path,key,shift)
        if raw.shape != bg.shape:
            raise ValueError('对准期间采集分辨率发生变化。')
        folder = root/'captures'/name
        points = detect(raw,bg,folder)
        measurement = dict(dmd_pattern=Path(dmd_path).name,active_slm=key,
                           delta_panel_px=list(shift or (0,0)),center_ccd_px=points[4,4].tolist(),
                           centers_ccd_px=points.tolist())
        (folder/'measurement.json').write_text(json.dumps(measurement,indent=2),encoding='utf-8')
        return points

    dark_frame = capture('dark',dark)
    ref_grid = grid('dmd_reference',reference,dark_frame)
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
        base = grid(key+'_base',white,background,key,coarse)
        probes = []
        for axis in range(2):
            pair = []
            for sign in (-1,1):
                shift = coarse.copy()
                shift[axis] += sign*step
                pair.append(grid(f'{key}_{"xy"[axis]}_{sign:+d}',white,background,key,shift))
            probes.append(pair)
        row = compensation(base,probes,center,step,2*config.align_limit,config.align_tolerance_px)
        fine = row['delta_panel_px']
        delta = [a+b for a,b in zip(coarse,fine)]
        if max(map(abs,delta)) > config.align_limit:
            raise ValueError(f'{key.upper()} 总补偿超出最大补偿量，请扩大搜索范围或粗调光路。')
        ratio = coverage(delta)
        if ratio < .90:
            raise ValueError(f'{key.upper()} 精对准将使估计照明响应降至扫描最佳位置的 {ratio:.1%}，请核对光路。')
        row.update(coarse_delta_px=coarse,fine_delta_px=fine,delta_panel_px=delta,
                   fine_step_px=step,relative_illumination_score=ratio)
        checked = grid(key+'_verify',white,background,key,delta)
        movement(base,checked,config.align_tolerance_px)
        residual = float(np.linalg.norm(checked[4,4]-center))
        if residual > config.align_tolerance_px:
            raise ValueError(f'{key.upper()} 补偿复拍残差 {residual:.2f} CCD px 超限，不能应用。')
        previous = [baseline[key+'Offset'+axis+'SpinBox'] for axis in 'XY']
        row.update(previous_panel_px=previous, proposed_panel_px=[a+b for a,b in zip(previous,delta)],
                   verified_error_ccd_px=residual)
        layers[key] = row
    repeat = grid('dmd_reference_verify',reference,dark_frame)
    movement(ref_grid,repeat,config.align_tolerance_px)
    if np.linalg.norm(repeat[4,4]-center)>config.align_tolerance_px:
        raise ValueError('DMD 基准中心复拍发生漂移，请稳定光路后重测。')
    report = dict(schema=1,kind='dmd_slm_alignment',reference_ccd_px=center.tolist(),layers=layers,
                  probe_size_um=probe_size,
                  status='verified_pending_confirmation',hardware=job['hardware'])
    path = root/'alignment.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    emit('result',path=str(path),message='两片 SLM 补偿复拍通过，等待确认。')
    return report
