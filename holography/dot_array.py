"""Single-SLM focal array calibration in target-plane micrometres."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .diagnostics import gray_channel, save_capture_preview
from .geometry import fit_mapping, project, roi_info, signature, validate_profile
from .geometry_exposure import prepare_exposure
from .geometry_limits import array_axes as axes, check_array_sampling as check_sampling
from .probe_phase import array_phase


def detect(raw, background, folder):
    signal = np.maximum(gray_channel(raw).astype(np.float32)-gray_channel(background), 0)
    scale = min(1., 2600/max(signal.shape))
    small = cv2.resize(signal, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hi = max(np.percentile(small, 99.9), .12*small.max(), 1.)
    image = np.uint8(np.clip(small*(255/hi), 0, 255))
    Image.fromarray(image).save(folder/'difference.png')
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 255
    params.minThreshold, params.maxThreshold, params.thresholdStep = 8, 253, 12
    params.filterByCircularity = params.filterByInertia = params.filterByConvexity = False
    params.filterByArea = True
    params.minArea, params.maxArea = 3, image.size/120
    params.minDistBetweenBlobs = 3
    detector = cv2.SimpleBlobDetector_create(params)
    flags = cv2.CALIB_CB_SYMMETRIC_GRID
    keys = detector.detect(image)
    views = [image]
    if len(keys) > 81:
        # Higher diffraction orders can also form dots. Try a contrast floor derived
        # from the 81st peak, without allowing a single hot pixel to set the scale.
        peaks = cv2.dilate(small,np.ones((3,3),np.uint8))
        values = [peaks[round(k.pt[1]),round(k.pt[0])] for k in keys]
        level = np.partition(values,-81)[-81]
        if level > 0:
            views.insert(0,np.uint8(np.clip((small/level-.25)*255,0,255)))
    for view in views:
        found, centers = cv2.findCirclesGrid(view,(9,9),flags=flags,blobDetector=detector)
        if not found:
            found, centers = cv2.findCirclesGrid(view,(9,9),flags=flags|cv2.CALIB_CB_CLUSTERING,blobDetector=detector)
        if found:
            break
    out = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    if found:
        cv2.drawChessboardCorners(out,(9,9),centers,True)
    else:
        out = cv2.drawKeypoints(out,keys,None,color=(0,165,255),
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    Image.fromarray(out[:,:,::-1]).save(folder/'centers.png')
    if not found:
        raise ValueError(f'未识别到完整的 9×9 亮点。请查看 {folder.name}/centers.png，检查焦面、曝光和边缘是否入镜。')
    return (centers.reshape(9,9,2)+.5)*np.array(signal.shape[::-1])/np.array(image.shape[::-1])-.5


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
    if sparse:
        from .optimized_array import optimize_array
        from .sparse_matching import candidates, solve_sparse
        patterns = []
        for index, name in enumerate(('array', 'direction')):
            folder = root/name
            folder.mkdir(parents=True, exist_ok=True)
            def progress(event, **data):
                if event == 'progress':
                    emit(event, value=30*index+round(.3*data['value']),
                         message=f'第 {index+1} 幅 '+data['message'])
            optimize_array(config, folder, progress, shifted=bool(index))
            with Image.open(folder/'optimized.png') as image:
                patterns.append(np.array(image))
    else:
        check_sampling(config)
        patterns = [array_phase(config,axes(config,shift)) for shift in (False,True)]
    exposure = None

    def capture(pattern, name, exposure_us):
        folder = root/'captures'/name
        folder.mkdir(parents=True,exist_ok=True)
        path, raw_path = folder/(key+'.png'), folder/'raw.npy'
        Image.fromarray(pattern).save(path)
        payload = dict(paths={key:str(path)},capture_path=str(raw_path))
        if exposure_us is not None:
            payload['exposure_us'] = exposure_us
        result = rpc(payload)
        if result.get('error'):
            raise ValueError(result['error'])
        raw = np.load(result['path'],allow_pickle=False)
        if Path(result['path']) != raw_path:
            np.save(raw_path,raw)
        save_capture_preview(folder,raw,config.camera_white)
        emit('preview',kind='camera_raw',path=str(raw_path))
        return raw,result.get('exposure_us')

    if config.geometry_auto_exposure:
        camera = (job.get('hardware') or {}).get('camera',{})
        limits = camera.get('exposure_range')
        if limits:
            limits = [limits[0], min(limits[1],config.capture_timeout*1e6/(config.average_frames+config.discard_frames+2))]
        records = []
        def record(item):
            records.append(item)
            (root/'exposure_preparation.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
        exposure = prepare_exposure(capture,patterns[:1],config.exposure_for(camera.get('exposure',config.geometry_exposure_us)),
                                    limits,config.camera_white,config.geometry_exposure_target,None,record)
        emit('geometry_exposure_locked',exposure_us=exposure)
    background,_ = capture(np.zeros_like(patterns[0]),'background',exposure)
    grids = []
    for i, pattern in enumerate(patterns):
        label = ('array','direction')[i]
        raw,_ = capture(pattern,label,exposure)
        if raw.shape != background.shape:
            raise ValueError('点阵采集期间相机尺寸发生变化。')
        folder = root/'captures'/label
        grids.append(candidates(raw, background, folder, config) if sparse else detect(raw, background, folder))
        emit('progress', value=75+15*i if sparse else 45*(i+1), message=f'已提取第 {i+1} 幅点阵候选。')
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
    profile = dict(schema=1,kind='holography_geometry',method='dot_array',validated=bool(passed),
                   matrix=matrix.tolist(),hardware=job.get('hardware'),signature=signature(config),
                   raw_shape=list(raw.shape[:2]),roi=roi,training_errors_px=training.tolist(),
                   validation_errors_px=validation.tolist(),target_validation={'passed':bool(passed)},
                   physical_um=[p.tolist() for p in physical],camera_px=[p.tolist() for p in measured])
    if sparse:
        from .sparse_matching import save_matches
        for i, label in enumerate(('array', 'direction')):
            save_matches(root/'captures'/label, config, matrix, raw.shape,
                         physical[i], measured[i], bool(i))
        profile.update(**details, array_count=config.array_count, probe_shape=list(patterns[0].shape),
                       validation_rms_px=float(np.sqrt(np.mean(validation**2))))
    path = root/'geometry.json'
    path.write_text(json.dumps(profile,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if not passed:
        raise ValueError(f'点阵误差或覆盖未通过：验证最大 {validation.max():.2f} px，拟合最大 {training.max():.2f} px，覆盖 {roi["coverage"]:.1%}。详见 geometry.json。')
    validate_profile(profile,config)
    emit('result',path=str(path),message=f'{config.array_count} 点标定完成，验证 {len(validation)} 点，最大误差 {validation.max():.2f} px。请核对后应用。')
    return profile
