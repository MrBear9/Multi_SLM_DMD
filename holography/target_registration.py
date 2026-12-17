"""Register a recognizable reconstruction to raw CCD pixels for fixed-ROI feedback."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import HolographyConfig
from .acquisition import load_capture
from .direct_plan import phase_shape, target_amplitude
from .geometry import corners, project, roi_info, signature
from .lut import signature as lut_signature


def seed_record(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('schema') != 1 or data.get('config', {}).get('operation') != 'direct':
        raise ValueError('请选择一组 Direct-SGD 的 result.json。')
    source = HolographyConfig.from_dict(data['config'])
    if source.mode not in ('slm1','slm2') or set(data.get('paths', {})) != {source.mode}:
        raise ValueError('起始结果必须包含所选单片 SLM 的相位。')
    return source, data


def read_seed(path):
    return seed_record(path)[0]


def seed_data(config):
    result = Path(config.seed_result)
    source, data = seed_record(result)
    key = source.mode
    shape = phase_shape(source)
    if key != config.mode or shape != config.shape(key):
        raise ValueError(f'起始结果使用 {key.upper()}、{shape[1]}×{shape[0]} px，请在光路与训练中匹配所选 SLM 和有效区。')
    source_curve = lut_signature(source).get(key, {}).get('sha256')
    current_curve = lut_signature(config).get(key, {}).get('sha256')
    if (source.gray_inverted != config.gray_inverted or source_curve != current_curve
            or source.wavelength_nm != config.wavelength_nm
            or getattr(source,key+'_pitch_um') != getattr(config,key+'_pitch_um')):
        raise ValueError('请核对起始结果与当前波长、硬件像元、灰度方向及 LUT 设置。')
    with Image.open(result.parent/key/'phase.png') as image:
        if image.mode != 'L' or image.size != shape[::-1]:
            raise ValueError('起始相位必须是与有效区匹配的 8 位单通道 PNG。')
        gray = np.array(image)
    amplitude = target_amplitude(config.target, shape)
    digest = data.get('target_amplitude_sha256')
    if digest and hashlib.sha256(amplitude.astype('<f4',copy=False).tobytes()).hexdigest() != digest:
        raise ValueError('原始目标图的线性振幅与这组 Direct-SGD 结果不一致。')
    if amplitude.max() == amplitude.min():
        raise ValueError('起始目标图没有可用的强度变化。')
    reference = np.rint((amplitude-amplitude.min())/(amplitude.max()-amplitude.min())*255).astype(np.uint8)
    # Direct-SGD batch runs share a target preview one directory above the per-run result.
    saved_reference = result.parent.parent/'target.png'
    if saved_reference.is_file() and (result.parent.parent/'manifest.csv').is_file():
        with Image.open(saved_reference) as image:
            if not np.array_equal(reference,np.asarray(image)):
                raise ValueError('所选原始目标图与该批 Direct-SGD 生成时的目标不一致。')
    return gray, amplitude**2, reference


def score_slices(shape, border, output_shape):
    if 2*border >= min(shape):
        raise ValueError('评分裁边超过目标尺寸。')
    margins = [math.ceil(border*n/s) for s,n in zip(shape,output_shape)]
    if any(2*m >= n for m,n in zip(margins,output_shape)):
        raise ValueError('裁边后评分网格为空，请减小裁边或增大计算尺寸。')
    return tuple(slice(m,n-m) for m,n in zip(margins,output_shape))


def score_quad(matrix, config, shape, border):
    h,w = shape
    inner = replace(config,target_width_um=config.target_width_um*(1-2*border/w),
                    target_height_um=config.target_height_um*(1-2*border/h))
    return project(matrix,corners(inner)).tolist()


def feature_image(image):
    smooth = cv2.GaussianBlur(image.astype(np.float32),(0,0),1.4)
    detail = smooth - cv2.GaussianBlur(smooth,(0,0),7)
    limit = max(float(np.percentile(np.abs(detail),98)),1.)
    return np.clip(128+100*detail/limit,0,255).astype(np.uint8)


def register(reference, raw, config, hardware):
    signal = raw[...,1] if raw.ndim == 3 else raw
    h,w = reference.shape
    score_slices((h,w),config.score_border_px,(config.output_height,config.output_width))
    sift = cv2.SIFT_create(nfeatures=8000,contrastThreshold=.012)
    # Bound detector memory on full-resolution cameras; fit H in original CCD pixels.
    def features(image, scale):
        small = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        keys, desc = sift.detectAndCompute(feature_image(small),None)
        coords = np.asarray([k.pt for k in keys],np.float32).reshape(-1,2)
        return (coords+.5)*np.array(image.shape[::-1])/np.array(small.shape[::-1])-.5, desc
    camera_pts, camera_desc = features(signal,min(1.,3200/max(signal.shape)))
    if camera_desc is None or len(camera_desc)<40:
        raise ValueError('CCD 图中可辨纹理不足，请检查相位、曝光及焦面。')
    for scale, mirrored in ((.72,False),(.72,True),(1.,False),(1.,True)):
        ref_pts, desc = features(np.fliplr(reference) if mirrored else reference,scale)
        if desc is None:
            continue
        pairs = cv2.BFMatcher().knnMatch(desc,camera_desc,k=2)
        good = [a for a,b in pairs if a.distance < .78*b.distance]
        if len(good)<40:
            continue
        a = np.float32([ref_pts[m.queryIdx] for m in good])
        b = np.float32([camera_pts[m.trainIdx] for m in good])
        H,mask = cv2.findHomography(a,b,cv2.USAC_MAGSAC,3.,maxIters=16000,confidence=.999)
        if H is None or mask.sum()<40:
            continue
        a,b = a[mask.ravel()!=0],b[mask.ravel()!=0]
        coverage = cv2.contourArea(cv2.convexHull(a))/(w*h)
        error = float(np.median(np.linalg.norm(project(H,a)-b,axis=1)))
        if coverage < .25 or not error <= config.geometry_tolerance:
            continue
        if mirrored:
            H = H @ np.array([[-1,0,w-1],[0,1,0],[0,0,1]])
        pixel_from_um = [[w/config.target_width_um,0,(w-1)/2],
                         [0,h/config.target_height_um,(h-1)/2],[0,0,1]]
        matrix = H @ pixel_from_um
        info = roi_info(matrix,config,signal.shape)
        if info['coverage'] < .99999:
            raise ValueError('完整目标框超出 CCD，请检查视野。')
        return dict(schema=1,kind='target_registration',validated=True,signature=signature(config),
                    hardware=hardware,matrix=matrix.tolist(),raw_shape=list(signal.shape),roi=info,
                    target_to_ccd=H.tolist(),reference_shape=[h,w],inliers=len(a),median_error_px=error,
                    inlier_coverage=coverage,reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                    score_border_px=config.score_border_px)
    raise ValueError('目标纹理匹配不足、分布过窄或误差超限。请核对实拍重建，或使用 9×9 点阵标定。')


def run_registration(config, root, hardware, request, emit):
    gray, _, ref = seed_data(config)
    folder = root/'captures'/'reference'
    folder.mkdir(parents=True)
    phase = folder/(config.mode+'.png')
    Image.fromarray(gray).save(phase)
    Image.fromarray(ref).save(root/'target.png')
    raw_path = folder/'raw.npy'
    reply = request(dict(paths={config.mode:str(phase)},capture_path=str(raw_path)))
    if reply.get('error'):
        raise ValueError(reply['error'])
    raw = load_capture(reply, config)
    emit('preview',kind='camera_raw',path=str(raw_path))
    profile = register(ref,raw,config,hardware)
    path = root/'registration.json'
    path.write_text(json.dumps(profile,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    emit('result',path=str(path),message=f"目标图配准完成：{profile['inliers']} 个内点，中位误差 {profile['median_error_px']:.2f} px。请核对完整框与评分框，再应用。")
    return profile
