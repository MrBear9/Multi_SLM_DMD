"""Register a recognizable reconstruction to raw CCD pixels for fixed-ROI feedback."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import HolographyConfig
from .acquisition import load_capture
from .direct_plan import center_slices, direct_target, effective_pitch, phase_shape, target_amplitude, training_shape
from .geometry import project, roi_info, signature
from .lut import signature as lut_signature


def seed_record(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('schema') != 1 or data.get('config', {}).get('operation') != 'direct':
        raise ValueError('请选择一组 Direct-SGD 的 result.json。')
    source = HolographyConfig.from_dict(data['config'])
    if source.mode not in ('slm1','slm2') or set(data.get('paths', {})) != {source.mode}:
        raise ValueError('起始结果必须包含所选单片 SLM 的相位。')
    if 'target_roi' in data and data['target_roi'] != list(training_shape(source)):
        raise ValueError('起始结果的训练 ROI 与配置不一致。')
    return source, data


def read_seed(path):
    return seed_record(path)[0]


def seed_data(config, record=None):
    result = Path(config.seed_result)
    source, data = record or seed_record(result)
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
    amplitude = direct_target(config.target,source)
    digest = data.get('target_amplitude_sha256')
    def matches(image):
        return hashlib.sha256(image.astype('<f4',copy=False).tobytes()).hexdigest() == digest
    if digest and not matches(amplitude):
        # Before configurable ROIs the saved preview and digest included the unused margins.
        if source.direct_center_roi and 'direct_roi_width' not in data['config']:
            amplitude = target_amplitude(config.target,shape)
        if not matches(amplitude):
            raise ValueError('原始目标图的线性振幅与这组 Direct-SGD 结果不一致。')
    roi = training_shape(source)
    region = amplitude[center_slices(shape,roi)]
    if region.max() == region.min():
        raise ValueError('起始目标图没有可用的强度变化。')
    reference = np.rint((amplitude-amplitude.min())/(amplitude.max()-amplitude.min())*255).astype(np.uint8)
    # Direct-SGD batch runs share a target preview one directory above the per-run result.
    saved_reference = result.parent.parent/'target.png'
    if saved_reference.is_file() and (result.parent.parent/'manifest.csv').is_file():
        with Image.open(saved_reference) as image:
            if not np.array_equal(reference,np.asarray(image)):
                raise ValueError('所选原始目标图与该批 Direct-SGD 生成时的目标不一致。')
    return gray, amplitude**2, reference, roi


def score_slices(shape, border, output_shape, roi=None):
    if border < 0 or 2*border >= min(shape):
        raise ValueError('评分裁边超过目标尺寸。')
    # Intersect both regions on the original plane, then round inward on the output grid.
    region = center_slices(shape,shape if roi is None else roi)
    bounds = tuple(slice(math.ceil(max(r.start,border)*n/s),min(r.stop,s-border)*n//s)
                   for r,s,n in zip(region,shape,output_shape))
    if any(r.start >= r.stop for r in bounds):
        raise ValueError('裁边后评分网格为空，请减小裁边或增大计算尺寸。')
    return bounds


def physical_edges(shape, roi, border, pitch):
    """Pixel edges relative to the optical centre. Odd crops retain their half-pixel offset."""
    y,x = score_slices(shape,border,shape,roi)
    return (np.array([[x.start,y.start],[x.stop,y.stop]])-np.array(shape[::-1])/2)*pitch


def seed_sampling(config, source, data):
    """Resolve a saved run once for both the preview and the acquisition worker."""
    profile = config.geometry_profile
    pitch = effective_pitch(source,data)
    border = config.score_border_px
    registered = profile.get('kind') == 'target_registration'
    saved = profile.get('effective_pitch_um')
    if registered:
        border = profile['score_border_px']
        if saved is not None and saved != pitch:
            raise ValueError('起始相位采样间距与目标配准不一致，请重新配准。')
    if (registered and saved is None) or (not profile and 'effective_pitch_um' not in data):
        # Old registrations and manual jobs stored only the full reference rectangle.
        pitch = np.array([config.target_width_um,config.target_height_um])/phase_shape(source)[::-1]
    elif abs(source.direct_distance_mm-getattr(config,config.mode+'_distance_mm'))>.0005:
        raise ValueError('Direct-SGD 传播距离与标定平面不一致。')
    return border,pitch


def feedback_target(config, intensity, roi, border, pitch):
    """Sample the reference on the same physical grid as camera.rectify and the ASM."""
    h,w = intensity.shape
    size = np.array([config.output_width,config.output_height])
    extent = np.array([config.target_width_um,config.target_height_um])
    edges = physical_edges((h,w),roi,border,pitch)
    if np.any(np.abs(edges) > extent/2+1e-7):
        raise ValueError('评分 ROI 超出目标物理视野，请减小训练 ROI 或扩大目标视野后重新标定。')
    start,stop = (edges/extent+.5)*size
    lo,hi = np.ceil(start-1e-8).astype(int),np.floor(stop+1e-8).astype(int)
    if np.any(hi <= lo):
        raise ValueError('评分网格为空，请增大输出尺寸或减小裁边。')
    scoring = tuple(slice(a,b) for a,b in zip(lo[::-1],hi[::-1]))
    if np.allclose(extent,np.array([w,h])*pitch,rtol=0,atol=1e-7):
        target = cv2.resize(intensity,tuple(size),interpolation=cv2.INTER_AREA)
    else:
        step = extent/size/pitch
        origin = (np.array([w,h])-1-(size-1)*step)/2
        transform = np.column_stack((np.diag(step),origin))
        target = cv2.warpAffine(intensity,transform,tuple(size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return target,scoring


def training_quad(profile, config, *, notes=None):
    """Project physical pixel edges, without scaling the ROI to fit the calibration."""
    if config.operation == 'direct' and config.mode != 'dual':
        shape,roi,border = phase_shape(config),training_shape(config),0
        pitch = effective_pitch(config)
        distance = config.direct_distance_mm
    elif profile.get('kind') == 'target_registration':
        shape,roi,border = profile['reference_shape'],profile.get('target_roi'),profile['score_border_px']
        pitch = profile.get('effective_pitch_um')
        if pitch is None:
            # Older image registrations defined the full reference as the configured field.
            pitch = np.array([config.target_width_um,config.target_height_um])/shape[::-1]
        distance = None
    elif config.operation in ('feedback','registration') and config.seed_result:
        source,data = seed_record(config.seed_result)
        if source.mode != config.mode or phase_shape(source) != config.shape(config.mode):
            raise ValueError('起始相位与当前 SLM 或有效区不匹配。')
        shape,roi,border = phase_shape(source),training_shape(source),config.score_border_px
        pitch = effective_pitch(source,data)
        distance = source.direct_distance_mm
    elif config.native_image:
        shape = config.output_height, config.output_width
        roi = (config.direct_roi_height, config.direct_roi_width) if config.image_region == 'center' else shape
        pitch = np.asarray(config.output_extent()) / shape[::-1]
        border, distance = 0, None
    else:
        return None
    if distance is not None and not math.isclose(distance,getattr(config,config.mode+'_distance_mm'),abs_tol=.0005):
        raise ValueError('Direct-SGD 传播距离与标定平面不一致。')
    edges = physical_edges(shape,roi,border,pitch)
    extent = np.array([config.target_width_um,config.target_height_um])
    if np.allclose(edges,[-extent/2,extent/2],rtol=0,atol=1e-7):
        return None
    (x0,y0),(x1,y1) = edges
    corners = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    denom = np.c_[corners,np.ones(4)] @ np.asarray(profile['matrix'])[2]
    if denom.min()*denom.max() <= 0:
        raise ValueError('ROI 超出有效透视映射。')
    if notes is not None:
        notes.append(f'{x1-x0:g} × {y1-y0:g} μm')
        if np.any(np.abs(edges)>extent/2+1e-7):
            notes.append('超出标定范围，框外推仅供预览')
    return project(profile['matrix'],corners).tolist()


def feature_image(image):
    smooth = cv2.GaussianBlur(image.astype(np.float32),(0,0),1.4)
    detail = smooth - cv2.GaussianBlur(smooth,(0,0),7)
    limit = max(float(np.percentile(np.abs(detail),98)),1.)
    return np.clip(128+100*detail/limit,0,255).astype(np.uint8)


def register(reference, raw, config, hardware, roi=None, pitch=None):
    signal = raw[...,1] if raw.ndim == 3 else raw
    h,w = reference.shape
    score_slices((h,w),config.score_border_px,(config.output_height,config.output_width),roi)
    y,x = center_slices((h,w),roi if roi is not None else (h,w))
    texture = reference[y,x]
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
        ref_pts, desc = features(np.fliplr(texture) if mirrored else texture,scale)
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
        coverage = cv2.contourArea(cv2.convexHull(a))/texture.size
        error = float(np.median(np.linalg.norm(project(H,a)-b,axis=1)))
        if coverage < .25 or not error <= config.geometry_tolerance:
            continue
        # MAGSAC checks orientation. Undo the crop and optional flip only after fitting.
        H = H @ [[-1 if mirrored else 1,0,x.stop-1 if mirrored else -x.start],
                 [0,1,-y.start],[0,0,1]]
        pixel_from_um = [[1/pitch if pitch else w/config.target_width_um,0,(w-1)/2],
                         [0,1/pitch if pitch else h/config.target_height_um,(h-1)/2],[0,0,1]]
        matrix = H @ pixel_from_um
        info = roi_info(matrix,config,signal.shape)
        if info['coverage'] < .99999:
            raise ValueError('完整目标框超出 CCD，请检查视野。')
        return dict(schema=1,kind='target_registration',validated=True,signature=signature(config),
                    hardware=hardware,matrix=matrix.tolist(),raw_shape=list(signal.shape),roi=info,
                    target_to_ccd=H.tolist(),reference_shape=[h,w],inliers=len(a),median_error_px=error,
                    inlier_coverage=coverage,reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                    score_border_px=config.score_border_px,target_roi=list(texture.shape),effective_pitch_um=pitch)
    raise ValueError('目标纹理匹配不足、分布过窄或误差超限。请核对实拍重建，或使用 9×9 点阵标定。')


def run_registration(config, root, hardware, request, emit):
    record = seed_record(config.seed_result)
    gray, _, ref, roi = seed_data(config,record)
    pitch = effective_pitch(*record)
    if abs(record[0].direct_distance_mm-getattr(config,config.mode+'_distance_mm'))>.0005:
        raise ValueError('Direct-SGD 传播距离与标定平面不一致。')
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
    profile = register(ref,raw,config,hardware,roi,pitch)
    path = root/'registration.json'
    path.write_text(json.dumps(profile,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    emit('result',path=str(path),message=f"目标图配准完成：{profile['inliers']} 个内点，中位误差 {profile['median_error_px']:.2f} px。请核对完整框与评分框，再应用。")
    return profile
