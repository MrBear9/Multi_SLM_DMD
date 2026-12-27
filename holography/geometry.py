"""Physical target coordinates (micrometres) to untransformed camera pixels."""
import math
import copy
from dataclasses import replace
import cv2
import numpy as np


def signature(config):
    names = ('mode', 'wavelength_nm', 'gray_inverted', 'slm1_distance_mm',
             'slm2_distance_mm', 'inter_slm_mm', 'target_width_um', 'target_height_um',
             'camera_optical_path', 'sensor_pitch_x_um', 'sensor_pitch_y_um',
             'binning_x', 'binning_y', 'relay_magnification', 'camera_profile')
    result = {name: getattr(config, name) for name in names}
    if config.geometry_probe != 'focus':
        result.update(geometry_probe=config.geometry_probe,
                      geometry_probe_radius_um=config.geometry_probe_radius_um,
                      geometry_axicon_period_um=config.geometry_axicon_period_um,
                      probe_coordinates='fixed_pattern_fresnel_tilt')
    for slm in config.active_slms:
        for suffix in ('width', 'height', 'pitch_um'):
            name = slm + '_' + suffix
            result[name] = getattr(config, name)
    return result


def project(matrix, points):
    points = np.asarray(points, np.float64)
    p = np.c_[points.reshape(-1, 2), np.ones(points.size//2)] @ np.asarray(matrix).T
    if not np.isfinite(p).all() or np.any(np.abs(p[:, 2]) < 1e-9):
        raise ValueError('映射包含无穷远或无效坐标。')
    return (p[:, :2] / p[:, 2:]).reshape(points.shape)


def corners(config):
    return np.array([[-1,-1], [1,-1], [1,1], [-1,1]], float)*[
        config.target_width_um/2, config.target_height_um/2]


def observation_matrix(config):
    if config.geometry_profile:
        validate_profile(config.geometry_profile, config)
        return np.asarray(config.geometry_profile['matrix'], float)
    angle = math.radians(config.camera_angle_deg)
    pitch_y = config.camera_pitch_um * config.sensor_pitch_y_um*config.binning_y / (config.sensor_pitch_x_um*config.binning_x)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    matrix = np.eye(3)
    matrix[:2,:2] = rotation @ np.diag([
        (-1 if config.camera_flip_x else 1)/config.camera_pitch_um,
        (-1 if config.camera_flip_y else 1)/pitch_y])
    matrix[:2,2] = config.camera_center_x, config.camera_center_y
    return matrix


def roi_info(matrix, config, raw_shape):
    denominator = np.c_[corners(config),np.ones(4)] @ np.asarray(matrix)[2]
    if denominator.min()*denominator.max() <= 0:
        raise ValueError('透视映射的无穷远线穿过目标视野。')
    quad = project(matrix, corners(config))
    if not cv2.isContourConvex(quad.astype(np.float32)):
        raise ValueError('目标 ROI 映射不是有效凸四边形。')
    h, w = raw_shape[:2]
    frame = np.array([[1,1], [w-2,1], [w-2,h-2], [1,h-2]], np.float32)
    area = abs(cv2.contourArea(quad.astype(np.float32)))
    intersection, _ = cv2.intersectConvexConvex(quad.astype(np.float32), frame)
    coverage = min(1., max(0., intersection/max(area, 1e-12)))
    centre = project(matrix, [[0,0], [1,0], [0,1]])
    jacobian = (centre[1:]-centre[0]).T
    if abs(np.linalg.det(jacobian)) < 1e-12:
        raise ValueError('目标映射退化。')
    return {'quad': quad.tolist(), 'bounds': [*quad.min(0), *quad.max(0)],
            'coverage': coverage, 'sampling_um': (1/np.linalg.norm(jacobian, axis=0)).tolist(),
            'rotation_deg': math.degrees(math.atan2(jacobian[1,0], jacobian[0,0])),
            'mirrored': bool(np.linalg.det(jacobian) < 0)}


def spatial_geometry(geometry):
    """Changing RAW depth alone does not move a pixel or invalidate a marked ROI."""
    if isinstance(geometry, dict):
        return {k:v for k,v in geometry.items() if k != 'effective_bits'}
    return geometry


def geometry_hardware(hardware):
    """Geometric identity excludes only photometric camera settings.

    Model calibration still compares the full hardware identity in worker.py.
    """
    value=copy.deepcopy(hardware)
    if not isinstance(value,dict):
        return value
    settings=value.get('settings',{})
    for key in ('ccdExposureSpinBox','ccdGainSpinBox','ccdAutoExposureCheckBox','toupcamFormatComboBox'):
        settings.pop(key,None)
    camera=value.get('camera')
    if isinstance(camera,dict):
        if 'geometry' in camera:
            camera['geometry'] = spatial_geometry(camera['geometry'])
        for key in ('exposure','gain','auto','effective_bits'):
            camera.pop(key,None)
    return value


def validate_profile(profile, config, hardware=None, raw_shape=None):
    if profile.get('kind') == 'slm_pattern_geometry':
        return validate_pattern_profile(profile,config,hardware,raw_shape)
    if profile.get('schema') == 2 and profile.get('local_validated') and not profile.get('target_validation',{}).get('passed'):
        raise ValueError('局部标定通过，但完整目标边缘尚未验证通过，不能应用于全视野重建。')
    if profile.get('schema') == 2 and profile.get('local_validated') and profile.get('roi',{}).get('coverage',0)<.99999:
        raise ValueError('完整重建目标未被 CCD 覆盖，请调整相机端成像倍率或光路；目标尺寸未缩小。')
    registered = profile.get('kind') == 'target_registration' and profile.get('schema') == 1
    if profile.get('schema') not in (1,2) or (not registered and profile.get('kind') != 'holography_geometry') or profile.get('validated') is not True:
        raise ValueError('几何标定未通过验证或文件格式无效。')
    expected = signature(config)
    if profile.get('alignment_layer') == config.mode and config.mode in ('slm1','slm2'):
        # Applying the other layer's measured distance does not move this layer's plane.
        inactive = 'slm2_distance_mm' if config.mode=='slm1' else 'slm1_distance_mm'
        if 'configured_distance_mm' in profile:
            active = config.mode+'_distance_mm'
            if expected[active] in (profile['configured_distance_mm'],profile['theory_distance_mm']):
                expected[active] = profile['focus_distance_mm']
        else:
            expected[inactive] = profile.get('signature',{}).get(inactive)
    if profile.get('signature') != expected:
        raise ValueError('几何标定与当前 SLM、距离、目标尺寸或成像设置不一致，请重新标定。')
    matrix = np.asarray(profile.get('matrix'), float)
    if matrix.shape != (3,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError('几何映射矩阵无效。')
    if hardware is not None and geometry_hardware(profile.get('hardware')) != geometry_hardware(hardware):
        raise ValueError('几何标定的设备、分辨率、ROI、方向或显示设置与当前会话不同。')
    shape = profile.get('raw_shape', [])
    if len(shape) != 2 or min(shape) < 4:
        raise ValueError('几何标定缺少原始采集尺寸。')
    if raw_shape is not None and list(raw_shape[:2]) != shape:
        raise ValueError('相机采集尺寸已改变，请重新标定。')
    info = roi_info(matrix, config, shape)
    if info['coverage'] < .99999:
        raise ValueError('目标 ROI 未被相机完整覆盖，请减小目标视野或调整光路后重新标定。')
    if registered:
        from .target_registration import score_slices
        shape = profile.get('reference_shape', [])
        border = profile.get('score_border_px')
        if (len(shape)!=2 or any(type(n) is not int or n<=0 for n in shape)
                or type(border) is not int or border<0
                or profile.get('inliers',0)<40 or not .25<=profile.get('inlier_coverage',0)<=1
                or not 0<=profile.get('median_error_px',float('inf'))<=config.geometry_tolerance):
            raise ValueError('目标图配准质量或评分区域无效。')
        score_slices(shape,border,(config.output_height,config.output_width),profile.get('target_roi'))
        return info
    errors = np.asarray(profile.get('validation_errors_px', []), float)
    if errors.size < 4 or not np.isfinite(errors).all() or errors.max() > config.geometry_tolerance:
        raise ValueError('独立验证点的误差超过当前允许值。')
    training = np.asarray(profile.get('training_errors_px', []),float)
    if training.size < 6 or not np.isfinite(training).all() or training.max() > config.geometry_tolerance:
        raise ValueError('拟合点误差超过当前允许值。')
    if profile.get('array_count') == 0 or 'stages' in profile:
        from .geometry_limits import array_axes
        if profile.get('stages') != [25,49,81] or not 37 <= training.size <= 49 or errors.size != 81:
            raise ValueError('缺少 25 点粗标、49 点精标或 9×9 验证记录。')
        probe = config
        if 'probe_span_um' in profile:
            span = np.asarray(profile['probe_span_um'], float)
            if (span.shape != (2,) or not np.isfinite(span).all() or np.any(span <= 0)
                    or np.any(span > [config.target_width_um,config.target_height_um])):
                raise ValueError('点阵实测跨度无效。')
            probe = replace(config,target_width_um=span[0],target_height_um=span[1])
        held = np.stack(np.meshgrid(*array_axes(probe)),axis=-1).reshape(-1,2)
        frames = profile.get('camera_px',[])
        if len(frames) != 2 or np.shape(frames[1]) != (81,2):
            raise ValueError('9×9 独立验证坐标不完整。')
        residual = np.linalg.norm(project(matrix,held)-np.asarray(frames[1],float),axis=1)
        if not np.isfinite(residual).all() or residual.max()>config.geometry_tolerance:
            raise ValueError('9×9 独立验证坐标与映射不一致。')
    if profile.get('schema') == 2:
        from .geometry_limits import target_edge_points
        edge = profile.get('target_validation',{})
        physical=np.asarray(edge.get('physical_um',[]),float)
        measured=np.asarray(edge.get('camera_px',[]),float)
        if not edge.get('passed') or physical.shape!=(8,2) or measured.shape!=(8,2) or not np.isfinite(measured).all():
            raise ValueError('完整目标缺少 8 个有效的边缘验证点。')
        if not np.allclose(physical,target_edge_points(config),rtol=0,atol=1e-6):
            raise ValueError('边缘验证点与当前完整目标尺寸不一致。')
        if np.linalg.norm(project(matrix,physical)-measured,axis=1).max()>config.geometry_tolerance:
            raise ValueError('完整目标边缘验证误差超限。')
    return info


def validate_pattern_profile(profile, config, hardware=None, raw_shape=None, *, require_assumption=True):
    """Apply measured SLM coordinates under an explicit, persistent plane assumption."""
    if profile.get('schema')!=1 or profile.get('kind')!='slm_pattern_geometry' or profile.get('validated') is not True:
        raise ValueError('棋盘格标定未通过验证。')
    if require_assumption and profile.get('target_plane_assumption')!={'kind':'slm_target_1to1','signature':signature(config)}:
        raise ValueError('棋盘格映射不能直接代替目标平面标定；请点击应用并阅读 1:1 平面假设警告。参数变化后需重新应用。')
    stored=profile.get('config',{})
    if config.mode not in ('slm1','slm2') or stored.get('mode')!=config.mode:
        raise ValueError('棋盘格映射与当前 SLM 不一致。')
    for key in (config.mode+'_width',config.mode+'_height',config.mode+'_pitch_um','wavelength_nm','gray_inverted'):
        if stored.get(key)!=getattr(config,key): raise ValueError('棋盘格映射与当前硬件相位尺寸、像素间距或光学设置不同。')
    if hardware is not None and geometry_hardware(profile.get('hardware'))!=geometry_hardware(hardware):
        raise ValueError('棋盘格标定的设备、分辨率、ROI、方向或显示设置与当前会话不同。')
    shape=profile.get('raw_shape',[])
    if len(shape)!=2 or min(shape)<4 or (raw_shape is not None and list(raw_shape[:2])!=shape):
        raise ValueError('棋盘格相机原始帧尺寸不一致。')
    matrix=np.asarray(profile.get('matrix'),float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)!=3:
        raise ValueError('棋盘格映射矩阵无效。')
    physical=np.asarray(profile.get('physical_points_um'),float)
    camera=np.asarray(profile.get('camera_points_px'),float)
    if physical.ndim!=3 or physical.shape[0]!=4 or physical.shape[1]<9 or physical.shape[2]!=2 or camera.shape!=physical.shape or not np.isfinite(physical).all() or not np.isfinite(camera).all():
        raise ValueError('棋盘格缺少拟合、轴向移动或斜向独立验证的原始坐标。')
    if np.linalg.norm(project(matrix,physical)-camera,axis=-1).max()>config.geometry_tolerance:
        raise ValueError('棋盘格实测角点误差超过当前允许值。')
    info=roi_info(matrix,config,shape)
    if info['coverage']<.99999:
        raise ValueError('当前目标 ROI 超出相机覆盖区域；请调整采集光路或目标尺寸。')
    return info


def fit_mapping(physical, camera, mode):
    src, dst = np.asarray(physical, float), np.asarray(camera, float)
    if len(src) < 6 or np.linalg.matrix_rank(np.c_[src, np.ones(len(src))]) < 3:
        raise ValueError('定位点不足或共线。')
    matrix = np.eye(3)
    if mode == 'similarity':
        # Orthogonal Procrustes allows either handedness; no guessed flip label.
        x, y = src-src.mean(0), dst-dst.mean(0)
        u, s, vt = np.linalg.svd(x.T @ y)
        transform = (u @ vt) * s.sum()/np.square(x).sum()
        matrix[:2,:2] = transform.T
        matrix[:2,2] = dst.mean(0)-src.mean(0) @ transform
    elif mode == 'affine':
        matrix[:2] = np.linalg.lstsq(np.c_[src,np.ones(len(src))], dst, rcond=None)[0].T
    elif mode == 'perspective':
        matrix, _ = cv2.findHomography(src, dst, method=0)
        if matrix is None:
            raise ValueError('无法拟合透视映射。')
    else:
        raise ValueError('未知几何映射。')
    # Fail on ambiguous point matches instead of hiding them as RANSAC outliers.
    if abs(np.linalg.det(matrix[:2,:2])) < 1e-12:
        raise ValueError('定位点没有形成有效二维映射。')
    return matrix


# Kept here as the geometry API; photometric camera checks remain separate.
from .spot_detection import locate_spot
