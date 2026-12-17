"""Hardware sampling check for focal probes; no torch or full phase allocation."""
import math
import numpy as np

LIMIT = .48


def alignment_probe_scale(config):
    """Fit the common alignment array inside both SLMs' sampling limits."""
    return probe_scale(config.alignment_layer(key) for key in ('slm1', 'slm2'))


def probe_scale(layers):
    """Largest common fraction of the requested span within the phase bandwidth."""
    scale = 1.
    for layer in layers:
        key = layer.mode
        target = (layer.target_width_um, layer.target_height_um)
        if any(not math.isfinite(extent) or extent <= 0 for extent in target):
            raise ValueError('请设置有效的目标视野宽高。')
        pitch = getattr(layer, key+'_pitch_um')
        wave_z = layer.wavelength_nm * getattr(layer, key+'_distance_mm')
        if not math.isfinite(pitch) or pitch <= 0 or not math.isfinite(wave_z) or wave_z <= 0:
            raise ValueError(f'请核对 {key.upper()} 的像元间距、传播距离和波长。')
        for count, extent in zip(layer.shape(key)[::-1], target):
            # Work just below the strict bandwidth check to avoid roundoff at its boundary.
            max_extent = 2 * ((LIMIT - 1e-6) * wave_z / pitch - (count - 1) * pitch / 2)
            if max_extent <= 0:
                raise ValueError(f'{key.upper()} 的中心点也超过相位采样带宽，请核对传播距离或减小有效口径。')
            scale = min(scale, max_extent / extent)
    return scale


def array_axes(config, shifted=False):
    if config.mode not in ('slm1', 'slm2'):
        raise ValueError('点阵标定请选择单片 SLM。')
    extent = np.array([config.target_width_um, config.target_height_um])
    positions = np.linspace(-.5, .5, 9)
    # Unequal shifts in units of grid spacing distinguish all eight square symmetries.
    if shifted:
        return [(positions*.88 + offset/8)*size for size, offset in zip(extent, (.16, .38))]
    return [positions*size for size in extent]


def check_array_sampling(config):
    xy = array_axes(config)
    pitch = getattr(config, config.mode+'_pitch_um')
    wave_z = config.wavelength_nm * getattr(config, config.mode+'_distance_mm')
    for targets, count in zip(xy, config.shape(config.mode)[::-1]):
        peak = ((count-1)*pitch/2 + max(abs(targets)))*pitch/wave_z
        if peak >= LIMIT:
            raise ValueError(f'点阵边缘相位超限：需要 {peak:.3f} 周期/像素，限值 {LIMIT:g}。请核对实际距离，或减小有效口径或目标尺寸。')
        if .88*(targets[1]-targets[0]) < 2*wave_z/(count*pitch):
            raise ValueError('相邻点过于接近，请增大目标尺寸或有效口径，使相机能分开 9×9 个点。')


def target_edge_points(config):
    return np.array([[-.5,-.5],[0,-.5],[.5,-.5],[.5,0],
                     [.5,.5],[0,.5],[-.5,.5],[-.5,0]]) * [config.target_width_um,config.target_height_um]


def target_edge_bandwidth(config):
    return max(probe_frequency(config,p) for p in target_edge_points(config))


def probe_points(config, include_target=True):
    train=np.array([(x,y) for y in (-.4,0,.4) for x in (-.4,0,.4)])
    if config.geometry_pattern=='asymmetric':
        train[1]=[-.08,-.32];train[5]=[.32,.08]
    held=np.array([[-.31,-.19],[.23,-.29],[.29,.27],[-.27,.31],[.06,-.07]])
    points = np.vstack([train,held])*config.probe_size()
    if include_target and target_edge_bandwidth(config)<LIMIT:
        points=np.vstack((points,target_edge_points(config)))
    return points,len(train)


def probe_frequency(config, point):
    key=config.active_slms[0]
    h,w=config.shape(key);p=getattr(config,key+'_pitch_um')
    z=getattr(config,key+'_distance_mm')*1000;wave=config.wavelength_nm/1000
    if config.geometry_probe != 'focus':
        # Fixed radial pattern plus a phase ramp. Under Fresnel propagation,
        # the ramp translates the observed field by z * wavelength * frequency.
        carrier=max(abs(float(point[0])),abs(float(point[1])))*p/(z*wave)
        radial=p/config.geometry_axicon_period_um if config.geometry_probe=='axicon' else .1875
        return carrier+radial
    def bounds(count, centre):
        edge=(count-1)*p/2
        nearest=min(count-1,max(0,round(centre/p+(count-1)/2)))
        return max(abs(-edge-centre),abs(edge-centre)),abs(nearest*p-edge-centre)
    xmax,xmin=bounds(w,point[0]);ymax,ymin=bounds(h,point[1])
    return max(xmax/math.sqrt(z*z+xmax*xmax+ymin*ymin),
               ymax/math.sqrt(z*z+ymax*ymax+xmin*xmin))*p/wave


def bandwidth_report(config):
    if config.mode=='dual':
        raise ValueError('此范围检查适用于单 SLM 几何标定。')
    points,_=probe_points(config,include_target=False)
    def peak(scale):
        return max(probe_frequency(config,point*scale) for point in points)
    current=peak(1.)
    if peak(0.)>=LIMIT:
        scale=0.
    else:
        lo,hi=0.,1.
        while peak(hi)<LIMIT and hi<1e6:
            lo,hi=hi,hi*2
        for _ in range(55):
            mid=(lo+hi)/2
            if peak(mid)<LIMIT:lo=mid
            else:hi=mid
        scale=lo
    width,height=config.probe_size()
    return {'peak':current,'limit':LIMIT,'fits':current<LIMIT,
            'max_width_um':width*scale,'max_height_um':height*scale,
            'safe_width_um':width*scale*.98,'safe_height_um':height*scale*.98,
            'target_edge_peak':target_edge_bandwidth(config)}


def validate_probe_bandwidth(config):
    report=bandwidth_report(config)
    if not report['fits']:
        raise ValueError(f'定位相位超过 SLM 像素的采样带宽：{report["peak"]:.3f} 周期/像素 ≥ {LIMIT}。'
                         f'当前比例下估算最大视野 {report["max_width_um"]:.1f}×{report["max_height_um"]:.1f} μm；'
                         '请使用“调整标定探测范围”，或核对实际传播距离与有效口径；重建目标尺寸保持不变。')
    return report
