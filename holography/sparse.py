"""Single-panel asymmetric calibration. Coordinates are paired, in micrometres."""
from dataclasses import replace
import numpy as np

from .geometry_limits import LIMIT
from .lut import phase_to_gray


def marker_groups(count):
    """Zero-based spot IDs. First member of each group is the outer corner."""
    if count not in (25, 49):
        raise ValueError('非对称点阵仅支持 25 或 49 点。')
    n = int(np.sqrt(count))
    return dict(top_left=(0, 1, n), top_right=(n-1, n-2),
                bottom_left=(count-n, count-2*n), bottom_right=(count-1,))


def marker_ids(count):
    """One-based labels shared by the JSON files and annotated images."""
    return {name: [i+1 for i in group] for name, group in marker_groups(count).items()}


def points(c, shifted=False):
    groups = marker_groups(c.array_count)
    n = int(np.sqrt(c.array_count))
    y, x = np.indices((n, n))
    grid = np.stack([x, y], -1).astype(float)
    offsets = np.random.default_rng(1729+n).uniform(-.21, .21, grid.shape)
    offsets[(grid == 0) | (grid == n-1)] = 0
    offsets[n//2, n//2] = 0
    # Reassign four edge spots. Unequal arm lengths break diagonal symmetry:
    # a square L with identical doublets is still ambiguous under X/Y exchange.
    layout = (grid+offsets).reshape(-1, 2)
    tl, tr, bl, br = groups.values()
    layout[list(tl)] = [(0, 0), (.30, 0), (0, .46)]
    layout[list(tr)] = [(n-1, 0), (n-1-.46, 0)]
    layout[list(bl)] = [(0, n-1), (0, n-1-.30)]
    layout[list(br)] = [(n-1, n-1)]
    uv = layout/(n-1)-.5
    if shifted:
        uv = .87*uv + [.029, -.051]
    return uv * [c.target_width_um, c.target_height_um]


def full_probe(config):
    return prepare_probe(config, full_panel=True)


def prepare_probe(config, *, full_panel):
    """Alignment translates the scanned aperture. Geometry uses the full panel."""
    key = config.mode
    if key not in ('slm1', 'slm2'):
        raise ValueError('请选择单片 SLM。')
    height, width = (1080, 1920) if full_panel else config.shape(key)
    sizes = {key+'_'+prefix+axis: size for prefix in ('', 'controls_')
             for axis, size in [('width', width), ('height', height)]}
    c = replace(config, **sizes, operation='array_test', sizing_mode='manual',
                geometry_profile={}, magnification_source='manual', auto_grid_size=True,
                sampling_um=min(config.sampling_um, getattr(config, key+'_pitch_um')))
    pitch = getattr(c, key+'_pitch_um')
    # An inherited fine sampling grid can exceed the FFT budget on SLM2.
    # Native sampling preserves the actual panel pixels without changing z.
    if not c.grid_report()['fits']:
        c.sampling_um = pitch
    aperture = usable_aperture(c)
    wz = c.wavelength_nm * getattr(c, key+'_distance_mm')
    p = points(c, shifted=full_panel)
    delta = (p[:, None]-p)/np.maximum(2*wz/aperture, 3*c.sampling_um)
    if np.min(np.abs(delta).max(2)+np.eye(len(p))*10) < 1:
        raise ValueError('点间距过小，请增大跨度或改用 25 点。')
    return c.fit_grid().validate()


def usable_aperture(c):
    """Minimum reachable pupil width on each axis over the target field."""
    pitch = getattr(c, c.mode+'_pitch_um')
    wz = c.wavelength_nm * getattr(c, c.mode+'_distance_mm')
    edge = np.array([c.target_width_um, c.target_height_um])/2
    half = np.array(c.shape(c.mode)[::-1])*pitch/2
    reach = LIMIT*wz/pitch
    width = np.minimum(half, edge+reach)-np.maximum(-half, edge-reach)
    if wz <= 0 or np.any(width < 8*pitch):
        raise ValueError('点阵边缘可用口径不足，请增大传播距离或减小目标跨度。')
    return width


def seed_phase(c, p):
    key = c.mode
    pitch = getattr(c, key+'_pitch_um')
    wz = c.wavelength_nm * getattr(c, key+'_distance_mm')
    x, y = [(np.arange(n)-(n-1)/2)*pitch for n in c.shape(key)[::-1]]
    phase = np.random.default_rng(11).uniform(0, 2*np.pi, len(p))
    ex = np.exp(2j*np.pi*np.outer(p[:, 0], x)/wz + 1j*phase[:, None])
    ey = np.exp(2j*np.pi*np.outer(y, p[:, 1])/wz)
    # A pixel contributes only to foci within its local sampling bandwidth.
    # Taper the pupil boundary, then seed unused pixels with a phase grating.
    reach = LIMIT*wz/pitch
    taper = max(pitch, .04*reach)
    ex *= np.clip((reach-np.abs(x-p[:, 0, None]))/taper, 0, 1)
    ey *= np.clip((reach-np.abs(y[:, None]-p[:, 1]))/taper, 0, 1)
    field = ey @ ex
    lens = np.pi/wz*(x**2 + y[:, None]**2)
    phase = np.where(np.abs(field) > 1e-10, np.angle(field)-lens, np.pi*x/(2*pitch))
    return phase_to_gray(phase, c, key)
