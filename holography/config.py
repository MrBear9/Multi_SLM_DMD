"""Serializable job description, shared without importing the training runtime."""
from dataclasses import asdict, dataclass, field, replace
import math


@dataclass
class HolographyConfig:
    mode: str = 'slm1'
    operation: str = 'generate'
    direct_scan: bool = False
    direct_start_um: float = 4.5
    direct_stop_um: float = 5.7
    direct_step_um: float = 0.1
    direct_padding: str = '1'
    direct_supersampling: str = '1'
    direct_kernel: str = 'legacy'
    direct_steps: int = 500
    direct_seed: int = 42
    direct_full_panel: bool = True
    direct_center_roi: bool = False  # Historical jobs without this key used the entire field.
    direct_roi_width: int = 1600
    direct_roi_height: int = 880
    direct_distance_mm: float = 200.
    image_region: str = 'configured'  # Preserve sampling in earlier jobs.
    target: str = ''
    target_kind: str = 'file'
    model_path: str = ''
    seed_result: str = ''
    score_border_px: int = 0
    slm1_lut_source: str = 'model'
    slm2_lut_source: str = 'model'
    lut_profiles: dict = field(default_factory=dict)
    lut_roi: dict = field(default_factory=dict)
    lut_gray_step: int = 4
    lut_split: str = 'vertical'
    lut_negative: bool = True
    lut_auto_exposure: bool = True
    lut_carrier_x: float = 0.
    lut_carrier_y: float = 0.
    wavelength_nm: float = 532.
    slm1_width: int = 768
    slm1_height: int = 768
    slm1_pitch_um: float = 4.5
    slm2_width: int = 432
    slm2_height: int = 432
    slm2_pitch_um: float = 8.
    slm1_distance_mm: float = 300.
    slm2_distance_mm: float = 100.
    inter_slm_mm: float = 200.
    grid_width: int = 1152
    grid_height: int = 1152
    grid_margin: float = 1.5
    auto_grid_size: bool = False  # Historical jobs store explicit grid dimensions.
    grid_limit: int = 4096
    sampling_um: float = 4.5
    layered_sampling: bool = False  # Missing in historical shared-grid jobs.
    slm1_sampling_um: float = 0.0  # Zero follows the physical pixel pitch.
    slm2_sampling_um: float = 0.0
    initialization: str = 'random'
    init_range_rad: float = 3.141593  # pi at the UI's six-decimal precision
    gs_iterations: int = 30
    slm1_controls_width: int = 768
    slm1_controls_height: int = 768
    slm2_controls_width: int = 432
    slm2_controls_height: int = 432
    steps: int = 200
    learning_rate: float = .03
    samples: int = 32
    epochs: int = 100
    output_width: int = 256
    output_height: int = 256
    target_width_um: float = 1000.
    target_height_um: float = 1000.
    observation_fov_scale: float = 1.5
    show_observation_fov: bool = True
    target_fit: str = 'contain'
    reference_source: str = 'dmd'
    sizing_mode: str = 'manual'
    reference_width: float = 640.
    reference_height: float = 640.
    reference_pitch_um: float = 5.4
    reference_physical_width_um: float = 3456.
    reference_physical_height_um: float = 3456.
    reconstruction_scale: float = 1.
    camera_optical_path: str = 'direct'
    camera_profile: str = 'connected'
    sensor_pitch_x_um: float = 3.76
    sensor_pitch_y_um: float = 3.76
    binning_x: float = 1.
    binning_y: float = 1.
    relay_magnification: float = 1.
    magnification_source: str = 'manual'
    geometry_mapping: str = 'affine'
    array_count: int = 81  # 0 selects staged calibration. Historical jobs keep their single pattern.
    array_mode: str = 'direct'  # direct, optimized, split (frozen center), full
    geometry_method: str = 'probes'
    checker_cell_px: int = 64
    checker_columns: int = 7
    checker_rows: int = 5
    geometry_pattern: str = 'sequential'
    geometry_tolerance: float = 2.
    align_dmd_width: int = 640
    align_dmd_height: int = 640
    align_step: int = 8
    align_edge_margin: int = 64
    align_tolerance_px: float = 2.
    geometry_independent_range: bool = False
    geometry_width_um: float = 1000.
    geometry_height_um: float = 1000.
    geometry_spot_max_fwhm: float = 0.
    geometry_spot_stability: float = 1.
    geometry_repeats: int = 2
    geometry_assistance: str = 'automatic'
    geometry_detector: str = 'spot'
    geometry_probe: str = 'focus'
    geometry_auto_exposure: bool = False
    array_focus_scan: bool = False
    dmd_focus_range_percent: float = 30.
    dmd_focus_coarse_step_mm: float = .5
    dmd_focus_fine_step_mm: float = .05
    focus_range_percent: float = 20.
    focus_coarse_step_mm: float = 2.
    focus_fine_step_mm: float = .1
    focus_tolerance_mm: float = .5
    geometry_exposure_target: float = .65
    geometry_movement_check: bool = True
    geometry_ring_radius: float = 100.
    geometry_probe_radius_um: float = 300.
    geometry_axicon_period_um: float = 85.
    geometry_search_roi: dict = field(default_factory=dict)
    geometry_profile: dict = field(default_factory=dict)
    camera_pitch_um: float = 3.76
    camera_center_x: float = 0.
    camera_center_y: float = 0.
    camera_angle_deg: float = 0.
    camera_flip_x: bool = False
    camera_flip_y: bool = False
    camera_dark: float = 0.
    camera_white: float = 255.
    mapping_confirmed: bool = False
    settle_seconds: float = .5
    average_frames: int = 3
    discard_frames: int = 3
    capture_timeout: float = 20.
    feedback_every: int = 1
    feedback_auto_calibrate: bool = True
    feedback_online_model: bool = False
    feedback_max_retries: int = 4
    feedback_lr_decay: float = .5
    feedback_min_lr: float = .0001
    feedback_min_improvement: float = .001
    feedback_verify_repeats: int = 2
    feedback_patience: int = 3
    model_learning_rate: float = .003
    model_online_every: int = 10
    model_online_epochs: int = 3
    model_replay_size: int = 32
    model_validation_improvement: float = .02
    model_background: bool = True
    gray_inverted: bool = True
    seed: int = 17

    @classmethod
    def defaults(cls, mode='slm1'):
        """Fresh hardware setup. from_dict keeps the historical missing-field defaults."""
        config = cls(mode=mode, image_region='full', sizing_mode='reference', layered_sampling=True, auto_grid_size=True, slm1_distance_mm=200.,
                     output_width=640, output_height=640, checker_cell_px=32, geometry_method='dot_array')
        config.resolve_target_size()
        config.geometry_width_um, config.geometry_height_um = config.reference_size()
        config.sampling_um, config.grid_width, config.grid_height = config.native_asm_grid()
        return config

    def native_asm_grid(self):
        """Suggest a hardware-based grid for the selected mode."""
        pitch = min(getattr(self, key + '_pitch_um') for key in self.active_slms)
        minimum = replace(self, sampling_um=pitch, grid_width=32, grid_height=32)
        report = minimum.grid_report()
        return pitch, report['width'], report['height']

    @classmethod
    def from_dict(cls, values):
        data = dict(values)
        data.pop('align_scan_count',None)
        data.pop('align_limit',None)
        for retired in ('stage_exposure_enabled', 'geometry_exposure_us', 'reconstruction_exposure_us'):
            data.pop(retired, None)
        # Feedback now verifies every proposed update; old intervals cannot
        # re-enable extrapolation with a stale physical residual.
        data['feedback_every'] = 1
        if 'output_size' in data:
            side = data.pop('output_size')
            data.setdefault('output_width', side)
            data.setdefault('output_height', side)
        if 'grid_size' in data:
            side = data.pop('grid_size')
            data.setdefault('grid_width', side)
            data.setdefault('grid_height', side)
        # Old files used one square grid for both SLMs. Keep their meaning when
        # loading results/configs; newly saved files contain independent axes.
        if 'controls' in data:
            side = data.pop('controls')
            for slm in ('slm1', 'slm2'):
                for axis in ('width', 'height'):
                    data.setdefault(slm + '_controls_' + axis, side)
        if 'array_mode' not in data:
            if data.get('array_count', 81) != 81:
                data['array_mode'] = 'full' if data.get('operation') in ('array_test','geometry') else 'optimized'
            elif data.get('operation') == 'array_test':
                data['array_mode'] = 'optimized'
        return cls(**data)

    @property
    def active_slms(self):
        return ('slm1', 'slm2') if self.mode == 'dual' else (self.mode,)

    @property
    def live(self):
        return self.operation in ('feedback', 'calibrate', 'geometry', 'registration', 'lut', 'alignment')

    def reference_size(self):
        if self.reference_source == 'custom':
            return self.reference_physical_width_um, self.reference_physical_height_um
        if self.reference_source == 'slm':
            key = self.active_slms[0]
            h, w = self.shape(key)
            pitch = getattr(self, key + '_pitch_um')
            return w * pitch, h * pitch
        return self.reference_width * self.reference_pitch_um, self.reference_height * self.reference_pitch_um

    def resolve_target_size(self):
        if self.sizing_mode == 'reference':
            w, h = self.reference_size()
            self.target_width_um, self.target_height_um = w*self.reconstruction_scale, h*self.reconstruction_scale
        return self

    @property
    def native_image(self):
        return (self.target_kind == 'file' and self.image_region in ('full', 'center')
                and (self.operation == 'generate' or (self.operation == 'feedback' and not self.seed_result)))

    def output_extent(self):
        if self.native_image:
            pitch = min(self.target_width_um / self.output_width, self.target_height_um / self.output_height)
            return self.output_width * pitch, self.output_height * pitch
        return self.target_width_um, self.target_height_um

    def probe_size(self):
        if self.geometry_independent_range:
            return self.geometry_width_um, self.geometry_height_um
        return self.target_width_um, self.target_height_um

    @property
    def prepares_exposure(self):
        return (self.lut_auto_exposure if self.operation == 'lut' else
                self.operation in ('geometry','alignment') and self.geometry_auto_exposure)

    def shape(self, key):
        return getattr(self, key + '_height'), getattr(self, key + '_width')

    def array_shape(self, key):
        return (1080, 1920) if self.array_mode in ('split', 'full') else self.shape(key)

    def control_shape(self, key):
        return getattr(self, key + '_controls_height'), getattr(self, key + '_controls_width')

    @property
    def grid_shape(self):
        return self.grid_height, self.grid_width

    @property
    def uses_layer_grids(self):
        return self.mode == 'dual' and self.layered_sampling

    def propagation_pitch(self, key):
        if not self.uses_layer_grids:
            return self.sampling_um
        value = getattr(self, key + '_sampling_um') or getattr(self, key + '_pitch_um')
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key.upper()} ASM 采样间距必须为正数。')
        return value

    def required_grid_extent(self, axis):
        extent = max(getattr(self, k + '_' + axis) * getattr(self, k + '_pitch_um')
                     for k in self.active_slms)
        return max(self.grid_margin * extent, getattr(self, 'target_' + axis + '_um'))

    def validate_grid_policy(self):
        if not math.isfinite(self.grid_margin) or not 1 <= self.grid_margin <= 8:
            raise ValueError('计算视野预留倍率需要在 1～8 之间。')
        if type(self.grid_limit) is not int or not 32 <= self.grid_limit <= 16384:
            raise ValueError('网格单轴上限需要整数 32～16384。')

    def grid_report(self):
        """Allocation-free estimate; one FFT array is NOT total training memory."""
        self.validate_grid_policy()
        if not math.isfinite(self.sampling_um) or self.sampling_um <= 0:
            raise ValueError('sampling_um 必须是有限正数。')
        first_pitch = self.propagation_pitch(self.active_slms[0])
        last_pitch = self.propagation_pitch(self.active_slms[-1])
        sizes, last_sizes = [], []
        for axis in ('width', 'height'):
            current = getattr(self, 'grid_' + axis)
            extent = self.required_grid_extent(axis)
            required = extent / first_pitch
            if self.auto_grid_size:
                first = max(32, math.ceil(required - 1e-10))
            else:
                first = current if current >= required else math.ceil(required / 64) * 64
            # Keep the destination inside the propagated source window while
            # covering the requested aperture, including fractional pitch ratios.
            last = max(32, math.ceil(extent / last_pitch - 1e-10),
                       math.floor(first * first_pitch / last_pitch + 1e-10))
            first = max(first, math.ceil(last * last_pitch / first_pitch - 1e-10))
            sizes.append(first)
            last_sizes.append(last)
        w, h = sizes
        lw, lh = last_sizes
        shapes = {self.active_slms[0]: (h, w), self.active_slms[-1]: (lh, lw)}
        return {'width': w, 'height': h, 'shapes': shapes,
                'fits': max(w, h, lw, lh) <= self.grid_limit,
                'fft_array_mib': 32 * max(w*h, lw*lh) / 1024**2}

    def describe_grids(self, report):
        return ' → '.join(f'{k.upper()} {w}×{h} @ {self.propagation_pitch(k):g} μm'
                          for k, (h, w) in report['shapes'].items())

    def fit_grid(self):
        self.resolve_target_size()
        report = self.grid_report()
        if not report['fits']:
            raise ValueError(f"当前参数需要 ASM 网格 {self.describe_grids(report)}，"
                             f'超过所设单轴上限 {self.grid_limit}。请调整采样、预留倍率或有效区域，'
                             '也可在资源允许时提高网格上限；硬件像素间距应保持真实值。')
        self.grid_width, self.grid_height = report['width'], report['height']
        return self

    def alignment_layer(self, key):
        distance = self.inter_slm_mm + self.slm2_distance_mm if key == 'slm1' else self.slm1_distance_mm
        return replace(self, mode=key, slm1_distance_mm=distance)

    def focus_bounds(self):
        """Physical limits of the standalone test, after selecting one layer."""
        if not .1 <= self.focus_range_percent <= 99.9:
            raise ValueError('聚焦测试扫描范围须为 ±0.1%～±99.9%。')
        if not .1 <= self.focus_coarse_step_mm <= 10000:
            raise ValueError('聚焦测试粗扫步长须为 0.1～10000 mm。')
        if not .01 <= self.focus_fine_step_mm <= 100:
            raise ValueError('聚焦测试精扫步长须为 0.01～100 mm。')
        target = getattr(self, self.mode+'_distance_mm')
        span = target*self.focus_range_percent/100
        low, high = max(.1, round(target-span, 3)), min(10000., round(target+span, 3))
        if not low < target < high:
            raise ValueError('聚焦测试需要在目标两侧采样，请检查目标距离和扫描范围。')
        return low, high

    def focus_probe(self, key):
        """Use one fixed probe span throughout the independent distance test."""
        from .geometry_limits import calibration_pupil, check_array_sampling, probe_aperture, probe_scale
        if self.array_count == 0:
            return replace(self,array_count=25).focus_probe(key)
        layer = self.alignment_layer(key) if self.mode == 'dual' else replace(self, mode=key).resolve_target_size()
        nearest, farthest = layer.focus_bounds()
        layer = probe_aperture(calibration_pupil(layer),nearest)
        field = key+'_distance_mm'
        try:
            scale = probe_scale([replace(layer, **{field:nearest})])
            if self.sizing_mode == 'reference':
                # Keep the focus markers inside the target on both axes.
                for axis in ('width','height'):
                    extent = 'target_'+axis+'_um'
                    scale = min(scale,.72*getattr(self,extent)/getattr(layer,extent))
            layer.target_width_um *= scale
            layer.target_height_um *= scale
            if self.array_count == 81:
                check_array_sampling(replace(layer, **{field:farthest}))
        except ValueError as exc:
            raise ValueError(f'{self.array_count} 点阵无法覆盖 {nearest:g}～{farthest:g} mm，请缩小测试范围。{exc}') from exc
        return replace(layer, sizing_mode='manual', array_mode='direct', array_focus_scan=True,
                       settle_seconds=min(.1, layer.settle_seconds), average_frames=1,
                       discard_frames=min(1, layer.discard_frames))

    def alignment_target(self, key):
        return replace(self.alignment_layer(key),
                       sampling_um=self.propagation_pitch(key),
                       geometry_tolerance=self.align_tolerance_px)

    def alignment_probe(self, key):
        from .geometry_limits import array_probe
        return array_probe(self.alignment_target(key))

    def dot_probe(self):
        from .geometry_limits import array_probe
        return array_probe(self)

    def calibration_probes(self):
        if type(self.array_count) is not int or self.array_count not in (0,25,49,81):
            raise ValueError('请选择自动分阶段标定或 25、49、81 点。')
        if self.array_count:
            return (self,)
        return tuple(replace(self,array_count=n) for n in (25,49,81))

    def validate_alignment(self):
        from .sparse import prepare_probe
        if self.array_mode == 'full':
            raise ValueError('全幅联合优化没有试移余量，完整对准请选择分区或有效区模式。')
        if self.mode != 'dual' or self.camera_optical_path == 'unsupported':
            raise ValueError('完整对准需要双 SLM 自由传播光路；目标平面之后可用中继镜头。')
        for value in (self.align_dmd_width,self.align_dmd_height):
            if type(value) is not int or not 64 <= value <= 8192:
                raise ValueError('DMD 参考宽高需要为 64～8192 个面板像素。')
        if not (type(self.align_step) is int and 1 <= self.align_step <= 512
                and type(self.align_edge_margin) is int and 0 <= self.align_edge_margin <= 512):
            raise ValueError('请核对试移量（1～512 px）及面板边缘预留（0～512 px）。')
        if not .05 <= self.align_tolerance_px <= 20:
            raise ValueError('请设置有效的 CCD 验证误差限值（0.05～20 px）。')
        for key in ('slm1','slm2'):
            for probe in self.alignment_probe(key).calibration_probes():
                prepare_probe(probe)

    def validate(self):
        from .lut import validate_settings
        for name in ('array_focus_scan','geometry_auto_exposure','lut_auto_exposure'):
            if type(getattr(self,name)) is not bool:
                raise ValueError(f'{name} 需要布尔值。')
        if not .1 <= self.focus_tolerance_mm <= 100:
            raise ValueError('聚焦距离测试的误差阈值须为 0.1～100 mm。')
        if self.image_region not in ('full', 'center', 'configured'):
            raise ValueError('未知图像重建范围。')
        validate_settings(self)
        if self.operation == 'direct':
            from .direct_plan import sweep
            sweep(self)
            if not self.target:
                raise ValueError('请选择 Direct-SGD 的目标图像。')
            return self
        if self.operation == 'lut':
            return self
        self.resolve_target_size()
        checker=self.operation=='geometry' and self.geometry_method=='checkerboard'
        alignment = self.operation == 'alignment'
        array = self.geometry_method == 'dot_array' or alignment
        if alignment:
            self.validate_alignment()
        registration = self.operation == 'registration'
        if registration and (not self.seed_result or self.mode == 'dual'):
            raise ValueError('目标图配准需要单片 SLM 和 Direct-SGD 起始结果。')
        if self.seed_result and self.operation in ('registration', 'feedback'):
            if self.mode == 'dual' or self.target_kind != 'file':
                raise ValueError('使用 Direct-SGD 起始相位时，请选择单片 SLM 和原始目标图文件。')
        if type(self.score_border_px) is not int or self.score_border_px < 0:
            raise ValueError('评分裁边需要非负整数。')
        self.validate_grid_policy()
        for name in ('feedback_auto_calibrate','feedback_online_model','model_background'):
            if type(getattr(self,name)) is not bool:
                raise ValueError(f'{name} 需要布尔值。')
        if not math.isfinite(self.observation_fov_scale) or not 1<=self.observation_fov_scale<=8:
            raise ValueError('外围观察视野倍率需要在 1～8 之间。')
        for name,low,high in (('feedback_max_retries',0,10),('feedback_verify_repeats',1,5),
                ('feedback_patience',1,10),('model_online_every',1,1000),
                ('model_online_epochs',1,100),('model_replay_size',8,256)):
            if type(getattr(self,name)) is not int or not low<=getattr(self,name)<=high:
                raise ValueError(f'{name} 需要整数 {low}～{high}。')
        for name,low,high in (('feedback_lr_decay',.1,.9),('feedback_min_lr',1e-7,1.),
                ('feedback_min_improvement',0.,.2),('model_learning_rate',1e-6,.05),
                ('model_validation_improvement',.001,.5)):
            value=getattr(self,name)
            if not math.isfinite(value) or not low<=value<=high:
                raise ValueError(f'{name} 需要在 {low}～{high} 之间。')
        if self.operation=='feedback' and (self.feedback_every!=1 or self.feedback_min_lr>self.learning_rate):
            raise ValueError('回环必须逐步实拍；最小步长不能大于初始学习率。')
        if self.mode not in ('slm1', 'slm2', 'dual') or self.operation not in ('generate', 'feedback', 'calibrate', 'geometry','registration','alignment','array_test'):
            raise ValueError('未知全息模式或操作。')
        for name, choices in {
            'initialization': ('random', 'gs'),
            'target_kind': ('file', 'cross', 'frame', 'asymmetric'),
            'target_fit': ('contain', 'cover', 'stretch'),
            'reference_source': ('slm', 'dmd', 'custom'), 'sizing_mode': ('reference', 'manual'),
            'camera_optical_path': ('direct', 'relay', 'unsupported'),
            'camera_profile': ('connected', 'toup', 'dvp'),
            'magnification_source': ('manual', 'calibrated'),
            'geometry_mapping': ('similarity', 'affine', 'perspective'),
            'array_mode': ('direct','optimized','split','full'),
            'geometry_method': ('probes', 'checkerboard', 'dot_array'),
            'geometry_pattern': ('sequential', 'asymmetric'),
            'geometry_assistance': ('automatic', 'manual', 'on_failure'),
            'geometry_detector': ('spot', 'ring'),
            'geometry_probe': ('focus', 'disk', 'axicon'),
        }.items():
            if getattr(self, name) not in choices:
                raise ValueError('无效选项：' + name)
        if self.camera_optical_path == 'unsupported' and not checker:
            raise ValueError('透镜参与全息传播需要相应传播模型；当前仅支持自由传播及目标平面的中继成像。')
        if self.operation == 'geometry' and self.mode == 'dual':
            raise ValueError('此入口标定单 SLM → 目标平面 → 相机；请选择 SLM1 或 SLM2。')
        for name, low, high in (('checker_cell_px',8,256),('checker_columns',3,15),('checker_rows',3,15)):
            value=getattr(self,name)
            if type(value) is not int or not low<=value<=high:
                raise ValueError(f'{name} 需要整数 {low}～{high}。')
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(key + ' 必须是有限数值。')
        for key in ('wavelength_nm', 'slm1_pitch_um', 'slm2_pitch_um', 'slm1_distance_mm',
                    'slm2_distance_mm', 'inter_slm_mm', 'sampling_um', 'learning_rate',
                    'target_width_um', 'target_height_um', 'camera_pitch_um', 'capture_timeout',
                    'reference_width', 'reference_height', 'reference_pitch_um',
                    'reference_physical_width_um', 'reference_physical_height_um', 'reconstruction_scale',
                    'sensor_pitch_x_um', 'sensor_pitch_y_um', 'binning_x', 'binning_y',
                    'relay_magnification', 'geometry_tolerance', 'geometry_width_um', 'geometry_height_um',
                    'geometry_spot_stability'):
            if getattr(self, key) <= 0:
                raise ValueError(key + ' 必须大于零。')
        if not 0 <= self.init_range_rad <= math.pi + 1e-6:
            raise ValueError('随机相位半范围需要在 0～π rad 之间；0 表示平相位起点。')
        if not 0 <= self.geometry_spot_max_fwhm <= 512 or not isinstance(self.geometry_search_roi,dict):
            raise ValueError('定位光斑最大半高全宽需为 0～512 px，搜索 ROI 必须是有效标注。')
        if not .05 <= self.geometry_spot_stability <= 10:
            raise ValueError('定位中心稳定性限值需为 0.05～10 px。')
        if not .2 <= self.geometry_exposure_target <= .85:
            raise ValueError('自动曝光目标需要在满量程的 20%～85% 之间。')
        if not 12 <= self.geometry_ring_radius <= 1024:
            raise ValueError('圆环分析半径需要在 12～1024 原始相机像素之间。')
        if self.geometry_probe_radius_um <= 0 or self.geometry_axicon_period_um <= 0:
            raise ValueError('圆形相位区半径和轴锥周期必须大于零。')
        if not (checker or array or registration) and self.geometry_probe != 'focus' and self.geometry_detector != 'ring':
            raise ValueError('圆形相位区与轴锥探测图案请使用圆环中心检测。')
        if not (checker or array or registration) and self.geometry_probe=='disk' and self.mode!='dual':
            key=self.active_slms[0]
            radius_limit=(min(self.shape(key))-5)*getattr(self,key+'_pitch_um')/2
            if self.geometry_probe_radius_um>=radius_limit:
                raise ValueError(f'圆形相位区半径应小于 {radius_limit:g} μm，以便边缘完整位于有效区域内。')
        uses_asm = not (checker or registration or alignment or (array and self.operation=='geometry'))
        if self.auto_grid_size and uses_asm:
            self.fit_grid()
        for key, low, high in (('grid_width', 32, self.grid_limit), ('grid_height', 32, self.grid_limit),
                               ('gs_iterations', 1, 1000),
                               ('geometry_repeats', 1, 5),
                               ('steps', 1, 20000), ('samples', 8, 1000), ('epochs', 1, 10000),
                               ('output_width', 16, 4096), ('output_height', 16, 4096), ('average_frames', 1, 100),
                               ('discard_frames', 0, 100), ('feedback_every', 1, 1000)):
            if key in ('grid_width', 'grid_height') and self.auto_grid_size and not uses_asm:
                continue  # Geometric probes and registration do not allocate this FFT grid.
            v = getattr(self, key)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f'{key} 需要整数 {low}～{high}。')
        for key in self.active_slms:
            ch, cw = self.control_shape(key)
            if type(ch) is not int or type(cw) is not int or not (8 <= ch <= 1920 and 8 <= cw <= 1920):
                raise ValueError(key + ' 控制点宽、高需要整数 8～1920。')
            h, w = self.shape(key)
            if type(h) is not int or type(w) is not int or not (8 <= h <= 1080 and 8 <= w <= 1920):
                raise ValueError(key + ' 有效区域超出 1920×1080 面板。')
        if self.settle_seconds < 0 or not 0 <= self.camera_dark < self.camera_white:
            raise ValueError('稳定时间或相机黑白电平无效。')
        if uses_asm:
            for k in self.active_slms:
                if self.propagation_pitch(k) > getattr(self, k + '_pitch_um'):
                    raise ValueError(f'{k.upper()} 数值采样不能粗于其硬件像素间距。')
            report = self.grid_report()
            if not report['fits']:
                raise ValueError('ASM 网格超过上限，需要 ' + self.describe_grids(report))
            for axis, label in (('width', '宽度'), ('height', '高度')):
                if report[axis] > getattr(self, 'grid_' + axis):
                    raise ValueError(f'ASM 网格{label}视野不足，需要 ' + self.describe_grids(report))
        if self.geometry_profile:
            from .geometry import validate_profile
            validate_profile(self.geometry_profile, self)
        if self.magnification_source == 'calibrated' and not self.geometry_profile:
            raise ValueError('请先载入并应用通过验证的几何标定。')
        if self.live and self.operation not in ('geometry','registration','alignment') and not self.mapping_confirmed:
            raise ValueError('请确认相机坐标映射、线性输出、固定曝光及黑白电平。')
        if self.operation not in ('calibrate', 'geometry', 'alignment', 'array_test') and self.target_kind == 'file' and not self.target:
            raise ValueError('请选择目标强度图。')
        return self

    def optical_signature(self):
        names = ('mode', 'wavelength_nm', 'grid_width', 'grid_height', 'sampling_um', 'gray_inverted',
                 'slm1_distance_mm', 'slm2_distance_mm', 'inter_slm_mm', 'output_width', 'output_height',
                 'target_width_um', 'target_height_um')
        result = {key: getattr(self, key) for key in names}
        extent = self.output_extent()
        if self.native_image and not all(math.isclose(a, b) for a, b in
                                         zip(extent, (self.target_width_um, self.target_height_um))):
            result['output_extent_um'] = list(extent)
        if self.uses_layer_grids:
            del result['sampling_um']
            result['layer_sampling_um'] = [self.propagation_pitch(k) for k in self.active_slms]
        from .lut import signature
        lut_signature = signature(self)
        if lut_signature:
            result['lut'] = lut_signature
        for slm in self.active_slms:
            for suffix in ('width', 'height', 'pitch_um'):
                name = slm + '_' + suffix
                result[name] = getattr(self, name)
        return result

    def matches_optical_signature(self, signature):
        if not isinstance(signature, dict):
            return False
        signature = dict(signature)
        if 'output_size' in signature:
            side = signature.pop('output_size')
            signature.setdefault('output_width', side)
            signature.setdefault('output_height', side)
        if 'grid_size' in signature:
            side = signature.pop('grid_size')
            signature.setdefault('grid_width', side)
            signature.setdefault('grid_height', side)
        return signature == self.optical_signature()

    def observation_signature(self):
        return {name:getattr(self,name) for name in (
            'camera_pitch_um','camera_center_x','camera_center_y','camera_angle_deg',
            'camera_flip_x','camera_flip_y','camera_dark','camera_white',
            'camera_optical_path','sensor_pitch_x_um','sensor_pitch_y_um',
            'binning_x','binning_y','relay_magnification','geometry_profile')}
