"""Single-panel Direct-SGD and pitch/P/K sweeps, run in the external worker."""
from dataclasses import asdict, replace
import csv
import hashlib
import json
import math
import shutil

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .direct_plan import center_slices, direct_target, sweep, training_shape
from .lut import phase_to_gray


def transfer_function(shape, pitch, wavelength, z, method, device):
    # Compute in bounded strips even when both padding and supersampling are large.
    height, width = shape
    def frequencies(n):
        if method == 'fftfreq':
            return np.fft.fftshift(np.fft.fftfreq(n, d=pitch))
        edge = .5/pitch - .25/(n*pitch)
        return np.linspace(-edge, edge, n)
    fx, fy = frequencies(width), frequencies(height)
    limit_x, limit_y = (1/(wavelength*math.hypot(1, 2*z/(n*pitch))) for n in (width,height))
    kernel = torch.empty(shape, dtype=torch.complex64, device=device)
    for row in range(0, height, 64):
        y = fy[row:row+64, None]
        radial = fx**2 + y**2
        root = np.sqrt(np.maximum(wavelength**-2 - radial, 0))
        valid = (radial <= wavelength**-2) & (np.abs(fx) < limit_x) & (np.abs(y) < limit_y)
        if method == 'legacy':
            # The reference computes the carrier phase in float32 before sin/cos.
            angle = torch.as_tensor(2*math.pi*z*root, dtype=torch.float32, device=device)
            mask = torch.as_tensor(valid, device=device)
            strip = torch.complex(mask*angle.cos(), mask*angle.sin())
        else:
            phase = -2*math.pi*z*radial/(root + 1/wavelength)
            strip = torch.from_numpy((valid*np.exp(1j*phase)).astype(np.complex64))
        kernel[row:row+len(y)] = strip
    return torch.fft.ifftshift(kernel)


def propagate(field, kernel, k):
    h, w = field.shape
    if k > 1:
        field = field.repeat_interleave(k, 0).repeat_interleave(k, 1)
    fh, fw = field.shape
    dh, dw = kernel.shape[0]-fh, kernel.shape[1]-fw
    top, left = (dh+fh%2)//2, (dw+fw%2)//2
    padded = F.pad(field, (left, dw-left, top, dh-top))
    spectrum = torch.fft.fft2(torch.fft.ifftshift(padded), norm='ortho')
    output = torch.fft.fftshift(torch.fft.ifft2(kernel*spectrum, norm='ortho'))
    y, x = (dh+1-kernel.shape[0]%2)//2, (dw+1-kernel.shape[1]%2)//2
    field = output[y:y+fh,x:x+fw]
    return field.reshape(h,k,w,k).mean((1,3)) if k > 1 else field


def train_point(config, target, pitch_um, p, k, method, progress):
    device = target.device
    shape = tuple(n*p*k for n in target.shape)
    if device.type == 'cuda':
        # Even the bare forward pass needs the kernel, spectrum and its product.
        # Catch impossible requests before allocating the large transfer function.
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if 3 * math.prod(shape) * 8 > free_bytes + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device):
            raise ValueError(f'FFT 尺寸 {shape[1]}×{shape[0]} 超过当前可用显存，请减小 P、K 或有效区域。')
    kernel = transfer_function(shape, pitch_um*1e-6/k, config.wavelength_nm*1e-9,
                               config.direct_distance_mm/1000, method, device)
    generator = torch.Generator(device=device).manual_seed(config.direct_seed)
    phase = (torch.rand(target.shape, generator=generator, device=device)-.5).requires_grad_()
    roi = center_slices(target.shape, training_shape(config))
    reference = target[roi]
    scale = reference.mean().detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([{'params':[phase], 'lr':.008}, {'params':[scale], 'lr':.002}])
    for step in range(1, config.direct_steps+1):
        optimizer.zero_grad()
        prediction = propagate(torch.exp(1j*phase), kernel, k).abs()*scale
        loss = F.mse_loss(prediction[roi], reference)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == config.direct_steps:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError('Direct-SGD 损失非有限值。')
            progress(step, value)
    with torch.no_grad():
        prediction = propagate(torch.exp(1j*phase), kernel, k).abs()*scale
        loss = F.mse_loss(prediction[roi], reference).item()
        if not math.isfinite(loss):
            raise ValueError('Direct-SGD 最终损失非有限值。')
        radians = torch.remainder(phase + math.pi, 2*math.pi).cpu().numpy()
    if getattr(config, config.mode+'_lut_source') == 'measured':
        gray = phase_to_gray(radians,config,config.mode)
    else:
        codes = radians/(2*math.pi)*255
        gray = np.rint(255-codes if config.gray_inverted else codes).clip(0,255).astype(np.uint8)
    return gray, prediction.cpu().numpy(), loss


def preview(array, path):
    values = array-array.min()
    if values.max()>0:
        values /= values.max()
    Image.fromarray(np.rint(values*255).astype(np.uint8)).save(path)


def run_direct(config, root, emit):
    total, runs = sweep(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    amplitude = direct_target(config.target,config)
    target_digest = hashlib.sha256(amplitude.astype('<f4',copy=False).tobytes()).hexdigest()
    preview(amplitude, root/'target.png')
    emit('preview', kind='target', path=str(root/'target.png'))
    target = torch.from_numpy(amplitude).to(device)
    phases = root/'phase_for_slm'
    phases.mkdir()
    manifest = root/'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8-sig') as file:
        rows = csv.writer(file)
        rows.writerow(['pitch_um','P','K','kernel','seed','amplitude_mse','phase','result'])
        for index, (pitch,p,k,method) in enumerate(runs):
            tag = f'{index+1:03d}_{method}_{pitch:f}um_P{p}_K{k}'
            emit('log', message=f'{index+1}/{total} · {tag} · {device}')
            def progress(step, value):
                emit('metrics', simulation_loss=value)
                emit('progress', value=int(99*(index+step/config.direct_steps)/total),
                     message=f'{tag} · {step}/{config.direct_steps} · MSE {value:.6f}')
            gray, simulation, loss = train_point(config,target,float(pitch),p,k,method,progress)
            folder = root/tag
            (folder/config.mode).mkdir(parents=True)
            phase = folder/config.mode/'phase.png'
            Image.fromarray(gray).save(phase)
            copy = phases/(tag+'.png')
            shutil.copyfile(phase,copy)
            preview(simulation, folder/'simulation.png')
            emit('preview', kind='simulation', path=str(folder/'simulation.png'))
            point = replace(config,direct_kernel=method,direct_padding=str(p),direct_supersampling=str(k),
                            direct_start_um=float(pitch),direct_stop_um=float(pitch))
            result = folder/'result.json'
            result.write_text(json.dumps(dict(schema=1, config=asdict(point), paths={config.mode:str(phase.relative_to(folder))},
                effective_pitch_um=float(pitch), target_amplitude_sha256=target_digest, target_roi=training_shape(point),
                amplitude_mse=loss),ensure_ascii=False,indent=2),encoding='utf-8')
            rows.writerow([pitch,p,k,method,config.direct_seed,loss,copy.relative_to(root),result.relative_to(root)])
            file.flush()
    emit('result',path=str(result if total==1 else manifest),
         message=f'已导出 {total} 张相位图到 {phases}。可载入各组 result.json 应用相位。')
