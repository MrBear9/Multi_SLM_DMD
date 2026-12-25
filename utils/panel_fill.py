"""Native-pixel surround shared by panel previews, SDKs and DMD uploads."""
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PanelFill:
    gray: int = 0
    width: int = 0

    @classmethod
    def from_settings(cls, settings, key):
        gray = settings.get(key + 'BackgroundSpinBox', 0)
        width = settings.get(key + 'FadeSpinBox', 0)
        if key == 'dmd' and settings.get('dmdPixelModeComboBox') == '1 位二值':
            return cls(255 if gray >= 128 else 0, 0)
        return cls(gray, width)

    @property
    def enabled(self):
        return bool(self.gray or self.width)

    def color(self, mode):
        if mode.startswith('I;16') or mode == 'I':
            return self.gray * 257
        if mode in ('RGB', 'RGBA'):
            return (self.gray,) * 3 + ((255,) if mode == 'RGBA' else ())
        return self.gray

    def _extend(self, image, color):
        # Only touch the four margins. Multiplying two smoothstep weights at
        # corners avoids seams and keeps every original sample unchanged.
        n = self.width
        data = np.asarray(image)
        pixels = np.pad(data, [(n, n), (n, n)] + [(0, 0)] * (data.ndim - 2), mode='edge')
        t = np.arange(1, n + 1, dtype=np.float32) / (n + 1)
        weights = t * t * (3 - 2 * t)
        base = np.asarray(color, dtype=np.float32)
        for axis in (0, 1):
            rows = pixels.swapaxes(0, axis)
            alpha = weights.reshape((n,) + (1,) * (rows.ndim - 1))
            for strip in (rows[:n], rows[:-n-1:-1]):
                strip[:] = np.rint(base + (strip - base) * alpha)
        return Image.fromarray(pixels)

    def canvas(self, image, transform, size, origin):
        """Extend before rotating, so even oblique edges follow the source."""
        binary = image.mode == '1' and not self.width and self.gray in (0, 255)
        if self.enabled and not binary and image.mode not in ('L', 'I;16', 'I', 'RGB'):
            if image.mode == '1':
                with image.convert('L') as gray:
                    return self.canvas(gray, transform, size, origin)
            with image.convert('RGBA') as rgba, Image.new('RGB', image.size, self.color('RGB')) as rgb:
                rgb.paste(rgba, mask=rgba.getchannel('A'))
                return self.canvas(rgb, transform, size, origin)
        color = self.color(image.mode)
        panel = Image.new(image.mode, size, color)
        if not self.width or (transform.angle % 90 == 0 and origin == (0, 0)
                              and transform.output_size(image.size) == size):
            with transform.apply_pil(image, fill=color) as oriented:
                panel.paste(oriented, origin)
            return panel
        w, h = transform.output_size(image.size)
        with self._extend(image, color) as extended, transform.apply_pil(extended, fill=color) as oriented:
            x, y = origin
            panel.paste(oriented, (x - (oriented.width-w)//2, y - (oriented.height-h)//2))
        if transform.angle % 90:
            # Padding can change Pillow's nearest-neighbour rounding. Restore
            # the exact unpadded rotation, including genuine zero-valued pixels.
            # Pillow's masked paste can truncate I;16 samples, so select them
            # at their native depth before the final unmasked paste.
            with Image.new('L', image.size, 255) as mask, transform.apply_pil(mask) as footprint, \
                    transform.apply_pil(image) as original, panel.crop((x, y, x+w, y+h)) as region:
                pixels = np.array(region)
                valid = np.asarray(footprint) != 0
                pixels[valid] = np.asarray(original)[valid]
                with Image.fromarray(pixels) as restored:
                    panel.paste(restored, origin)
        return panel
