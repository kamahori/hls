"""Audio and image shapes shared by the compiler and checkpoint adapters."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Codec:
    sample_rate: int
    hop: int
    quantizers: int
    latent_dim: int = 0
    ceil: bool = True
    pad: int = 0


CODECS = {
    "dac_44k": Codec(44100, 512, 9, ceil=False),
    "encodec_24k": Codec(24000, 320, 8),
    "mimi": Codec(24000, 1920, 32),
    "xcodec2": Codec(16000, 320, 1, pad=320),
    "vibevoice_tokenizer": Codec(24000, 3200, 0, latent_dim=64, ceil=False),
}


def frames(c, seconds):
    n = round(seconds * c.sample_rate) + c.pad
    return math.ceil(n / c.hop) if c.ceil else n // c.hop


@dataclass(frozen=True)
class Encoder:
    output: str
    mean_std: tuple
    patch: int
    dim: int

    def shape(self, resolution):
        if self.output == "features":
            return ((resolution // self.patch) ** 2 + 1, self.dim)
        if self.output == "embedding":
            return (self.dim,)
        return (resolution, resolution)


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
ENCODERS = {
    "dinov2_large": Encoder("features", IMAGENET, 14, 1024),
    "siglip2_so400m": Encoder("embedding", HALF, 14, 1152),
    "depth_anything_v2_s": Encoder("depth", IMAGENET, 14, 0),
}
