"""RGB walk, matching the archived default for supported nonempty sequences."""
from dataclasses import dataclass, asdict
from typing import Mapping
import math
import random
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw

AA = "ACDEFGHIKLMNPQRSTVWY"
AMBIGUOUS = "XBZJ"
PALETTE = {'A': (255, 0, 0), 'C': (255, 255, 0), 'D': (0, 234, 255), 'E': (170, 0, 255), 'F': (255, 127, 0), 'G': (191, 255, 0), 'H': (0, 149, 255), 'I': (255, 0, 170), 'K': (237, 185, 185), 'L': (185, 215, 237), 'M': (231, 233, 185), 'N': (220, 185, 237), 'P': (185, 237, 224), 'Q': (143, 35, 35), 'R': (35, 98, 143), 'S': (143, 106, 35), 'T': (107, 35, 143), 'V': (115, 115, 155), 'W': (204, 204, 204), 'Y': (0, 64, 255)}

def clean(sequence: str) -> str:
    """Match E3: accept uppercase canonical residues and X/B/Z/J; strip the latter."""
    invalid = set(sequence) - set(AA + AMBIGUOUS)
    if invalid:
        raise ValueError(f"Unsupported residues: {sorted(invalid)}")
    result = sequence.translate(str.maketrans("", "", AMBIGUOUS))
    if not result:
        raise ValueError("No canonical residues remain")
    return result

@dataclass(frozen=True)
class EncoderConfig:
    canvas: int = 640
    radius: float = 15
    point: int = 2
    palette: str = AA
    angles: str = AA
    mono: bool = False

    def __post_init__(self):
        if type(self.canvas) is not int or self.canvas < 2 or type(self.point) is not int or self.point < 0:
            raise ValueError("Invalid canvas or point size")
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Radius must be positive and finite")
        for order in (self.palette, self.angles):
            if len(order) != 20 or set(order) != set(AA):
                raise ValueError("Mappings must be permutations of the 20 canonical residues")

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

class KnightEncoder:
    def __init__(self, config: EncoderConfig | None = None, **kwargs):
        if config is not None and kwargs:
            raise ValueError("Pass config or keyword settings, not both")
        self.config = config or EncoderConfig(**kwargs)
        c = self.config
        self.colors = {a: (255,255,255) if c.mono else PALETTE[b] for a,b in zip(AA,c.palette)}
        self.steps = {a: (int(c.radius*math.cos(math.radians(18*c.angles.index(a)))),
                          -int(c.radius*math.sin(math.radians(18*c.angles.index(a))))) for a in AA}
        p = c.point
        mask = Image.new("1",(2*p+1,2*p+1))
        ImageDraw.Draw(mask).ellipse((0,0,2*p,2*p),fill=1)
        self.offsets = [(i-p,j-p) for j in range(2*p+1) for i in range(2*p+1) if mask.getpixel((i,j))]

    def _render(self, sequence, geometry=False):
        s = clean(sequence)
        c = self.config
        n,p = c.canvas,c.point
        x=y=n//2
        image=Image.new("RGB",(n,n),"black")
        draw=ImageDraw.Draw(image)
        seen=set(); resets=0; footprint=0
        for a in s:
            dx,dy=self.steps[a]; x+=dx; y+=dy
            if x<=0 or x>=n or y<=0 or y>=n:
                x=y=n//2; resets+=1
            draw.ellipse((x-p,y-p,x+p,y+p),fill=self.colors[a])
            if geometry:
                seen.add((x,y))
                footprint += len(self.offsets) if p<=x<n-p and p<=y<n-p else sum(0<=x+u<n and 0<=y+v<n for u,v in self.offsets)
        if not geometry:
            return image
        occupied=int(np.count_nonzero(np.any(np.asarray(image),axis=2)))
        return image, dict(length=len(sequence),encoded_length=len(s),resets=resets,
            reset_fraction=resets/len(s),center_revisit=1-len(seen)/len(s),
            pixel_overdraw=1-occupied/footprint if footprint else 0,
            occupied_pixels=occupied,footprint=footprint)

    def encode(self, sequence: str) -> Image.Image:
        """Return a fresh native RGB image. No disk writes or shared mutable cursor."""
        return self._render(sequence)

    def encode_with_stats(self, sequence: str):
        return self._render(sequence, True)

    def resized(self, sequence: str, size: int=224):
        return self.encode(sequence).resize((size,size),Image.Resampling.BILINEAR)

def _perm(seed):
    rng=random.Random(seed)
    while True:
        a=list(AA); rng.shuffle(a)
        if all(x!=y for x,y in zip(a,AA)):
            return "".join(a)

def variants() -> Mapping[str,EncoderConfig]:
    """E4 fixed design grid, not a test-driven search."""
    return {"original":EncoderConfig(),"mono":EncoderConfig(mono=True),
            "rgb_perm1":EncoderConfig(palette=_perm(4101)), "rgb_perm2":EncoderConfig(palette=_perm(4102)),
            "angle_perm1":EncoderConfig(angles=_perm(4201)), "angle_perm2":EncoderConfig(angles=_perm(4202)),
            "radius8":EncoderConfig(radius=8),"radius30":EncoderConfig(radius=30),
            "canvas320":EncoderConfig(canvas=320),"canvas1280":EncoderConfig(canvas=1280),
            "scale320":EncoderConfig(canvas=320,radius=7.5,point=1),
            "scale1280":EncoderConfig(canvas=1280,radius=30,point=4)}
