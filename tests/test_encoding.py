import importlib.util
from pathlib import Path
import random
import numpy as np
import pytest
from proteoknight import KnightEncoder, EncoderConfig, variants
from proteoknight.encoding import AA, clean
ROOT=Path(__file__).resolve().parents[1]

def test_original_pixel_equivalence():
    spec=importlib.util.spec_from_file_location("legacy",ROOT/"ProteoKnight-main/Dataset_Creation/SequenceEncoder.py")
    old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    rng=random.Random(42)
    seqs=[AA,"A"*2000,"Y"*2000,"AXJBZC","AC"*600]+["".join(rng.choices(AA+"XBZJ",k=n)) for n in (20,100,250,500,1000,2500) for _ in range(8)]
    enc=KnightEncoder()
    for seq in seqs:
        ref=old.SequenceEncoder(seq=seq).image
        actual=enc.encode(seq)
        assert np.array_equal(np.asarray(ref),np.asarray(actual))
        assert np.array_equal(np.asarray(ref.resize((224,224),2)),np.asarray(enc.resized(seq)))
        ref.close(); actual.close()

def test_geometry_reset_and_reuse():
    e=KnightEncoder(EncoderConfig(canvas=32,radius=15))
    im,g=e.encode_with_stats("A"*20)
    assert g["resets"]>0 and 0<=g["pixel_overdraw"]<=1
    assert np.array_equal(np.asarray(im),np.asarray(e.encode("A"*20)))

def test_invalid_and_mapping():
    for s in ("","XBZJ","AU","ac"):
        with pytest.raises(ValueError): clean(s)
    with pytest.raises(ValueError): EncoderConfig(palette="A"*20)
    assert len(variants())==12
    assert variants()["rgb_perm1"].palette=="GSFLKNYMAVIQCREWPHTD"
    assert variants()["angle_perm2"].angles=="MECQYLIDHRASNKTWGFVP"
