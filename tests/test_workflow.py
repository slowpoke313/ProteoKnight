import csv
from pathlib import Path
import numpy as np
import pytest
from proteoknight.data import Benchmark
from proteoknight.training import configuration,train,lock,evaluate,predict_fasta,check_lock
from proteoknight.models import build_model
from proteoknight.uncertainty import stochastic,infer_draws,digest
from proteoknight.features import ProteinDataset,loader
import torch

def toy(tmp):
    root=tmp/"custom"; d=root/"dataset"; d.mkdir(parents=True)
    seqs={"a":"ACDEFGHIK","b":"YWTSPQRMN","c":"ACACACAC","d":"YGYGYGYG","e":"ACDEACDE","f":"WYFWYFWY"}
    (d/"sequences.fasta").write_text("".join(f">{k}\\n{s}\\n" for k,s in seqs.items()).replace("\\n","\n"))
    for split,pair in zip(("train","validation","test"),(("a","b"),("c","d"),("e","f"))):
        with (d/f"binary_{split}.tsv").open("w",newline="") as f:
            w=csv.writer(f,delimiter="\t"); w.writerow(["task","label","accession","sequence_id","length","group_id","split"])
            for label,k in zip(("non_pvp","pvp"),pair): w.writerow(["binary",label,k,k,len(seqs[k]),k,split])
    return root,seqs

def test_split_overlap(tmp_path):
    root,_=toy(tmp_path); Benchmark(root,"binary",custom=True)
    p=root/"dataset/binary_test.tsv"; p.write_text(p.read_text().replace("\te\ttest","\ta\ttest"))
    with pytest.raises(ValueError,match="Cross-partition"): Benchmark(root,"binary",custom=True)

def test_train_lock_evaluate_predict(tmp_path):
    torch.set_num_threads(1)
    root,seqs=toy(tmp_path); b=Benchmark(root,"binary",custom=True)
    c=configuration(architecture="onehot",pretrained=False,device="cpu",epochs=1,batch=2,workers=0)
    run=tmp_path/"run"; train(b,run,c)
    with pytest.raises(FileNotFoundError): evaluate(b,run,tmp_path/"no_lock",device="cpu")
    lock(run); check_lock(run)
    evaluate(b,run,tmp_path/"eval",device="cpu")
    predict_fasta(run,seqs,tmp_path/"pred.tsv")
    assert len((tmp_path/"pred.tsv").read_text().splitlines())==7
    p=run/"config.json"; p.write_text(p.read_text()+" ")
    with pytest.raises(ValueError,match="lock"): check_lock(run)

def test_dropout_only_and_forward():
    torch.set_num_threads(1)
    m=build_model("googlenet",2,False)
    before=digest(m); drops=stochastic(m,True)
    assert len(drops)==1 and drops[0].p==.2
    assert all(not x.training for x in m.modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm))
    c=configuration(pretrained=False,device="cpu",workers=0,batch=2)
    ds=ProteinDataset(["ACDEFGHIKLMN","YWVTSRQPNMLK"],[0,1],c)
    y,det,draws=infer_draws(m,loader(ds,c),torch.device("cpu"),3)
    assert draws.shape==(2,3,2) and np.allclose(draws.sum(-1),1)
    assert digest(m)==before


def test_uncertainty_validation_lock_test(tmp_path):
    from proteoknight.uncertainty import run_stage
    from proteoknight.data import load
    torch.set_num_threads(1)
    root,_=toy(tmp_path); b=Benchmark(root,"binary",custom=True)
    c=configuration(pretrained=False,device="cpu",epochs=1,batch=2,workers=0)
    run=tmp_path/"model"; train(b,run,c); lock(run)
    out=tmp_path/"mc"
    run_stage(b,run,out,"validation",draws=3,device="cpu",workers=0)
    with pytest.raises(FileNotFoundError):
        run_stage(b,run,out,"test",draws=3,device="cpu",workers=0)
    run_stage(b,run,out,"lock",draws=3,device="cpu",workers=0)
    run_stage(b,run,out,"test",draws=3,device="cpu",workers=0)
    assert load(out/"test/thresholds.json")==load(out/"validation/thresholds.json")
    assert np.load(out/"test/mcd_draws.npy").shape==(2,3,2)
