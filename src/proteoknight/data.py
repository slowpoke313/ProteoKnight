"""Strict FASTA and manifest readers; no implicit random partitioning."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from .encoding import clean

LABELS = {"binary":["non_pvp","pvp"], "multi":["baseplate","major_capsid","major_tail","minor_capsid","minor_tail","other","portal","tail_fiber"]}
SPLITS=("train","validation","test")
FROZEN_SHA="c2306b4fd243f2501e8af259d4cc0be8cc1fe1eff19a19511ab7b0d1ededf237"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def sequence_id(s):
    return "s"+hashlib.sha256(s.encode()).hexdigest()

def fasta(path):
    records={}; key=None; chunks=[]
    def finish():
        if key is None: return
        if key in records: raise ValueError(f"Duplicate FASTA identifier: {key}")
        seq="".join(chunks)
        clean(seq)
        records[key]=seq
    with Path(path).open() as f:
        for line in f:
            line=line.strip()
            if not line: continue
            if line.startswith(">"):
                finish()
                if not line[1:].split(): raise ValueError("Empty FASTA identifier")
                key=line[1:].split()[0]; chunks=[]
            elif key is None: raise ValueError("Sequence before FASTA header")
            else: chunks.append(line)
    finish()
    if not records: raise ValueError("Empty FASTA")
    return records

def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def write_rows(path,rows):
    rows=list(rows)
    if not rows: raise ValueError("No rows")
    with Path(path).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t")
        w.writeheader(); w.writerows(rows)

def dump(path,obj):
    with Path(path).open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write("\n")

def load(path):
    return json.loads(Path(path).read_text())

def verify_frozen(path):
    path=Path(path).resolve()
    if sha(path/"SHA256SUMS.json")!=FROZEN_SHA:
        raise ValueError("Not the paper's frozen v3 manifest")
    subprocess.run([sys.executable,str(path/"pipeline.py"),"check","--frozen",str(path)],check=True)

class Benchmark:
    """Load one task from immutable E1 layout, or a separately declared custom dataset.

    A custom dataset uses dataset/sequences.fasta and dataset/{task}_{split}.tsv.
    Custom group IDs are user supplied; disjointness is checked, not biological homology.
    """
    def __init__(self,root,task,custom=False):
        self.root=Path(root).resolve(); self.task=task; self.custom=custom
        if task not in LABELS: raise ValueError("Unknown task")
        if not custom: verify_frozen(self.root)
        base=self.root/"dataset"
        self.paths={"fasta":base/"sequences.fasta",**{s:base/f"{task}_{s}.tsv" for s in SPLITS}}
        self.seqs=fasta(self.paths["fasta"])
        self.rows={s:read_rows(self.paths[s]) for s in SPLITS}
        self.labels=LABELS[task]
        owners={}; labels_by_sequence={}
        for split,rows in self.rows.items():
            if not rows: raise ValueError(f"Empty {split}")
            for r in rows:
                sid=r["sequence_id"]; seq=self.seqs[sid]
                if r["split"]!=split or r["label"] not in self.labels or int(r["length"])!=len(seq) or r.get("task",task)!=task:
                    raise ValueError(f"Invalid manifest row: {r}")
                if not r["group_id"] or not r["accession"]: raise ValueError("Missing identifiers")
                for key in (("group",r["group_id"]),("accession",r["accession"]),("raw",sequence_id(seq)),("clean",sequence_id(clean(seq))),("id",sid)):
                    if owners.setdefault(key,split)!=split: raise ValueError(f"Cross-partition overlap: {key}")
                if labels_by_sequence.setdefault(sequence_id(seq),r["label"])!=r["label"]:
                    raise ValueError("Contradictory labels")
                if not custom and sid!=sequence_id(seq): raise ValueError("Sequence hash mismatch")
        self.hashes={k:sha(v) for k,v in self.paths.items()}
    def check(self):
        if self.hashes!={k:sha(v) for k,v in self.paths.items()}: raise ValueError("Benchmark changed")
