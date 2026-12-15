#!/usr/bin/env python3
"""ProteoKnight E1: audit, global clustering, split verification and freeze."""
import argparse, csv, hashlib, itertools, json, random, re, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ('train','validation','test')
RATIOS = (0.70,0.15,0.15)
BINARY = ('non_pvp','pvp')
MULTI = ('baseplate','major_capsid','major_tail','minor_capsid','minor_tail','other','portal','tail_fiber')
CLASSES = tuple(('binary',x) for x in BINARY)+tuple(('multi',x) for x in MULTI)
FIELDS = ('task','label','accession','sequence_id','length','file','header')
AA = set('ACDEFGHIKLMNPQRSTVWYXBZJ')

def sha(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def js(p,obj): p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def table(p,fields,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n',extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def readtable(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))
def fasta(p):
    head=None; seq=[]
    with p.open(encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            if line.startswith('>'):
                if head is not None: yield head,''.join(seq).upper()
                head=line[1:].strip(); seq=[]
                if not head: raise ValueError(f'Empty FASTA header: {p}')
            else:
                if head is None: raise ValueError(f'Sequence before header: {p}')
                seq.append(''.join(line.split()))
    if head is not None: yield head,''.join(seq).upper()

def load(root):
    rows=[]; sequences={}; hashes={}
    for task,label in CLASSES:
        rel=Path('Binary' if task=='binary' else 'Multi')/(label+('.fa' if task=='binary' else '.fasta'))
        p=root/rel; hashes[str(rel)]=filehash(p)
        for head,seq in fasta(p):
            sid='s'+sha(seq.encode()); sequences[sid]=seq
            rows.append(dict(task=task,label=label,accession=head.split()[0],sequence_id=sid,length=len(seq),file=str(rel),header=head))
    return rows,sequences,hashes

def writefa(p,ids,seqs):
    with p.open('w') as f:
        for sid in sorted(ids):
            f.write('>'+sid+'\n'); seq=seqs[sid]
            for i in range(0,len(seq),80): f.write(seq[i:i+80]+'\n')

def audit(root,out,upstream=None):
    rows,seqs,hashes=load(root); out.mkdir(parents=True,exist_ok=True)
    table(out/'raw_records.tsv',FIELDS,rows); js(out/'input_sha256.json',hashes)
    labels=defaultdict(set); accseq=defaultdict(set); acc_labels=defaultdict(set); pvp=set(); multi=set()
    for r in rows:
        t,l,a,s=(r[k] for k in ('task','label','accession','sequence_id'))
        labels[t,s].add(l); accseq[a].add(s); acc_labels[t,a].add(l)
        if t=='binary' and l=='pvp': pvp.add((a,s))
        if t=='multi': multi.add((a,s))
    bconf={s for (t,s),ls in labels.items() if t=='binary' and len(ls)>1}
    mconf={s for (t,s),ls in labels.items() if t=='multi' and len(ls)>1}
    aconf={a for a,ss in accseq.items() if len(ss)>1}
    ma={a for (t,a),ls in acc_labels.items() if t=='multi' and len(ls)>1}
    invalid={s for s,v in seqs.items() if not v or set(v)-AA or not set(v)-set('XBZJ')}
    keep=[]; excluded=[]; seen=set(); mismatches=[]; tail=[]
    for r in rows:
        t,l,a,s=(r[k] for k in ('task','label','accession','sequence_id')); why=[]
        if s in invalid: why.append('unsupported_or_empty_sequence')
        if a in aconf: why.append('accession_sequence_conflict')
        if s in bconf: why.append('binary_exact_sequence_label_conflict')
        if t=='multi':
            if s in mconf: why.append('multi_exact_sequence_label_conflict')
            if a in ma: why.append('multi_accession_label_conflict')
            if (a,s) not in pvp: why.append('multi_not_matching_binary_pvp')
        key=(t,l,a,s)
        if key in seen: why.append('repeated_identical_record')
        seen.add(key)
        if why: excluded.append({**r,'reason':';'.join(why)})
        else: keep.append(r)
        if t=='binary' and l=='pvp' and (a,s) not in multi: mismatches.append({**r,'issue':'binary_pvp_absent_from_multi'})
        if t=='multi' and (a,s) not in pvp: mismatches.append({**r,'issue':'multi_absent_from_binary_pvp'})
        if t=='multi' and l in ('major_tail','minor_tail'):
            h=r['header'].lower(); expected=l.replace('_',' '); other=('minor tail' if l=='major_tail' else 'major tail')
            tail.append({**r,'expected_phrase':expected,'expected_present':int(expected in h),'opposite_present':int(other in h)})
    table(out/'eligible_records.tsv',FIELDS,keep); table(out/'quarantine.tsv',FIELDS+('reason',),excluded)
    table(out/'binary_multi_mismatch.tsv',FIELDS+('issue',),mismatches)
    table(out/'tail_annotation_audit.tsv',FIELDS+('expected_phrase','expected_present','opposite_present'),tail)
    # Exact source comparison if author has recovered a matching ten-file upstream snapshot.
    upinfo={'status':'not_supplied'}
    if upstream:
        ur,us,uh=load(upstream); js(out/'upstream_sha256.json',uh)
        def keys(rs): return {(r['task'],r['label'],r['accession'],r['sequence_id']):r for r in rs}
        lk,uk=keys(rows),keys(ur)
        differences=[{**lk[k],'issue':'archive_only'} for k in sorted(lk.keys()-uk.keys())]+[{**uk[k],'issue':'upstream_only'} for k in sorted(uk.keys()-lk.keys())]
        table(out/'upstream_differences.tsv',FIELDS+('issue',),differences)
        upinfo={'status':'compared','archive_only':len(lk.keys()-uk.keys()),'upstream_only':len(uk.keys()-lk.keys()),'header_differences':sum(lk[k]['header']!=uk[k]['header'] for k in lk.keys()&uk.keys())}
    counts=[]
    for t,l in CLASSES:
        rr=[r for r in rows if (r['task'],r['label'])==(t,l)]; kk=[r for r in keep if (r['task'],r['label'])==(t,l)]
        counts.append(dict(task=t,label=l,raw=len(rr),eligible=len(kk),quarantined=len(rr)-len(kk),raw_unique_sequences=len({r['sequence_id'] for r in rr}),eligible_unique_sequences=len({r['sequence_id'] for r in kk})))
    table(out/'audit_class_counts.tsv',tuple(counts[0]),counts)
    summary=dict(raw_records=len(rows),binary_records=sum(r['task']=='binary' for r in rows),multi_records=sum(r['task']=='multi' for r in rows),unique_raw_sequences=len(seqs),eligible_records=len(keep),quarantined_records=len(excluded),binary_conflicting_sequences=len(bconf),multi_conflicting_sequences=len(mconf),multi_conflicting_accessions=sorted(ma),accessions_with_sequence_conflicts=len(aconf),invalid_sequences=len(invalid),binary_pvp_missing_from_multi=len(pvp-multi),multi_missing_from_binary_pvp=len(multi-pvp),upstream=upinfo,tail_header_counts={l:{'rows':sum(r['label']==l for r in tail),'expected_present':sum(r['expected_present'] for r in tail if r['label']==l),'opposite_present':sum(r['opposite_present'] for r in tail if r['label']==l)} for l in ('major_tail','minor_tail')})
    js(out/'audit_summary.json',summary); print(json.dumps(summary,indent=2),flush=True)
    return rows,keep,seqs

class DSU:
    def __init__(self,ids): self.p={s:s for s in ids}; self.n={s:1 for s in ids}
    def find(self,x):
        while self.p[x]!=x: self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return False
        if (self.n[a],a)<(self.n[b],b): a,b=b,a
        self.p[b]=a; self.n[a]+=self.n[b]; return True
    def groups(self):
        g=defaultdict(list)
        for x in self.p:g[self.find(x)].append(x)
        return {min(v):sorted(v) for v in g.values()}

def partition(dsu,keep,seed):
    groups=dsu.groups(); owner={s:g for g,ss in groups.items() for s in ss}; idx={c:i for i,c in enumerate(CLASSES)}
    n=len(CLASSES)
    # Three equally weighted class-wise objectives: records, unique sequences, groups.
    vectors=defaultdict(lambda:[0]*(3*n)); distinct=set(); presence=set()
    for r in keep:
        j=idx[r['task'],r['label']]; g=owner[r['sequence_id']]
        vectors[g][j]+=1
        distinct.add((g,j,r['sequence_id'])); presence.add((g,j))
    for g,j,s in distinct: vectors[g][n+j]+=1
    for g,j in presence: vectors[g][2*n+j]+=1
    totals=[sum(v[j] for v in vectors.values()) for j in range(3*n)]
    if min(totals)==0: raise RuntimeError('At least one class has no eligible records')
    target=[[t*r for t in totals] for r in RATIOS]
    # Use 1/(ratio * total^2), not 1/(ratio^2 * total^2):
    # prevents the initial greedy step favoring small partitions merely due to their size.
    weights=[[1/(r*t*t) for t in totals] for r in RATIOS]
    best=None
    for trial in range(8):
        rng=random.Random(seed+trial); loads=[[0]*(3*n) for _ in SPLITS]; assign={}
        order=sorted(vectors,key=lambda g:(-max(v/t for v,t in zip(vectors[g],totals)),-sum(vectors[g][:n]),rng.random(),g))
        for g in order:
            v=vectors[g]; active=[(j,x) for j,x in enumerate(v) if x]; costs=[]
            for i in range(3):
                delta=sum((2*(loads[i][j]-target[i][j])*x+x*x)*weights[i][j] for j,x in active)
                costs.append((delta,rng.random(),i))
            i=min(costs)[2]; assign[g]=i
            for j,x in active: loads[i][j]+=x
        loss=sum((loads[i][j]-target[i][j])**2*weights[i][j] for i in range(3) for j in range(3*n))
        missing=sum(x==0 for v in loads for x in v[:n])
        if best is None or (missing,loss)<best[:2]:best=(missing,loss,assign,loads)
    missing,loss,assign,loads=best
    if missing: raise RuntimeError('Cannot populate every class in every split; inspect giant groups or change allocation protocol before training.')
    assignment={s:SPLITS[assign[g]] for s,g in owner.items() if g in assign}
    return owner,assignment,[v[:n] for v in loads],loss

def run(cmd,log):
    print('Running:', ' '.join(map(str,cmd)),flush=True)
    with log.open('w') as f:
        f.write('COMMAND: '+json.dumps(list(map(str,cmd)))+'\n'); f.flush()
        p=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT)
    if p.returncode: raise RuntimeError(f'Command failed ({p.returncode}); inspect {log}')

def manifests(out,keep,owner,assignment,seqs,dsu,loads,loss):
    out.mkdir(); allrows=[{**r,'group_id':owner[r['sequence_id']],'split':assignment[r['sequence_id']]} for r in keep]
    allrows.sort(key=lambda r:(r['task'],r['split'],r['label'],r['accession']))
    fields=FIELDS+('group_id','split'); table(out/'manifest.tsv',fields,allrows)
    counts=[]
    for t,l in CLASSES:
        total=sum(r['task']==t and r['label']==l for r in allrows)
        for split,ratio in zip(SPLITS,RATIOS):
            rr=[r for r in allrows if (r['task'],r['label'],r['split'])==(t,l,split)]
            counts.append(dict(task=t,label=l,split=split,records=len(rr),unique_sequences=len({r['sequence_id'] for r in rr}),groups=len({r['group_id'] for r in rr}),fraction=round(len(rr)/total,6),target=ratio,absolute_deviation_pp=round(100*abs(len(rr)/total-ratio),3)))
    table(out/'class_split_counts.tsv',tuple(counts[0]),counts)
    table(out/'global_groups.tsv',('sequence_id','group_id','split'),({'sequence_id':s,'group_id':g,'split':assignment.get(s,'excluded_only')} for s,g in sorted(owner.items())))
    ids={r['sequence_id'] for r in allrows}; writefa(out/'sequences.fasta',ids,seqs)
    for t in ('binary','multi'):
        for split in SPLITS:
            table(out/f'{t}_{split}.tsv',fields,(r for r in allrows if r['task']==t and r['split']==split))
    return ids,counts

def build(args):
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    raw,keep,seqs=audit(args.data.resolve(),out/'audit',args.upstream)
    valid={s for s,v in seqs.items() if v and not(set(v)-AA) and set(v)-set('XBZJ')}; dsu=DSU(sorted(valid))
    # Also group strings that become identical when Knight's skipped symbols are removed.
    effective={}; extra=0
    for s in sorted(valid):
        k=seqs[s].translate(str.maketrans('','','XBZJ'))
        if k in effective: extra+=dsu.union(s,effective[k])
        else:effective[k]=s
    mm=shutil.which(args.mmseqs)
    if not mm: raise RuntimeError('mmseqs not found; install MMseqs2 first')
    version=subprocess.check_output([mm,'version'],text=True).strip()
    settings=dict(cluster_workflow='single-step',cluster_mode=1,allocation_objective='equal-weight class-wise record, distinct-sequence and group counts; squared deviations divided by ratio * total^2',identity=0.70,bidirectional_coverage=0.80,evalue=1000,cluster_sensitivity=7.5,search_sensitivity=7.5,max_seqs=args.max_seqs,threads=args.threads,split_memory_limit=args.memory,seed=args.seed,ratios=dict(zip(SPLITS,RATIOS)),mmseqs_version=version,python=sys.version,encoder_equivalence_unions=extra,ambiguity_policy='quarantine conflicting labels; retain distinct accessions with same sequence/label; group all valid raw sequences including excluded records; skip XBZJ for extra equivalence grouping')
    if args.reuse_run: settings['reused_verified_groups_from']=str(args.reuse_run.resolve())
    js(out/'settings.json',settings); shutil.copy2(Path(__file__),out/'pipeline.py'); shutil.copy2(Path(__file__).with_name('proposed_training_config.json'),out/'proposed_training_config.json')
    writefa(out/'global_input.fasta',valid,seqs)
    common=['--min-seq-id','0.7','-c','0.8','--cov-mode','0','--alignment-mode','3','--seq-id-mode','0','-e','1000','-s','7.5','--threads',str(args.threads),'--split-memory-limit',args.memory,'--max-seqs',str(args.max_seqs),'--mask','0','--comp-bias-corr','0']
    if args.reuse_run:
        previous=args.reuse_run.resolve()
        report=json.loads((previous/'verification_pass.json').read_text())
        if report['status']!='PASS' or report['directed_hits']!=0:
            raise RuntimeError('Reuse requires a previously verified candidate')
        expected=json.loads((previous/'candidate_sha256.json').read_text())
        if any(not (previous/k).is_file() or filehash(previous/k)!=h for k,h in expected.items()):
            raise RuntimeError('Previous candidate evidence changed; cannot reuse')
        if json.loads((previous/'audit'/'input_sha256.json').read_text())!=json.loads((out/'audit'/'input_sha256.json').read_text()):
            raise RuntimeError('Input fingerprints differ; cannot reuse')
        prior=json.loads((previous/'settings.json').read_text())
        for k in ('identity','bidirectional_coverage','evalue','cluster_sensitivity','search_sensitivity','max_seqs','mmseqs_version','ambiguity_policy','cluster_mode','cluster_workflow'):
            if prior.get(k)!=settings[k]: raise RuntimeError('Previous setting differs: '+k)
        gfile=previous/'candidate'/'global_groups.tsv'
        if 'candidate/global_groups.tsv' not in expected: raise RuntimeError('Previous group file is not covered by candidate checksums')
        gr=readtable(gfile)
        if len(gr)!=len(valid) or {r['sequence_id'] for r in gr}!=valid:
            raise RuntimeError('Previous group membership does not cover exact current input IDs')
        representatives={}
        for r in gr:
            s,g=r['sequence_id'],r['group_id']
            if g in representatives: dsu.union(s,representatives[g])
            else: representatives[g]=s
        # Retain original clustering evidence and document prior verified group unions.
        for name in ('initial_cluster.tsv','cluster.log'):
            shutil.copy2(previous/name,out/name)
        for name,source in [('reused_global_groups.tsv',gfile),('reused_settings.json',previous/'settings.json'),('reused_verification_pass.json',previous/'verification_pass.json'),('reused_verification_rounds.json',previous/'verification_rounds.json'),('reused_candidate_sha256.json',previous/'candidate_sha256.json')]:
            shutil.copy2(source,out/'audit'/name)
        print('Reused verified group membership; new partition and independent cross-split searches follow.',flush=True)
    else:
        run([mm,'easy-cluster',out/'global_input.fasta',out/'initial',out/'cluster_tmp',*common,'--cluster-mode','1','--single-step-clustering','1','--remove-tmp-files','1'],out/'cluster.log')
        seen=set()
        with (out/'initial_cluster.tsv').open() as f:
            for line in f:
                a,b=line.rstrip('\n').split('\t'); dsu.union(a,b); seen.update((a,b))
        if seen!=valid: raise RuntimeError(f'Clustering omitted {len(valid-seen)} input IDs')
    eligible={r['sequence_id'] for r in keep}; audit_rounds=[]
    for it in range(1,args.max_rounds+1):
        rd=out/f'round_{it:02d}'; rd.mkdir(); owner,assignment,loads,loss=partition(dsu,keep,args.seed)
        for sp in SPLITS: writefa(rd/f'{sp}.fasta',(s for s in eligible if assignment[s]==sp),seqs)
        n=0; merges=0; reports=[]
        for a,b in itertools.permutations(SPLITS,2):
            stem=f'{a}_vs_{b}'; result=rd/f'{stem}.tsv'
            run([mm,'easy-search',rd/f'{a}.fasta',rd/f'{b}.fasta',result,rd/f'{stem}_tmp',*common,'--format-output','query,target,pident,qcov,tcov,alnlen,evalue,bits','--remove-tmp-files','1'],rd/f'{stem}.log')
            hits=0
            with result.open() as f:
                for line in f:
                    q,t,*metrics=line.rstrip('\n').split('\t')
                    if assignment[q]!=a or assignment[t]!=b or q not in eligible or t not in eligible: raise RuntimeError('Unexpected search pair')
                    hits+=1; merges+=dsu.union(q,t)
            n+=hits; reports.append(dict(query_split=a,target_split=b,directed_hits=hits))
        table(rd/'search_counts.tsv',('query_split','target_split','directed_hits'),reports)
        audit_rounds.append(dict(round=it,directed_hits=n,groups_merged=merges,allocation_loss=loss)); js(out/'verification_rounds.json',audit_rounds)
        if n==0:
            ids,counts=manifests(out/'candidate',keep,owner,assignment,seqs,dsu,loads,loss)
            # Programmatic cross-task checks for accession, exact sequence, group and encoder-effective string.
            for key in ('accession','sequence_id','group_id'):
                d=defaultdict(set)
                for r in readtable(out/'candidate'/'manifest.tsv'):d[r[key]].add(r['split'])
                if any(len(v)>1 for v in d.values()):raise RuntimeError(f'{key} crosses splits')
            js(out/'verification_pass.json',dict(status='PASS',final_round=it,directed_hits=0,searches=reports,eligible_unique_sequences=len(ids),max_class_deviation_pp=max(r['absolute_deviation_pp'] for r in counts),limitation='MMseqs2 heuristic search; no qualifying hits detected, not mathematical proof of no homologs; E-value and candidate cap apply.'))
            paths=[p for folder in (out/'candidate',out/'audit',rd) for p in folder.rglob('*') if p.is_file() and (folder!=rd or p.parent==rd)] + [out/x for x in ('settings.json','verification_rounds.json','verification_pass.json','proposed_training_config.json','pipeline.py','cluster.log','initial_cluster.tsv')]
            js(out/'candidate_sha256.json',{str(p.relative_to(out)):filehash(p) for p in sorted(paths)})
            print('PASS: inspect candidate/class_split_counts.tsv and audit, then freeze.',flush=True); return
        if merges==0:raise RuntimeError('Cross-split hits found but no group merge occurred')
    raise RuntimeError('Cross-split hits remain at maximum rounds. No candidate produced; inspect logs and rerun with more rounds.')

def freeze(args):
    out=args.out.resolve(); report=json.loads((out/'verification_pass.json').read_text())
    if report['status']!='PASS' or report['directed_hits']!=0:raise RuntimeError('No verified candidate')
    expected=json.loads((out/'candidate_sha256.json').read_text())
    if any(not (out/k).is_file() or filehash(out/k)!=v for k,v in expected.items()):raise RuntimeError('Candidate or audit evidence changed after verification; rebuild rather than editing outputs')
    note=args.review_note.read_text().strip()
    if len(note)<50 or 'REPLACE_ME' in note:raise RuntimeError('Complete the author review note before freezing')
    dest=out/'frozen'; dest.mkdir(exist_ok=False)
    shutil.copytree(out/'candidate',dest/'dataset'); shutil.copytree(out/'audit',dest/'audit')
    for name in ('settings.json','verification_rounds.json','verification_pass.json','proposed_training_config.json','pipeline.py','cluster.log','initial_cluster.tsv','candidate_sha256.json'):
        shutil.copy2(out/name,dest/name)
    rd=out/f"round_{report['final_round']:02d}"; v=dest/'final_search'; v.mkdir()
    for p in rd.iterdir():
        if p.suffix in ('.tsv','.log','.fasta'):shutil.copy2(p,v/p.name)
    (dest/'author_review.md').write_text(note+'\n'); checks={str(p.relative_to(dest)):filehash(p) for p in sorted(dest.rglob('*')) if p.is_file()}; js(dest/'SHA256SUMS.json',checks)
    print('Frozen:',dest,'\nVerify with: python e1.py check --frozen',dest)

def check(args):
    p=args.frozen; expected=json.loads((p/'SHA256SUMS.json').read_text()); actual={str(f.relative_to(p)):filehash(f) for f in p.rglob('*') if f.is_file() and f.name!='SHA256SUMS.json'}
    if expected!=actual:raise RuntimeError('Frozen artifact changed, missing or extra files: '+str(sorted(k for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k))))
    print(f'PASS: {len(expected)} frozen files match SHA-256 checksums')

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('audit','build'):
        q=sub.add_parser(name); q.add_argument('--data',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--upstream',type=Path)
        if name=='build':
            q.add_argument('--mmseqs',default='mmseqs'); q.add_argument('--threads',type=int,default=12); q.add_argument('--memory',default='16G'); q.add_argument('--seed',type=int,default=42); q.add_argument('--max-seqs',type=int,default=10000); q.add_argument('--max-rounds',type=int,default=6); q.add_argument('--reuse-run',type=Path)
    q=sub.add_parser('freeze'); q.add_argument('--out',type=Path,required=True); q.add_argument('--review-note',type=Path,required=True)
    q=sub.add_parser('check'); q.add_argument('--frozen',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='audit':
        a.out.mkdir(parents=True,exist_ok=False); audit(a.data,a.out,a.upstream)
    elif a.cmd=='build':
        if min(a.threads,a.max_seqs,a.max_rounds)<1: p.error('positive numeric parameters required')
        build(a)
    elif a.cmd=='freeze':freeze(a)
    else:check(a)
if __name__=='__main__':main()
