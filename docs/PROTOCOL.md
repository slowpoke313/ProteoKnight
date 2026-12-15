# Experimental protocol and scope

E1–E7 form a systematic investigation of protein representation, classification, computational trade-offs and uncertainty limitations.

| Experiment | Scope | Main settings |
|---|---|---|
| E1 | Similarity-controlled benchmark | MMseqs2 70% identity, 80% bidirectional coverage, global grouping, 70/15/15, seed 42, 12 threads; 48 hashed frozen files |
| E2 | Representation sensitivity | 902 distinct validation-group parents; three composition-preserving variants; original RGB Knight, genuine kaos FCGR, literal/inferred Dey paths |
| E3 | Classification | 45 core configurations and 13 external runs; 42/43/44 seeds except deterministic k-mer and single PhANNs ensemble |
| E4 | Design ablation | 11 new variants and original control; both tasks, 3 seeds, 66 new fits |
| E5 | Transfer/cost | Random vs pretrained GoogLeNet, EfficientNetV2-S, 12 new fits, 6 controls |
| E6 | Uncertainty | Original E3 seed42 binary, epoch24; dropout .2, 100 draws, frozen BN |
| E7 | Class-length analysis | E6 probabilities, five common bins, 1,000 group-bootstrap replicates, no training |

## Encoder and classifier
Original Knight: 640x640 RGB, radius15, point parameter2 (5x5 inclusive bounding box), 18° slots in `ACDEFGHIKLMNPQRSTVWY` order, integer-truncated displacement, subtract sine from y, reset to center at x/y<=0 or >=640; black background; source palette V=(115,115,155). Skip XBZJ. E3 and later use 224x224 bilinear RGB input and ImageNet normalization; no augmentation. E3 matched GoogLeNet uses ImageNet1K_V1, all trainable, no aux logits or transform_input, dropout .2, Adam 1e-4, 25 epochs, batch32, CE, BF16, first maximum validation macro-F1. Weighted loss uses N/(K*N_c) from training only. E3 one-hot CNN: 20 channels, Conv1d 256 kernel7, ReLU, masked global max, LayerNorm, FC128, ReLU/dropout .2; random init. K-mer: normalized mono/dipeptide features, 420 dimensions, train-fitted standardization, logistic L2 C in .01/.1/1/10, validation macro-F1 selection.

FCGR: R kaos 0.1.2 `cgr(...,seq.base="AMINO",res=64)`, vectorized raw count grid; peak-normalized for matched CNN; grayscale to RGB. Dey literal and inferred variants use polar coordinates, grayscale connected-line raster, isotropic fit with 5% margin. Inferred mapping correction is not author verified. E2 sensitivity is not a classification or invertibility test.

## External E3 baselines (source recovery required)
- PhaVIP: https://github.com/KennthShang/PhaVIP commit `c83469f1de158ccc3062f4feece7a35eecff3a7b`. Original Transformer architecture, 16 patches/256 features, embedding128, 8 heads, one block, FC2048, dropout .2, native per-protein min-max patch pipeline from kaos FCGR. Adam .001, batch256, 25 epochs (original 150), random init, validation macro-F1, BF16, seeds42–44 per task.
- PhANNs: commit `93d66df75df285e4ecbfd4d3dbb9fbca183de9f7`. Independent PyTorch port, 8000 nonoverlap tripeptide, 2401 reduced alphabet tetrapeptide, 8 ProtParam features; 10409→10409→200→200→8, dropout .2, weighted CE, Adam .001 eps1e-7, batch1024, BF16, fixed 25 epochs. Ten internal group-disjoint folds, scaling and training on nine each, last epoch, average probabilities. Single ensemble seed42 (members 42–51). Original ambiguous residue policy for chemistry and original kmer denominator. Multi only.
- DeePVP: commit `67ef31b718b392ac910067ac54f1d86f7490f436`. PyTorch reconstruction from original Keras architecture metadata, reverse canonical channel order, 2000 positions padded/truncated, ambiguous residues zero in place; 700/600 Conv1D filters kernel9/8 SAME, ReLU/global max, BN eps .001 momentum .01, dropout .55/.5 twice, dense700/600, binary 1 logit BCE, multi 8 logits CE, Xavier, Adam .001 eps1e-8, batch32, epochs25, BF16, seeds42–44, validation macro-F1.
External methods are adapted/retrained on E1 splits, not exact original tools. Only the matched GoogLeNet comparison fixes backbone and optimization across encodings.

## Uncertainty and limitations
E6 uses actual population variance of probabilities, predictive entropy in nats, deterministic confidence comparator, 15-bin ECE, error AUROC/AP and risk–coverage; confidence threshold selected for ~90% validation coverage and locked before E6 test. E7 uses raw length bins <=100, 101–250, 251–500, 501–1000, >1000, class and length contrasts, record weighting plus unique-sequence sensitivity. Conditional descriptive intervals do not capture training variance. E6/E7 are single-checkpoint studies; no external OOD validation.

Reference binary Knight macro-F1 74.29% vs matched FCGR 82.52%; eight-class 34.15% vs 50.95%. E4 color/geometry effects are task-dependent, E5 shows fixed-budget transfer and cost trade-offs, E6 MCD does not materially improve deterministic confidence and E7 highlights short-PVP overconfidence. Historical random split/config/checkpoint provenance is unresolved; cannot attribute the difference from historical scores to leakage alone. Original E3 early-test timing deviation remains (22 completion markers before formal lock). No universal claims of superiority, homology elimination, calibration or causality.

References: PhaVIP https://pmc.ncbi.nlm.nih.gov/articles/PMC10311294/ ; Dey prior polar walk https://doi.org/10.3390/mol2net-06-06790 ; original dataset source https://phage.ee.cityu.edu.hk/download .
