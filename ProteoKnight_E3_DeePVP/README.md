# E3 DeePVP adaptation
Extract this folder alongside ProteoKnight_E3 in ~/Desktop/proteoknight; use the existing .venv. No legacy Keras dependencies, no pretrained protein weights, no new splits, no cached images. Metadata files are the exact uploaded JSONs. Original model HDF5 digests are recorded therein, not independently verified against the HDF5 bytes here.

Source architecture: binary 700 filters, kernel 9, dropout .55 twice, dense 700, 1 sigmoid; multi 600 filters, kernel 8, dropout .5 twice, dense 600, original 10 outputs replaced by 8 E1 outputs. Keras SAME asymmetric padding, global max over the whole padded input, BN epsilon .001 / PyTorch momentum .01 (Keras .99 convention), Xavier uniform, zero biases. Original MATLAB aa2onehot.m reverses alphabetical canonical amino acid order, truncates at 2000, pads with zeros, and leaves ambiguous residues as zeros in place. Retain all E1 records, audit truncation. Binary uses BCEWithLogitsLoss with sigmoid probabilities, multi CE. E1 labels and manifests unchanged. Multi classification is conditional on known PVP, not a cascade of predicted binary PVPs. PyTorch BN/optimizer numerical implementation differs from Keras.

Predeclared training: 25 epochs, batch 32, Adam .001, eps 1e-8, ordinary loss, seeds 42/43/44, BF16 CUDA, validation macro-F1 (first tie), fresh initialization. Batch/epoch/selection are new E3 protocol, not recovered original training schedule. Four loader workers by default; no global CPU thread restrictions. Pilot uses at most 64 records per class per train/validation split, one epoch, actual batch size. No test evaluation until all protocols frozen. Run from project root:

    mkdir -p e3_external_logs
    set -o pipefail
    for task in binary multi; do
      /usr/bin/time -v python -u ProteoKnight_E3_DeePVP/deepvp.py train --task "$task" --pilot --out "e3_external_pilot_v1/${task}_deepvp" 2>&1 | tee "e3_external_logs/pilot_deepvp_${task}.log" || break
    done
    bash ProteoKnight_E3_DeePVP/run_deepvp.sh train e3_run_v1

Six full runs added to e3_run_v1/train; each emits common E3 metrics, predictions, confusion matrices, checkpoint, preprocessing audit, history, config and completion marker. Completed runs skipped, incomplete dirs never overwritten. Rename failed output dirs outside train/ before retry. After all training and validation audit, authorize evaluation separately:

    bash ProteoKnight_E3_DeePVP/run_deepvp.sh evaluate e3_run_v1

Core summarize.py accepts these output formats. CPU model construction, original channel encoding examples, forward/backward and syntax checks passed in preparation environment; CUDA and full benchmark runs not executed there. No new scientific results yet.
