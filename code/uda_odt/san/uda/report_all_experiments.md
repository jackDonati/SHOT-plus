# Report completo degli esperimenti in `code/uda_odt/san/uda`

Report generato leggendo tutti i `log*.txt` trovati sotto questa cartella. Gli `acc_matrix_*.npy` non sono stati usati come fonte primaria per distinguere i run, perche in alcune cartelle multi-run il file `.npy` viene sovrascritto e non conserva piu una matrice per ogni log.

Totale log analizzati: 16 source-train, 16 source-test, 68 continual-adaptation.

## Legenda

- `office`: `A=amazon`, `D=dslr`, `W=webcam`
- `office-home`: `A=Art`, `C=Clipart`, `P=Product`, `R=RealWorld`
- `office-caltech`: `A=amazon`, `C=caltech`, `D=dslr`, `W=webcam`
- `VISDA-C`: `T=train`, `V=validation`
- `mb`: mini-batch size (`--batch_size`)
- `bs`: continual batch size (`--continual_batch_size`)
- `cb`: replay-buffer slots per class per target domain (`--class_buffer_size`)
- `par`: `--cls_par`
- `epoch`: epoche per dominio/stadio di adattamento (`--max_epoch`)
- `tr70`: 70% target per train e 30% per test
- `replay128`: massimo 128 campioni di replay mischiati a ogni step
- `nodecay`: `--use_lr_decay False`
- `det`: esecuzione deterministica
- `amp_fp16` / `amp_bf16`: mixed precision con dtype indicato
- `frz0p25_frominput`: congelamento di circa il 25% dei parametri adattabili a partire dall input
- `frz0p25_fromoutput`: congelamento di circa il 25% dei parametri adattabili a partire dall output
- `qint8`: quantizzazione int8 dei layer congelati

## 1. Office, single-domain: confronto resnet18 vs mobilevitv2_175

Common source settings dai log di training: `max_epoch=20`, `mb=32`, `det`, `amp`.
Common target-adaptation settings: `par_0.3`, `cb4`, `bs32`, `mb16`, `epoch1`, `replay128`, `nodecay`, `det`, `amp`.

### 1.1 Source model su source domain (best accuracy)
| Source | Model | Log | Condizioni | Best source acc |
| --- | --- | --- | --- | --- |
| amazon | resnet18 | log_resnet18_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 88.65% |
| amazon | mobilevitv2_175 | log_mobilevitv2_175_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 87.23% |
| dslr | resnet18 | log_resnet18_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 98.00% |
| dslr | mobilevitv2_175 | log_mobilevitv2_175_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 100.00% |
| webcam | resnet18 | log_resnet18_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 100.00% |
| webcam | mobilevitv2_175 | log_mobilevitv2_175_mb32_det_amp.txt | max_epoch=20, mb=32, det, amp | 100.00% |

### 1.2 Source model su target domain senza adattamento
| Source | Target | Model | Log | No-adapt acc |
| --- | --- | --- | --- | --- |
| amazon | dslr | resnet18 | log_test_resnet18_mb32_det_amp.txt | 74.50% |
| amazon | dslr | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 76.31% |
| amazon | webcam | resnet18 | log_test_resnet18_mb32_det_amp.txt | 65.41% |
| amazon | webcam | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 70.06% |
| dslr | amazon | resnet18 | log_test_resnet18_mb32_det_amp.txt | 48.92% |
| dslr | amazon | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 60.95% |
| dslr | webcam | resnet18 | log_test_resnet18_mb32_det_amp.txt | 90.82% |
| dslr | webcam | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 94.34% |
| webcam | amazon | resnet18 | log_test_resnet18_mb32_det_amp.txt | 53.82% |
| webcam | amazon | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 59.42% |
| webcam | dslr | resnet18 | log_test_resnet18_mb32_det_amp.txt | 97.59% |
| webcam | dslr | mobilevitv2_175 | log_test_mobilevitv2_175_mb32_det_amp.txt | 89.96% |

### 1.3 Risultato finale dopo adattamento single-target
| Source | Target | Model | Log | Final target acc |
| --- | --- | --- | --- | --- |
| amazon | dslr | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 84.54% |
| amazon | dslr | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 85.74% |
| amazon | webcam | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 78.62% |
| amazon | webcam | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 85.41% |
| dslr | amazon | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 69.58% |
| dslr | amazon | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 70.75% |
| dslr | webcam | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 97.36% |
| dslr | webcam | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 97.11% |
| webcam | amazon | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 69.22% |
| webcam | amazon | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 73.02% |
| webcam | dslr | resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 99.20% |
| webcam | dslr | mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_replay128_nodecay_det_amp.txt | 99.80% |

## 2. Office-home, single-domain follow-up del best model su office

Nei log trovati su disco, il follow-up single-domain su `office-home` e dominato da `mobilevitv2_175`. I log di `resnet18` su `office-home` compaiono invece nel flusso successivo RPCA con source `R=RealWorld`.

Common source settings per i log presenti: `max_epoch=20`, `mb=32`, `det`, no AMP.
Common adaptation settings di questa famiglia: `par_0.3`, `cb8`, `bs64`, `epoch1`, `nodecay`, `det`; `mb` e `replay` variano per log.

### 2.1 Source model su source domain (mobilevitv2_175)
| Source | Log | Condizioni | Best source acc |
| --- | --- | --- | --- |
| Art | log_mobilevitv2_175_mb32_det.txt | max_epoch=20, mb=32, det | 74.49% |
| Clipart | log_mobilevitv2_175_mb32_det.txt | max_epoch=20, mb=32, det | 77.12% |
| Product | log_mobilevitv2_175_mb32_det.txt | max_epoch=20, mb=32, det | 95.05% |
| RealWorld | log_mobilevitv2_175_mb32_det.txt | max_epoch=20, mb=32, det | 86.01% |

### 2.2 Source model su target domain senza adattamento (mobilevitv2_175)
| Source | Target | Log | No-adapt acc |
| --- | --- | --- | --- |
| Art | Clipart | log_test_mobilevitv2_175_mb32_det.txt | 44.90% |
| Art | Product | log_test_mobilevitv2_175_mb32_det.txt | 69.05% |
| Art | RealWorld | log_test_mobilevitv2_175_mb32_det.txt | 77.03% |
| Clipart | Art | log_test_mobilevitv2_175_mb32_det.txt | 47.80% |
| Clipart | Product | log_test_mobilevitv2_175_mb32_det.txt | 59.83% |
| Clipart | RealWorld | log_test_mobilevitv2_175_mb32_det.txt | 61.67% |
| Product | Art | log_test_mobilevitv2_175_mb32_det.txt | 50.93% |
| Product | Clipart | log_test_mobilevitv2_175_mb32_det.txt | 30.40% |
| Product | RealWorld | log_test_mobilevitv2_175_mb32_det.txt | 73.97% |
| RealWorld | Art | log_test_mobilevitv2_175_mb32_det.txt | 66.96% |
| RealWorld | Clipart | log_test_mobilevitv2_175_mb32_det.txt | 47.10% |
| RealWorld | Product | log_test_mobilevitv2_175_mb32_det.txt | 78.80% |

### 2.3 Risultati finali dopo adattamento single-target (log completi)
| Source | Target | Log | Condizioni | Final target acc |
| --- | --- | --- | --- | --- |
| Art | Clipart | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 51.36% |
| Art | Product | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 76.68% |
| Art | RealWorld | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 81.78% |
| Clipart | Art | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 68.56% |
| Clipart | Product | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 77.13% |
| Clipart | RealWorld | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 77.90% |
| Product | Art | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 67.70% |
| Product | Clipart | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 48.82% |
| Product | RealWorld | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 81.52% |
| RealWorld | Art | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 73.26% |
| RealWorld | Clipart | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 50.29% |
| RealWorld | Product | log_mobilevitv2_175_par_0.3_cb8_bs64_mb32_epoch1_nodecay_det.txt | cb=8, bs=64, mb=32, epoch=1, nodecay, det | 82.25% |


## 3. VISDA-C, single-domain: confronto resnet18 vs resnet50 vs mobilevitv2_200

Common source settings: `max_epoch=10`, `mb=32`, `det`, no AMP. Common adaptation settings: `par_0.3`, `cb8`, `bs32`, `mb16`, `nodecay`, `det`; il solo parametro che cambia nel follow-up finale di MobileViT e `epoch=3` al posto di `epoch=1`.

### 3.1 `resnet18` con adattamento `epoch=1`

- Source train log: `VISDA-C/T/log_resnet18_mb32_det.txt`
- Best source su `train`: 99.24% mean per-class. Per-class: aeroplane 99.93%, bicycle 99.72%, bus 98.92%, car 98.30%, horse 100.00%, knife 99.66%, motorcycle 99.60%, person 99.83%, plant 99.90%, skateboard 99.66%, train 98.52%, truck 96.87%
- Source model su `validation` senza adattamento (`VISDA-C/T/log_test_resnet18_mb32_det.txt`, task `TV`): 33.96% mean per-class. Per-class: aeroplane 42.54%, bicycle 10.62%, bus 28.46%, car 63.47%, horse 32.04%, knife 8.82%, motorcycle 44.17%, person 22.27%, plant 46.43%, skateboard 19.68%, train 83.81%, truck 5.17%
- Adattamento finale (`VISDA-C/continual_TV/log_resnet18_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det.txt`): 69.97% mean per-class su `validation`. Per-class: aeroplane 90.10%, bicycle 70.10%, bus 70.75%, car 57.67%, horse 84.46%, knife 17.01%, motorcycle 78.80%, person 75.83%, plant 81.18%, skateboard 86.54%, train 79.75%, truck 47.46%

### 3.2 `resnet50` con adattamento `epoch=1`

- Source train log: `VISDA-C/T/log_resnet50_mb32_det.txt`
- Best source su `train`: 99.23% mean per-class. Per-class: aeroplane 99.86%, bicycle 99.72%, bus 98.68%, car 98.38%, horse 100.00%, knife 99.93%, motorcycle 99.43%, person 99.92%, plant 100.00%, skateboard 98.98%, train 99.01%, truck 96.87%
- Source model su `validation` senza adattamento (`VISDA-C/T/log_test_resnet50_mb32_det.txt`, task `TV`): 44.64% mean per-class. Per-class: aeroplane 68.92%, bicycle 21.32%, bus 63.77%, car 70.52%, horse 66.72%, knife 2.60%, motorcycle 79.19%, person 7.62%, plant 36.23%, skateboard 29.77%, train 87.65%, truck 1.30%
- Adattamento finale (`VISDA-C/continual_TV/log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det.txt`): 72.24% mean per-class su `validation`. Per-class: aeroplane 94.32%, bicycle 75.51%, bus 75.12%, car 59.18%, horse 90.04%, knife 10.89%, motorcycle 78.73%, person 76.05%, plant 80.66%, skateboard 81.72%, train 87.84%, truck 56.85%

### 3.3 `mobilevitv2_200` con adattamento `epoch=1`

- Source train log: `VISDA-C/T/log_mobilevitv2_200_mb32_det.txt`
- Best source su `train`: 98.85% mean per-class. Per-class: aeroplane 99.86%, bicycle 99.58%, bus 96.76%, car 97.07%, horse 99.66%, knife 99.73%, motorcycle 99.37%, person 99.92%, plant 99.90%, skateboard 99.32%, train 97.35%, truck 97.70%
- Source model su `validation` senza adattamento (`VISDA-C/T/log_test_mobilevitv2_200_mb32_det.txt`, task `TV`): 45.33% mean per-class. Per-class: aeroplane 82.42%, bicycle 23.40%, bus 57.36%, car 64.58%, horse 51.76%, knife 9.69%, motorcycle 61.37%, person 2.73%, plant 54.98%, skateboard 40.03%, train 86.83%, truck 8.87%
- Adattamento finale (`VISDA-C/continual_TV/log_mobilevitv2_200_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det.txt`): 72.91% mean per-class su `validation`. Per-class: aeroplane 95.50%, bicycle 81.18%, bus 76.99%, car 60.24%, horse 91.05%, knife 21.25%, motorcycle 85.58%, person 69.10%, plant 86.22%, skateboard 62.74%, train 88.83%, truck 56.24%

### 3.4 `mobilevitv2_200` follow-up con `epoch=3`

- Source train baseline riusata: `VISDA-C/T/log_mobilevitv2_200_mb32_det.txt` -> 98.85% mean per-class su `train`. Per-class: aeroplane 99.86%, bicycle 99.58%, bus 96.76%, car 97.07%, horse 99.66%, knife 99.73%, motorcycle 99.37%, person 99.92%, plant 99.90%, skateboard 99.32%, train 97.35%, truck 97.70%
- No-adaptation baseline riusata: `VISDA-C/T/log_test_mobilevitv2_200_mb32_det.txt` -> 45.33% mean per-class su `validation`. Per-class: aeroplane 82.42%, bicycle 23.40%, bus 57.36%, car 64.58%, horse 51.76%, knife 9.69%, motorcycle 61.37%, person 2.73%, plant 54.98%, skateboard 40.03%, train 86.83%, truck 8.87%
- Adattamento finale (`VISDA-C/continual_TV/log_mobilevitv2_200_par_0.3_cb8_bs32_mb16_epoch3_nodecay_det.txt`): 74.64% mean per-class su `validation`. Per-class: aeroplane 95.91%, bicycle 85.70%, bus 76.67%, car 60.57%, horse 91.45%, knife 23.95%, motorcycle 80.83%, person 71.95%, plant 87.67%, skateboard 73.65%, train 89.92%, truck 57.39%

## 4. Multi-domain con replay buffer: office-caltech ADWC e office-home RPCA

### 4.1 Office-caltech, protocollo `ADWC`

Common settings: `par_0.3`, `cb4`, `bs32`, `mb16`, `epoch1`, `tr70`, `replay128`, `nodecay`, `det`. Celle della matrice nel formato `after dslr / after webcam / after caltech`.

Baselines del source model `A=amazon`:
| Model | Best su A | A->D no-adapt | A->W no-adapt | A->C no-adapt |
| --- | --- | --- | --- | --- |
| resnet18 | 98.96% | 87.26% | 81.36% | 83.17% |
| mobilevitv2_175 | 98.96% | 90.45% | 87.12% | 83.53% |

| Model | Log | dslr | webcam | caltech |
| --- | --- | --- | --- | --- |
| resnet18 | log_resnet18_par_0.3_cb4_bs32_mb16_epoch1_tr70_replay128_nodecay_det.txt | 87.50 / 95.83 / 100.00 | 91.01 / 94.38 / 98.88 | 84.87 / 86.94 / 90.50 |
| mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs32_mb16_epoch1_tr70_replay128_nodecay_det.txt | 87.50 / 87.50 / 95.83 | 95.51 / 98.88 / 98.88 | 87.24 / 87.83 / 92.28 |

### 4.2 Office-home, protocollo `RPCA`, full precision

Common settings: `par_0.3`, `cb4`, `bs128`, `mb16`, `epoch1`, `tr70`, `replay128`, `nodecay`, `det`. Celle della matrice nel formato `after Product / after Clipart / after Art`.

Baselines del source model `R=RealWorld`:
| Model | Best su R | R->P no-adapt | R->C no-adapt | R->A no-adapt |
| --- | --- | --- | --- | --- |
| resnet18 | 83.26% | 72.61% | 39.34% | 56.78% |
| mobilevitv2_175 | 86.01% | 78.80% | 47.10% | 66.96% |

| Model | Log | Product | Clipart | Art |
| --- | --- | --- | --- | --- |
| resnet18 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det.txt | 76.73 / 76.05 / 76.28 | 43.66 / 48.55 / 49.54 | 55.14 / 54.46 / 58.44 |
| mobilevitv2_175 | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det.txt | 79.58 / 77.63 / 81.46 | 32.67 / 50.08 / 51.45 | 60.22 / 60.49 / 68.86 |

## 5. Office-home RPCA: repeat in fp16 e bf16

Stesse baseline source/no-adaptation della sezione 4.2. Celle della matrice nel formato `after Product / after Clipart / after Art`.

| Model | Precisione | Log | Product | Clipart | Art |
| --- | --- | --- | --- | --- | --- |
| resnet18 | bf16 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_bf16.txt | 76.20 / 75.83 / 75.90 | 43.66 / 49.01 / 48.17 | 56.10 / 54.87 / 60.22 |
| resnet18 | fp16 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_fp16.txt | 76.28 / 75.00 / 76.13 | 43.44 / 48.93 / 49.01 | 55.69 / 54.46 / 58.85 |
| mobilevitv2_175 | bf16 | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_bf16.txt | 79.43 / 75.15 / 80.18 | 36.18 / 47.56 / 51.30 | 61.04 / 58.85 / 69.27 |
| mobilevitv2_175 | fp16 | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_fp16.txt | 79.20 / 77.18 / 80.71 | 34.73 / 48.24 / 52.14 | 62.00 / 59.40 / 68.31 |

## 6. Office-home RPCA: congelamento del feature extractor in full precision

Stesse baseline source/no-adaptation della sezione 4.2. Celle della matrice nel formato `after Product / after Clipart / after Art`.

### 6.1 `resnet18`

| Freeze config | Log | Product | Clipart | Art |
| --- | --- | --- | --- | --- |
| 25% from input | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p25_frominput.txt | 77.33 / 76.05 / 76.35 | 43.21 / 48.40 / 47.71 | 57.48 / 56.65 / 59.12 |
| 50% from input | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p5_frominput.txt | 76.73 / 75.30 / 76.05 | 42.60 / 46.03 / 44.35 | 58.02 / 56.10 / 58.44 |
| 75% from input | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p75_frominput.txt | 75.53 / 74.92 / 75.90 | 42.67 / 45.50 / 44.27 | 57.06 / 56.10 / 58.85 |
| 25% from output | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p25_fromoutput.txt | 74.55 / 71.02 / 73.42 | 39.47 / 43.51 / 44.35 | 54.05 / 51.58 / 56.52 |
| 50% from output | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p5_fromoutput.txt | 73.27 / 69.82 / 71.55 | 38.93 / 40.61 / 41.60 | 52.13 / 48.15 / 52.67 |
| 75% from output | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p75_fromoutput.txt | 73.80 / 71.02 / 72.60 | 40.08 / 41.83 / 41.53 | 54.05 / 51.30 / 54.46 |

### 6.2 `mobilevitv2_175`

| Freeze config | Log | Product | Clipart | Art |
| --- | --- | --- | --- | --- |
| 25% from input | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p25_frominput.txt | 81.46 / 79.50 / 82.66 | 48.32 / 51.91 / 53.74 | 65.57 / 62.00 / 68.45 |
| 50% from input | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p5_frominput.txt | 81.38 / 79.43 / 82.51 | 49.47 / 52.82 / 52.75 | 65.02 / 62.28 / 68.04 |
| 75% from input | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p75_frominput.txt | 82.36 / 82.36 / 82.06 | 49.69 / 51.60 / 51.68 | 65.98 / 67.08 / 66.94 |
| 25% from output | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p25_fromoutput.txt | 76.35 / 74.70 / 79.50 | 36.34 / 45.65 / 50.38 | 58.98 / 55.42 / 66.26 |
| 50% from output | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p5_fromoutput.txt | 75.68 / 74.77 / 77.85 | 35.27 / 46.95 / 49.54 | 61.18 / 59.67 / 67.22 |
| 75% from output | log_mobilevitv2_175_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_frz0p75_fromoutput.txt | 76.65 / 75.08 / 79.13 | 39.01 / 46.87 / 48.09 | 61.32 / 58.30 / 65.71 |

## 7. Office-home RPCA: resnet18 con parametri allenati in fp16 e layer congelati quantizzati int8

Stesse baseline source/no-adaptation della sezione 4.2. Celle della matrice nel formato `after Product / after Clipart / after Art`.

| Configurazione | Log | Product | Clipart | Art |
| --- | --- | --- | --- | --- |
| 25% from input, train fp16, frozen int8 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_fp16_frz0p25_frominput_qint8.txt | 76.65 / 76.13 / 75.45 | 42.82 / 47.40 / 45.27 | 57.06 / 56.24 / 58.02 |
| 50% from input, train fp16, frozen int8 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_fp16_frz0p5_frominput_qint8.txt | 76.35 / 75.30 / 75.23 | 42.67 / 46.64 / 45.34 | 55.69 / 55.97 / 57.61 |
| 75% from input, train fp16, frozen int8 | log_resnet18_par_0.3_cb4_bs128_mb16_epoch1_tr70_replay128_nodecay_det_amp_fp16_frz0p75_frominput_qint8.txt | 75.30 / 74.62 / 74.92 | 41.15 / 44.66 / 43.89 | 55.01 / 55.97 / 57.20 |

## 8. VISDA-C: resnet50 con congelamento del feature extractor in fp16

Baseline source/no-adaptation di riferimento: sezione 3 (`resnet50`). Qui interessa sempre la mean per-class accuracy e il dettaglio per classe su `validation`.

### 8.1 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p25_frominput.txt`

- Configurazione: freeze 25% from input, amp fp16
- Risultato finale su `validation`: 66.70% mean per-class
- Per-class: aeroplane 90.04%, bicycle 70.24%, bus 73.69%, car 56.56%, horse 78.09%, knife 15.52%, motorcycle 73.21%, person 62.30%, plant 71.99%, skateboard 72.69%, train 86.26%, truck 49.84%

### 8.2 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p5_frominput.txt`

- Configurazione: freeze 50% from input, amp fp16
- Risultato finale su `validation`: 66.41% mean per-class
- Per-class: aeroplane 91.52%, bicycle 68.12%, bus 72.17%, car 54.74%, horse 80.45%, knife 11.04%, motorcycle 71.55%, person 66.65%, plant 70.52%, skateboard 69.22%, train 87.25%, truck 53.71%

### 8.3 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p25_fromoutput.txt`

- Configurazione: freeze 25% from output, amp fp16
- Risultato finale su `validation`: 72.00% mean per-class
- Per-class: aeroplane 91.80%, bicycle 66.53%, bus 81.32%, car 60.26%, horse 91.07%, knife 41.49%, motorcycle 83.64%, person 70.60%, plant 85.16%, skateboard 75.19%, train 79.91%, truck 36.99%

### 8.4 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p5_fromoutput.txt`

- Configurazione: freeze 50% from output, amp fp16
- Risultato finale su `validation`: 69.11% mean per-class
- Per-class: aeroplane 89.39%, bicycle 73.27%, bus 75.97%, car 39.43%, horse 87.98%, knife 33.93%, motorcycle 77.98%, person 77.50%, plant 83.36%, skateboard 78.17%, train 78.40%, truck 33.90%

## 9. VISDA-C: resnet50 con congelamento output-side e layer congelati quantizzati int8

Baseline source/no-adaptation di riferimento: sezione 3 (`resnet50`).

### 9.1 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p25_fromoutput_qint8.txt`

- Configurazione: freeze 25% from output, amp fp16, frozen int8
- Risultato finale su `validation`: 71.58% mean per-class
- Per-class: aeroplane 91.31%, bicycle 64.46%, bus 81.75%, car 59.48%, horse 91.28%, knife 43.33%, motorcycle 83.23%, person 69.67%, plant 85.34%, skateboard 74.13%, train 79.37%, truck 35.65%

### 9.2 `log_resnet50_par_0.3_cb8_bs32_mb16_epoch1_nodecay_det_amp_fp16_frz0p5_fromoutput_qint8.txt`

- Configurazione: freeze 50% from output, amp fp16, frozen int8
- Risultato finale su `validation`: 68.66% mean per-class
- Per-class: aeroplane 87.79%, bicycle 74.62%, bus 75.82%, car 39.29%, horse 88.00%, knife 30.70%, motorcycle 77.76%, person 77.00%, plant 83.60%, skateboard 78.21%, train 78.47%, truck 32.61%
