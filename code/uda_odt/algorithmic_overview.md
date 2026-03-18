# Algorithmic Overview of `code/uda_odt`

This report summarizes the actual algorithms implemented in the current `code/uda_odt/` checkout, with emphasis on:

- source-model training
- continual source-free adaptation on target domains
- variants with feature-extractor freezing
- variants with int8 quantization of frozen parts
- protocols and hyperparameters exposed by the code

The report is written from the code, not from the experiment logs.

## Scope and files inspected

Main entry points:

- `image_source.py`
- `image_target_continual.py`
- `image_target_continual_frozen_fullint8_layerwise_v3.py`

Imported support modules used by those scripts:

- `data.py`
- `loss.py`
- `network.py`
- `quant_utils_fullint8_layerwise_v3.py`

## 1. High-level pipeline

The code implements a two-stage source-free domain adaptation workflow:

1. Train a source model on labeled source data.
2. Freeze the classifier and adapt the feature extractor plus bottleneck on unlabeled target data using SHOT-style pseudo-labeling and information maximization.

The model is consistently decomposed as:

$$
z = C(B(F(x)))
$$

where:

- `F`: backbone / feature extractor
- `B`: bottleneck projection
- `C`: classifier head

During source training, `F`, `B`, and `C` are trained jointly.

During target adaptation:

- `C` is loaded from source and then frozen
- adaptation updates only `F` and `B`
- in the frozen/quantized variant, only a subset of `F` and `B` remains trainable

## 2. Data pipeline and protocol primitives

### 2.1 Dataset discovery

`data.py` builds datasets by scanning image folders and inferring class labels from parent directory names.

Shared class mapping:

- `collect_domain_files(...)` collects files from the requested domains
- it creates one shared `class_to_idx` over the union of class folder names

### 2.2 Image transforms

Defined in `data.py::build_transforms`:

- train transform:
  - resize to `256 x 256`
  - random crop `224 x 224`
  - random horizontal flip
  - ImageNet normalization
- eval transform:
  - resize to `256 x 256`
  - center crop `224 x 224`
  - ImageNet normalization

So the code always trains/evaluates on ImageNet-normalized tensors.

### 2.3 Dataset-specific conventions

The entry-point scripts hard-code domain names and class counts:

- `office`: 31 classes, domains `amazon`, `dslr`, `webcam`
- `office-home`: 65 classes, domains `Art`, `Clipart`, `Product`, `RealWorld`
- `office-caltech`: 10 classes, domains `amazon`, `caltech`, `dslr`, `webcam`
- `VISDA-C`: 12 classes, domains `train`, `validation`

Special VISDA-C handling:

- source is forced to `train`
- target sequence is forced to `[validation]`
- learning rate is clipped to at most `1e-3`
- evaluation uses mean per-class accuracy, not only plain accuracy

## 3. Network architecture

Implemented in `network.py`.

### 3.1 Backbone `F`

Supported backbones:

- ResNet: `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`
- VGG: `vgg11/13/16/19` and BN variants
- MobileViT-v2: `mobilevitv2_175`, `mobilevitv2_200`

All are loaded with ImageNet pretrained weights.

The backbone wrappers remove the original classifier and expose:

- a forward pass that returns feature embeddings
- `in_features`, used to size the bottleneck

### 3.2 Bottleneck `B`

Implemented by `feat_bottleneck`.

Default configuration in the scripts:

- dimension `256`
- linear projection
- batch norm enabled because `--classifier bn`

Code note:

- the argument name `classifier` is legacy/misleading
- in practice it controls the bottleneck style (`ori`, `bn`, ...)

### 3.3 Classifier `C`

Implemented by `feat_classifier`.

Supported types in the module:

- plain linear
- weight-normalized linear
- cosine-style normalized projection

The current entry-point scripts expose only:

- `linear`
- `wn`

Default in the scripts:

- `--layer wn`

So the usual classifier is weight-normalized linear.

## 4. Source training algorithm (`image_source.py`)

### 4.1 Train/validation split on the source domain

`image_source.py` defines:

$$
\texttt{TRAIN\_SPLIT} = 0.9
$$

So source-domain files are split into:

- 90% source train
- 10% held-out source validation

This held-out source validation is used to select the best checkpoint.

### 4.2 Forward pass

For a mini-batch $(x_i, y_i)$:

$$
f_i = F(x_i), \quad b_i = B(f_i), \quad z_i = C(b_i), \quad p_i = \text{softmax}(z_i)
$$

### 4.3 Source loss: cross entropy with label smoothing

Defined by `loss.py::CrossEntropyLabelSmooth`.

If there are $K$ classes and smoothing factor $\epsilon$, the smoothed target is:

$$
q_{ik} = (1-\epsilon)\,\mathbf{1}[k=y_i] + \frac{\epsilon}{K}
$$

The source loss is:

$$
\mathcal{L}_{src}
= -\frac{1}{B}\sum_{i=1}^{B}\sum_{k=1}^{K} q_{ik}\log p_{ik}
$$

Default:

- `smooth = 0.1`

### 4.4 Optimizer and layer-wise learning rates

Source training uses SGD.

Parameter groups:

- backbone `F`: learning rate `lr * 0.1`
- bottleneck `B`: learning rate `lr`
- classifier `C`: learning rate `lr`

So the backbone is adapted more conservatively than the newly added layers.

### 4.5 Learning-rate scheduler

Implemented in `lr_scheduler(...)` with:

- `LR_GAMMA = 10.0`
- `LR_POWER = 0.75`

For iteration `t` out of `T`:

$$
\eta_t = \eta_0 \left(1 + \gamma \frac{t}{T}\right)^{-p}
$$

with:

- $\gamma = 10$
- $p = 0.75$

The scheduler also enforces:

- `weight_decay = 1e-3`
- `momentum = 0.9`
- `nesterov = True`

### 4.6 Checkpoint selection

Every 10% of training iterations, the script evaluates on the held-out source split.

Checkpoint selection rule:

- keep the checkpoint with the best source validation metric

Metric:

- standard accuracy for `office`, `office-home`, `office-caltech`
- mean per-class accuracy for `VISDA-C`

### 4.7 Post-training source-only target evaluation

After source training, the saved source model is evaluated on each target domain without adaptation.

This is the pure source-only baseline:

$$
x \xrightarrow{F,B,C} \hat{y}
$$

with no target updates.

### 4.8 Source-training hyperparameters exposed by the code

Main arguments:

- `--s`: source domain index
- `--max_epoch`
- `--batch_size`
- `--worker`
- `--dset`
- `--lr`
- `--net`
- `--seed`
- `--deterministic`
- `--amp`
- `--halfp`
- `--bottleneck`
- `--epsilon`
- `--layer`
- `--classifier`
- `--smooth`
- `--start_from_ckp`

Implementation details that affect reproducibility/performance:

- deterministic mode seeds Python, NumPy, CPU CUDA RNGs
- `channels_last` is enabled for `F` and `B`
- AMP is optional, with `fp16` or `bf16`

## 5. Continual source-free target adaptation (`image_target_continual.py`)

This script is the core SHOT-like continual adaptation algorithm without freezing/quantization.

## 5.1 Initialization and trainable parts

At the beginning of target adaptation:

- load source weights for `F`, `B`, `C`
- set `C` to eval mode
- freeze all classifier parameters

So the classifier never adapts on target:

$$
\theta_C \text{ fixed}, \qquad \theta_F,\theta_B \text{ adaptable}
$$

unless `lr_decay1` or `lr_decay2` are set to zero, in which case some modules are also frozen.

## 5.2 Protocol: target sequence and domain streams

The target sequence is given by `--t`.

For each target domain in the sequence:

1. collect all target files
2. optionally split them into train/test via `--train_split`
3. build a `DomainStream`
4. subdivide the train split into continual batches of size `--continual_batch_size`

If `train_split is None`:

- the same target data are used for continual training and evaluation

If `train_split = r`:

- `r%` of target samples are used for continual training
- the remaining `(100-r)%` are used for evaluation

This is the mechanism used by the multi-domain 70/30 protocol in the experiments.

## 5.3 Replay buffer

Implemented by `ReplayBuffer`.

The buffer is organized by:

- target-domain position in the sequence
- pseudo-label class

Capacity:

$$
N_{buffer} = D \cdot K \cdot M
$$

where:

- $D$ = number of target domains in the sequence
- $K$ = number of classes
- $M$ = `class_buffer_size`

At each continual step:

- the current continual batch is converted to `SampleRecord`s
- up to `replay` records are sampled from the global replay buffer
- the training set for that step is the union:

$$
U_t = U_t^{new} \cup U_t^{replay}
$$

### Buffer update rule

After updating pseudo-label confidences:

- inconsistent buffered samples are dropped if `argmax(softmax) != pseudo_label`
- for each `(domain, class)` bucket, new samples are sorted by confidence
- the top `class_buffer_size` consistent records are kept
- leftover slots can be filled by old consistent records

So the replay buffer is confidence-based and class-balanced inside each domain.

## 5.4 Pseudo-labeling algorithm

Implemented by `assign_pseudo_labels(...)`.

This is a SHOT-style prototype refinement procedure.

Given target records:

1. run inference to obtain bottleneck features and logits
2. convert logits to probabilities
3. build class prototypes
4. assign pseudo-labels by nearest prototype
5. repeat prototype/refinement twice

### Step 1: features and probabilities

For each target sample:

$$
f_i = B(F(x_i)), \qquad p_i = \text{softmax}(C(f_i))
$$

### Step 2: optional cosine preprocessing

If `distance == cosine`, the feature is augmented and normalized:

$$
\tilde{f}_i = \text{normalize}([f_i; 1])
$$

Otherwise:

$$
\tilde{f}_i = f_i
$$

### Step 3: prototype estimation

Let `aff` be the soft assignment matrix. On the first refinement pass it is the softmax probability matrix; on the second pass it becomes one-hot from the current pseudo-labels.

Prototype for class $k$:

$$
c_k = \frac{\sum_i a_{ik}\tilde{f}_i}{\sum_i a_{ik} + 10^{-8}}
$$

### Step 4: class filtering

The candidate label set is:

$$
\mathcal{L} = \{k \mid \text{count}(k) > \texttt{threshold}\}
$$

If that set is empty, the code falls back to all classes.

### Step 5: nearest-centroid assignment

Pseudo-labels are updated by:

$$
\hat{y}_i = \arg\min_{k \in \mathcal{L}} d(\tilde{f}_i, c_k)
$$

where:

- `d` is cosine or Euclidean distance
- the code refines labels for exactly 2 iterations

This is the central pseudo-labeling mechanism used both in the plain continual script and in the frozen/quantized variant.

## 5.5 Adaptation loss on target

Inside each mini-batch from the union set $U_t$, the code computes:

1. pseudo-label cross-entropy
2. entropy minimization
3. optional global entropy regularization

### Pseudo-label classification term

If `cls_par > 0`:

$$
\mathcal{L}_{cls}
= \lambda_{cls}\,\frac{1}{B}\sum_i \text{CE}(z_i,\hat{y}_i)
$$

with:

- $\lambda_{cls} = \texttt{cls\_par}$

### Entropy term

Let $p_i = \text{softmax}(z_i)$ and:

$$
H(p_i) = -\sum_k p_{ik}\log(p_{ik} + \epsilon)
$$

The code first computes mean sample entropy:

$$
\mathcal{L}_{ent} = \frac{1}{B}\sum_i H(p_i)
$$

If `gent == True`, it subtracts the entropy of the batch-mean prediction:

$$
\bar{p} = \frac{1}{B}\sum_i p_i
$$

$$
\mathcal{L}_{gent} = -\sum_k \bar{p}_k \log(\bar{p}_k + \epsilon)
$$

and uses:

$$
\mathcal{L}_{IM} = \mathcal{L}_{ent} - \mathcal{L}_{gent}
$$

This is the standard information-maximization structure used by SHOT-style adaptation:

- minimize per-sample entropy
- maximize diversity at batch level

### Final target loss

If both terms are active:

$$
\mathcal{L}_{tgt}
= \mathcal{L}_{cls} + \lambda_{ent}\,\mathcal{L}_{IM}
$$

with:

- $\lambda_{ent} = \texttt{ent\_par}$

If `ent == False`, the entropy/information-maximization term is removed.
If `gent == False`, only the plain entropy term remains.

## 5.6 Optimizer and LR control during target adaptation

`build_optimizer(...)` creates SGD parameter groups only for trainable modules:

- `F`: learning rate `lr * lr_decay1`
- `B`: learning rate `lr * lr_decay2`

If `lr_decay1 == 0`, the backbone is frozen.
If `lr_decay2 == 0`, the bottleneck is frozen.

The same polynomial LR scheduler is reused:

$$
\eta_t = \eta_0 \left(1 + 10 \frac{t}{T}\right)^{-0.75}
$$

but only if `use_lr_decay == True`.

Two scheduler scopes exist:

- `lr_scope = domain`: one decay schedule over the whole target domain
- `lr_scope = session`: reset the decay for every union set $U_t$

## 5.7 Evaluation protocol and accuracy matrix

At the end of adaptation on each target domain:

- the model is evaluated on **all** target domains in the chosen sequence
- results are stored in an accuracy matrix

If the target sequence is:

$$
T_1, T_2, \dots, T_m
$$

then the matrix entry:

$$
A_{ij}
$$

means:

- evaluation on domain $T_i$
- measured after adaptation stage $j$

So:

- rows = evaluation domain
- columns = adaptation stage

For VISDA-C the matrix stores mean per-class accuracy.
For the other datasets it stores plain accuracy.

## 5.8 Hyperparameters exposed by `image_target_continual.py`

Protocol and optimization:

- `--s`: source domain index
- `--t`: target sequence
- `--max_epoch`: epochs per continual batch
- `--batch_size`: inner SGD mini-batch size
- `--inference_batch_size`: batch size for pseudo-label inference
- `--lr`
- `--net`
- `--seed`
- `--deterministic`
- `--amp`, `--halfp`

SHOT-style adaptation:

- `--gent`
- `--ent`
- `--threshold`
- `--cls_par`
- `--ent_par`
- `--distance`
- `--epsilon`

Parameter groups:

- `--lr_decay1`: multiplier for backbone LR
- `--lr_decay2`: multiplier for bottleneck LR
- `--use_lr_decay`
- `--lr_scope`

Continual protocol:

- `--train_split`
- `--continual_batch_size`
- `--class_buffer_size`
- `--replay`
- `--interval_batch`

Model head configuration:

- `--bottleneck`
- `--layer`
- `--classifier`

## 6. Freezing and quantization variant (`image_target_continual_frozen_fullint8_layerwise_v3.py`)

This script extends the plain continual SHOT pipeline with:

- layerwise freezing of the adaptable part of `F` and `B`
- optional int8 quantization of frozen modules

Everything from Sections 5.2 to 5.7 still applies unless explicitly changed below.

## 6.1 Adaptation units

The code defines ordered adaptation units:

- all execution-ordered parameterized layers in the backbone `F`
- then bottleneck submodules in `B` (`bottleneck`, optionally `bn`)

Each unit stores:

- module path(s)
- paths eligible for quantization
- number of trainable parameters in that unit

Classifier `C` is still frozen and is **not** part of the adaptation-unit list.

## 6.2 Freeze budget selection

Freezing is not done by exact parameter mask.
It is done by selecting a whole-number count of ordered layers whose cumulative trainable parameters are as close as possible to the requested freeze ratio.

Let ordered units be $u_1,\dots,u_M$ with trainable-parameter counts $p_1,\dots,p_M$.
Let the requested freeze ratio be $\rho$.

The target frozen budget is:

$$
P^\star = \rho \sum_{m=1}^{M} p_m
$$

The selected number of frozen units is:

$$
k^\star = \arg\min_k \left| \sum_{m \in S_k} p_m - P^\star \right|
$$

where:

- if `freeze_from = input`, $S_k = \{1,\dots,k\}$
- if `freeze_from = output`, $S_k = \{M-k+1,\dots,M\}$

So the actual frozen ratio is approximate at layer granularity, not exact at parameter granularity.

## 6.3 What freezing changes in training

For every frozen unit:

- `requires_grad = False`
- module is forced to eval mode

For every trainable unit:

- it remains inside the optimizer

The script also preserves eval constraints during training so frozen modules do not accidentally switch back to train mode.

## 6.4 Two quantization regimes

If `quantize_frozen == False`:

- freezing only changes trainability and module mode

If `quantize_frozen == True`:

- **input-side frozen prefix of `F`** uses calibrated full static int8 Q/DQ
- **all other frozen units** use post-source symmetric int8 weight-only quantization

So the code distinguishes between:

1. static prefix quantization
2. weight-only quantization of remaining frozen modules

## 6.5 Static int8 prefix quantization

Implemented across:

- `image_target_continual_frozen_fullint8_layerwise_v3.py`
- `quant_utils_fullint8_layerwise_v3.py`

### Calibration set

The prefix is calibrated on a stratified subset of source images:

- 10% of source images per class for most datasets
- 1% for `VISDA-C`
- at least 1 image per class

### Activation quantization

Activation min/max statistics are collected per wrapped module, for both inputs and outputs.

For activation range $[x_{min}, x_{max}]$, the code builds uint8 affine quantization parameters:

$$
s_x = \frac{x_{max} - x_{min}}{255}
$$

$$
z_x = \text{clip}\left(\mathrm{round}\left(-\frac{x_{min}}{s_x}\right), 0, 255\right)
$$

Then quantize-dequantize is:

$$
\tilde{x} = s_x \left( \text{clip}\left(\mathrm{round}\left(\frac{x}{s_x} + z_x\right), 0, 255\right) - z_x \right)
$$

### Weight quantization for static wrappers

For each output channel $o$:

$$
s_o = \frac{\max |W_o|}{127}
$$

$$
q_o = \text{clip}\left(\mathrm{round}\left(\frac{W_o}{s_o}\right), -127, 127\right)
$$

Dequantized weight:

$$
\tilde{W}_o = s_o q_o
$$

### Runtime structure

The code tries to split the backbone into:

- frozen static prefix
- remaining floating-point suffix

If FX tracing succeeds:

- the prefix is turned into a separate quantized graph module
- the dequantized frontier activations are passed to the suffix

If FX tracing fails:

- the code falls back to in-place static Q/DQ wrappers on the selected frozen prefix modules
- detach hooks isolate the prefix from gradient flow

The report mode logged by the code is either:

- `full-static-int8-qdq-prefix`
- `fallback-static-qdq-prefix-detach-hooks`

## 6.6 Weight-only quantization for other frozen modules

For frozen modules outside the static input prefix, the script uses int8 weight-only wrappers.

Implemented wrappers include:

- `QuantizedFrozenConv2d`
- `QuantizedFrozenLinear`
- `QuantizedFrozenBatchNormLike`
- `QuantizedFrozenInstanceNormLike`
- `QuantizedFrozenGroupNormLike`
- `QuantizedFrozenLayerNormLike`

These wrappers:

- store int8 quantized weights or affine parameters
- dequantize on the fly during forward
- keep the forward pass otherwise floating-point

So this is **not** end-to-end integer inference.
It is frozen-module compression with floating-point execution around dequantized parameters.

## 6.7 Training logic in the frozen/quantized script

The target-adaptation logic remains the same as in the plain continual script:

- same pseudo-label assignment
- same replay buffer
- same SHOT-style loss
- same evaluation matrix

The difference is only in which modules remain trainable and how the frozen ones are executed.

If all adaptable parameters are frozen:

- `build_optimizer(...)` returns `None`
- no SGD steps are performed
- the run becomes evaluation-only adaptation with frozen predictions and replay bookkeeping

## 6.8 Frozen/quantized hyperparameters

Additional arguments exposed only by the frozen script:

- `--freeze_ratio`
- `--freeze_from` in `{input, output}`
- `--quantize_frozen`

Meaning:

- `freeze_ratio`: fraction of currently-adaptable trainable parameters to freeze, approximated at layer granularity
- `freeze_from=input`: freeze from the earliest feature layers toward the classifier
- `freeze_from=output`: freeze from the last adaptable layers backward
- `quantize_frozen=True`: activate static-prefix int8 + weight-only int8 for the remaining frozen units

## 7. Metrics and evaluation details

Non-VISDA datasets:

- metric = plain accuracy

VISDA-C:

- metric = mean per-class accuracy
- computed from the confusion matrix

If class-wise accuracy for class $k$ is:

$$
\text{Acc}_k = \frac{\text{TP}_k}{\text{all samples of class }k}
$$

then VISDA metric is:

$$
\text{mAcc} = \frac{1}{K}\sum_{k=1}^{K} \text{Acc}_k
$$

with only the classes present in the evaluation split contributing to the mean.

## 8. Practical script-by-script summary

### `image_source.py`

Implements:

- supervised source pretraining
- label smoothing
- source-held-out validation checkpointing
- source-only transfer evaluation on target domains

### `image_target_continual.py`

Implements:

- continual source-free target adaptation
- SHOT-style pseudo-label refinement
- entropy minimization + global entropy regularization
- class-balanced replay buffer over target-domain sequence
- final accuracy matrix over adaptation stages

### `image_target_continual_frozen_fullint8_layerwise_v3.py`

Implements everything from `image_target_continual.py`, plus:

- ordered layerwise freezing by parameter budget
- input-side or output-side freezing
- static int8 prefix quantization for frozen input prefixes
- weight-only int8 quantization for the remaining frozen modules

## 9. What an LLM should retain

If this repository is summarized for downstream reasoning, the key points are:

1. Source training is standard supervised ImageNet-initialized classification with label smoothing and a 90/10 source split for model selection.
2. Target adaptation is source-free: the classifier is frozen, pseudo-labels are generated from target features via prototype refinement, and only `F` plus `B` are adapted.
3. The main target loss is SHOT-style information maximization:
   - pseudo-label cross-entropy
   - mean entropy minimization
   - minus entropy of the batch-mean prediction
4. Continual multi-domain adaptation is implemented by processing target domains sequentially and maintaining a class-balanced replay buffer indexed by `(domain, pseudo-class)`.
5. The final reported result for continual adaptation is an accuracy matrix whose columns are adaptation stages and whose rows are evaluation domains.
6. The freezing script does not change the SHOT logic; it changes only which layers are trainable and how frozen layers are executed.
7. Quantization is hybrid:
   - static int8 Q/DQ for frozen input prefixes
   - weight-only int8 wrappers for other frozen modules
   - classifier stays frozen and outside the adaptation-unit logic

## 10. File-level references

- `code/uda_odt/image_source.py`
- `code/uda_odt/image_target_continual.py`
- `code/uda_odt/image_target_continual_frozen_fullint8_layerwise_v3.py`
- `code/uda_odt/data.py`
- `code/uda_odt/loss.py`
- `code/uda_odt/network.py`
- `code/uda_odt/quant_utils_fullint8_layerwise_v3.py`
