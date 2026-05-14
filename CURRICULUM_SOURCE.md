# 4-Week Curriculum: JEPA → Audio Self-Supervised Learning

Audience: you already understand GPT-2-style transformers, MoE routing, and TTS/audio basics. This plan goes deeper on JEPA math, representation learning intuition, and a practical PyTorch implementation path toward an audio SSL system.

End goal: **Build our own JEPA-style SSL for audio** using log-mel spectrogram patches, context/target masking, an online encoder, predictor, EMA target encoder, linear probes, retrieval/classification metrics, and ablations.

Recommended repo location: `/Users/amananand/Projects/exps/jepa-audio-ssl-curriculum`

---

## Prerequisites

### Conceptual
- Transformers: tokenization, positional embeddings, attention, residual blocks, pretraining vs fine-tuning.
- Audio/TTS: waveform sampling, STFT, mel filterbanks, hop/window sizes, log-mel spectrograms, speaker/content/prosody factors.
- PyTorch: Dataset/DataLoader, AMP, gradient clipping, checkpointing, tensorboard/wandb optional.
- Basic SSL: contrastive learning, masked autoencoding, BYOL/SimSiam-style collapse avoidance.

### Math
- Linear algebra: matrix multiplication, eigenspectrum intuition, covariance, whitening.
- Probability/statistics: expectation, variance, empirical risk, mutual-information intuition.
- Optimization: SGD/AdamW, EMA updates, stop-gradient, cosine LR, weight decay.
- Representation evaluation: linear separability, nearest-neighbor retrieval, clustering purity.

### Environment
Use `uv`; avoid global dependencies.

```bash
cd /Users/amananand/Projects/exps
uv init jepa-audio-ssl
cd jepa-audio-ssl
uv add torch torchaudio torchvision numpy scipy matplotlib librosa soundfile tqdm einops scikit-learn pandas tensorboard pytest ruff
uv run python -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__)"
```

Optional GPU checks:

```bash
uv run python - <<'PYCHECK'
import torch
print('cuda', torch.cuda.is_available())
print('mps', torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False)
PYCHECK
```

---

## Core Reading List

### JEPA and predictive SSL
1. LeCun, "A Path Towards Autonomous Machine Intelligence" — high-level JEPA motivation.
2. I-JEPA: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture" — core architecture.
3. V-JEPA / V-JEPA 2 materials — temporal prediction and video-style target blocks.
4. BYOL: "Bootstrap Your Own Latent" — EMA target and no-negative SSL.
5. SimSiam — stop-gradient/collapse analysis.
6. VICReg / Barlow Twins — variance/covariance regularization alternatives.
7. MAE: "Masked Autoencoders Are Scalable Vision Learners" — reconstruction baseline.

### Audio SSL
1. wav2vec 2.0 — latent speech prediction with contrastive targets.
2. HuBERT — masked prediction with offline cluster targets.
3. data2vec / data2vec 2.0 — teacher representations as targets across modalities.
4. BYOL-A — non-contrastive audio representation learning.
5. AudioMAE / Masked Spectrogram Modeling — masked reconstruction baseline.
6. AST / PaSST — spectrogram patches as transformer tokens.

---

# Week 1 — Foundations: JEPA Intuition, SSL Taxonomy, and Audio Patches

Theme: understand why JEPA predicts in representation space rather than pixel/waveform space, then build the audio-token substrate.

## Day 1 — SSL map: contrastive, generative, joint-embedding, predictive

Reading:
- LeCun JEPA essay/position paper sections on world models and abstraction.
- I-JEPA intro and method overview.
- BYOL abstract/introduction.

Math exercise:
- Write the empirical risk for reconstruction, InfoNCE, and joint-embedding prediction.
- Explain what information each loss encourages/discourages.

Coding lab:
- Create project skeleton: `src/jepa_audio/{config.py,data,features,masking,models}`.
- Implement a synthetic dataset: sine waves, chirps, noise bursts, two-tone mixtures.

Deliverable:
- Script that generates 100 synthetic clips and saves waveform + log-mel plots.

Evaluation:
- Visual check that log-mel captures frequency/time structure.
- Unit test shape: waveform `[T]`, log-mel `[n_mels, frames]`.

## Day 2 — Audio front end: STFT, mel, log compression

Reading:
- torchaudio MelSpectrogram docs.
- AST or PaSST patching sections.

Math exercise:
- Derive STFT frame count from sample rate, clip duration, window, and hop.
- Compare time/frequency resolution for `(n_fft=400, hop=160)` vs `(n_fft=1024, hop=256)`.

Coding lab:
- Implement `LogMelFrontend` with configurable `sample_rate`, `n_fft`, `hop_length`, `n_mels`, `f_min`, `f_max`.
- Add per-sample normalization and optional dataset-level mean/std.

Deliverable:
- `uv run python experiments/plot_logmel_grid.py --dataset synthetic`

Evaluation:
- Plot grid of 16 log-mels.
- Verify no NaNs/Infs.
- Report mean/std distribution.

## Day 3 — Patching spectrograms like images

Reading:
- ViT patch embedding recap.
- I-JEPA architecture section on context and target blocks.

Math exercise:
- If log-mel is `[80, 300]` and patch is `[8, 10]`, compute number of tokens.
- Compute attention complexity for 300 tokens vs 3000 frames.

Coding lab:
- Implement `Patchify2D` / `Unpatchify2D`.
- Implement `AudioPatchEmbed`: Conv2d patch projection to transformer dim.

Deliverable:
- Test round-trip patchify/unpatchify for divisible shapes.
- Script printing token shapes for different patch sizes.

Evaluation:
- Shape tests pass.
- Reconstruction from unpatchify exactly matches original for raw patches.

## Day 4 — Masking policies: context and targets

Reading:
- I-JEPA target block sampling.
- MAE masking strategy for contrast.

Math exercise:
- For `N` patches, context ratio `r_c`, target blocks `B`, target size `k`, compute expected visible and predicted tokens.
- Discuss why target blocks should be semantically meaningful, not random isolated pixels/frames.

Coding lab:
- Implement audio mask samplers: random patch, time-block, frequency-block, time-frequency rectangle, multi-block.
- Ensure context and target masks do not overlap unless deliberately allowed.

Deliverable:
- `experiments/visualize_masks.py` showing context/target overlays on log-mels.

Evaluation:
- Mask coverage stats.
- At least 4 mask visualizations.

## Day 5 — Tiny baselines: reconstruction vs representation prediction

Reading:
- MAE method.
- I-JEPA loss description.

Math exercise:
- Compare gradient paths for MAE reconstruction into pixels/log-mels vs JEPA prediction into target embedding with stop-gradient.
- Identify which parameters receive gradients.

Coding lab:
- Implement `TinyAudioMAE` and `TinyAudioJEPA`.
- Overfit 32 synthetic examples for both losses.

Deliverable:
- One training loop supporting both losses.

Evaluation:
- MAE reconstruction loss decreases.
- JEPA embedding MSE decreases on tiny data.

## Weekend review/project

Project:
- Write a 2-page note: "Why JEPA for audio instead of waveform reconstruction?"

Checkpoint deliverables:
- uv project, log-mel frontend, patch embedding, mask sampler, toy MAE, toy JEPA.

---

# Week 2 — JEPA Mechanics: Encoders, Predictors, EMA Target, Collapse

Theme: build the actual online/target JEPA mechanism and understand collapse diagnostics.

## Day 6 — Online encoder and target encoder

Reading:
- BYOL method section.
- I-JEPA encoder/target encoder setup.

Math exercise:
- EMA update: `phi_t = m phi_{t-1} + (1-m) theta_t`.
- Compute effective averaging window for `m = 0.99, 0.996, 0.999` using `1/(1-m)`.

Coding lab:
- Implement `AudioTransformerEncoder`, `update_ema(target, online, momentum)`, and `requires_grad_(target, False)`.
- Add cosine EMA schedule from 0.996 → 1.0.

Deliverable:
- Unit test: target params change after EMA but have no gradients.

Evaluation:
- Log online-target parameter distance across steps.

## Day 7 — Predictor architecture

Reading:
- I-JEPA predictor details.
- data2vec teacher-student prediction objective.

Math exercise:
- Define predictor input/output shapes for context embeddings `[B,Nc,D]`, target positions `[B,Nt]`, output `[B,Nt,D]`.
- Explain why predictor should not be too powerful relative to encoder.

Coding lab:
- Implement MLP predictor and shallow transformer predictor with target query tokens attending to context tokens.

Deliverable:
- `src/jepa_audio/models/predictor.py` with shape tests.

Evaluation:
- Forward pass on fake batch; finite scalar loss.

## Day 8 — Losses and normalization

Reading:
- BYOL loss normalization.
- VICReg variance/covariance regularizers.

Math exercise:
- Derive normalized MSE/cosine-loss gradient conceptually.
- Show why constant vectors can minimize naive MSE if teacher also collapses.

Coding lab:
- Implement smooth L1, cosine loss, normalized MSE, and VICReg-style diagnostics.

Deliverable:
- `src/jepa_audio/losses.py`
- `experiments/check_collapse_metrics.py`

Evaluation:
- Track embedding variance per dimension, covariance off-diagonal magnitude, and singular values.

## Day 9 — Full mini-JEPA training loop

Reading:
- Public I-JEPA implementation notes/code for training-loop pattern.

Math exercise:
- Draw computation graph and label gradient/no-gradient edges.

Coding lab:
- Implement `train_jepa.py`: log-mel, patchify, masks, online context encoding, no-grad target full encoding, gather target embeddings, predict, loss, backprop, EMA.

Deliverable:
- Train for 200 steps on synthetic audio.

Evaluation:
- Loss decreases.
- Embedding std does not collapse near zero.
- Parameter norms stable.

## Day 10 — First real dataset and probes

Reading:
- Speech Commands or ESC-50 dataset docs.
- Linear probing protocol examples.

Math exercise:
- Define frozen linear probe objective and train/val/test leakage risks.

Coding lab:
- Add `torchaudio.datasets.SPEECHCOMMANDS` loader.
- Implement `extract_embeddings.py` and `linear_probe.py`.

Deliverable:
- Baseline linear probe on random encoder and after mini-JEPA pretraining.

Evaluation:
- Top-1 accuracy, balanced accuracy, confusion matrix.

## Weekend review/project

Project:
- Train 3 variants: random encoder probe, MAE pretrain probe, JEPA pretrain probe.

Checkpoint deliverables:
- EMA target encoder, predictor, JEPA loss, collapse diagnostics, linear probe pipeline.

---

# Week 3 — Research Intuition: Objective Design, Audio Semantics, and Ablations

Theme: understand how representation prediction choices affect learned audio features.

## Day 11 — What should audio JEPA predict?

Reading:
- wav2vec 2.0, HuBERT, data2vec method sections.

Math exercise:
- Compare raw log-mel targets, encoder embeddings, averaged top-K teacher layers, and clustered pseudo-labels.

Coding lab:
- Add target variants: final layer, average of last `K` target layers, optional projection head target.

Deliverable:
- Config option `target_layers: [-1]` or `[-1, -2, -3]`.

Evaluation:
- Probe accuracy, embedding variance, nearest-neighbor qualitative retrieval.

## Day 12 — Positional information and leakage

Reading:
- I-JEPA positional embedding discussion.
- ViT positional embeddings.

Math exercise:
- Explain when position tokens let predictor solve geometry without learning audio semantics.

Coding lab:
- Add ablations: 2D sin-cos, learned positions, no positions in predictor, target position tokens only.

Deliverable:
- `configs/positional_ablation.yaml`

Evaluation:
- Check loss/probe mismatch and retrieval examples.

## Day 13 — Masking ablations for audio

Reading:
- AudioMAE masking strategy.
- SpecAugment time/frequency masking.

Math exercise:
- Reason which masks preserve semantics for speech, music, and environmental sounds.

Coding lab:
- Implement multi-scale target blocks: short gaps, long chunks, narrow bands, wide rectangles.

Deliverable:
- Run 4 masking policies for fixed budget.

Evaluation:
- Probe accuracy, loss curve, collapse metrics, retrieval recall@5.

## Day 14 — Predictor capacity and bottlenecks

Reading:
- BYOL/SimSiam collapse discussion.
- I-JEPA ablation tables.

Math exercise:
- Analyze underpowered vs overpowered predictor failure modes.

Coding lab:
- Ablate predictor: linear, 2-layer MLP, 2-block transformer, 4-block transformer.

Deliverable:
- `configs/predictor_ablation.yaml`

Evaluation:
- Params, throughput, pretrain loss, probe accuracy, representation anisotropy.

## Day 15 — Beyond classification: retrieval and invariance tests

Reading:
- Representation evaluation beyond linear probes.

Math exercise:
- Define cosine similarity retrieval and label-preserving augmentations.

Coding lab:
- Implement kNN retrieval and invariance tests: time shift, gain, additive noise, optional pitch/time stretch.

Deliverable:
- `experiments/retrieval_report.py` generating nearest-neighbor grids.

Evaluation:
- Recall@k, invariance cosine score, optional alignment/uniformity.

## Weekend review/project

Project:
- Create an ablation report covering masking, predictor depth, target layer choice, and EMA momentum.

Checkpoint deliverables:
- Ablation configs, retrieval/invariance evaluation, research note selecting final design.

---

# Week 4 — Final System: Build Our Own JEPA-Style SSL for Audio

Theme: integrate everything into a small but real audio SSL package and write the final book chapter.

## Day 16 — Final architecture spec

Reading:
- Re-read I-JEPA method and data2vec audio-relevant sections.

Math exercise:
- Formalize final objective:
  - audio clip `x`
  - log-mel transform `s = g(x)`
  - context index set `C`, target index set `T`
  - online encoder `f_theta`
  - target encoder `f_bar_phi`
  - predictor `q_psi`
  - loss `sum_{i in T} d(q_psi(f_theta(s_C), pos_i), stopgrad(f_bar_phi(s)_i))`
  - EMA `phi <- m phi + (1-m) theta`.

Coding lab:
- Freeze module boundaries: features, masking, encoder, predictor, JEPA wrapper, train/eval CLIs.

Deliverable:
- Architecture diagram in Mermaid or PNG.

Evaluation:
- End-to-end dry run from CLI.

## Day 17 — Training hygiene and reproducibility

Reading:
- PyTorch reproducibility notes.
- Good SSL logging examples.

Math exercise:
- Estimate memory use: batch size × token count × dim × layers.

Coding lab:
- Add seed control, configs, checkpoint save/resume, AMP, gradient clipping, splits, tensorboard logs, periodic embedding extraction.

Deliverable:
- `uv run python -m jepa_audio.train --config configs/audio_jepa_tiny.yaml`

Evaluation:
- Resume works; logs include loss, LR, EMA momentum, embedding std, target/pred norm.

## Day 18 — Evaluation suite

Reading:
- Linear probe sections from SSL papers.
- Dataset split documentation.

Math exercise:
- Explain why the probe must freeze encoder and define few-shot protocol.

Coding lab:
- Implement final evaluation: frozen linear probe, kNN classification, retrieval report, invariance report, optional UMAP/t-SNE.

Deliverable:
- `uv run python -m jepa_audio.eval_all --checkpoint ...`

Evaluation:
- Metrics JSON: `linear_top1`, `balanced_accuracy`, `knn_top1`, `retrieval_recall_at_5`, `embedding_std_mean`, `collapse_score`, `throughput_examples_per_sec`.

## Day 19 — Final ablation report

Reading:
- I-JEPA and AudioMAE ablation tables for style.

Math exercise:
- For each ablation, define the null hypothesis and expected direction.

Coding lab:
- Run compact ablations: no EMA, EMA low/high, random vs time-block masks, MSE vs cosine, MLP vs transformer predictor, MAE baseline.

Deliverable:
- `reports/ablation_summary.md`

Evaluation:
- Bullet report with variant, changed component, pretrain loss, probe top-1, collapse metric, interpretation.

## Day 20 — Package the final chapter and demo

Reading:
- Review all notes.

Math exercise:
- Write a concise derivation of JEPA audio loss and EMA dynamics suitable for a book chapter.

Coding lab:
- Create final demo: train tiny model, extract embeddings, run probe, show retrieval examples, run one ablation.

Deliverable:
- Final chapter draft: `book/04_build_audio_jepa.md`
- Demo command: `uv run python scripts/run_tiny_audio_jepa_demo.py`

Evaluation:
- Demo completes in 15–30 minutes on laptop/small GPU and produces checkpoint, metrics JSON, and report images.

## Weekend final project

Project:
- Polish implementation and chapter into a GitHub Pages-ready single-book structure.

Final artifacts:
- `book/` markdown chapters.
- `src/jepa_audio/` package.
- `configs/` reproducible configs.
- `reports/` metrics and plots.
- `README.md` with uv setup and quickstart.

---

# Concrete Mini-Projects

## Project A — Synthetic Audio JEPA Sandbox
- Data: sine waves, chirps, amplitude modulation, noise bursts, mixtures.
- Tasks: classify synthetic family via frozen probe; retrieve similar frequency/chirp patterns.
- Success: JEPA loss decreases, embeddings separate classes better than random, no collapse.

## Project B — Speech Commands Tiny SSL
- Data: 10-command subset, 1-second clips.
- Tasks: SSL pretrain without labels, frozen linear probe, kNN retrieval.
- Success: probe beats random baseline; retrieval neighbors share command/acoustic pattern.

## Project C — Audio Masking Study
- Variants: random patch, time block, frequency band, rectangle, multi-scale targets.
- Metrics: pretrain loss, linear top-1, balanced accuracy, collapse score, recall@5, throughput.
- Success: identify policy that improves probe/retrieval, not merely loss.

## Project D — Predictor and EMA Study
- Variants: EMA `0.99/0.996/0.999`, no EMA, MLP predictor, transformer predictor, cosine vs normalized MSE.
- Success: stable teacher and predictor sweet spot identified.

---

# Suggested PyTorch Module Blueprint

```text
jepa_audio/
  __init__.py
  config.py
  data/{synthetic.py,speech_commands.py,collate.py}
  features/{logmel.py,patchify.py}
  masking/{samplers.py,visualize.py}
  models/{pos_embed.py,encoder.py,predictor.py,jepa.py}
  losses.py
  train.py
  eval_probe.py
  eval_retrieval.py
  eval_invariance.py
  utils/{ema.py,seed.py,checkpoint.py,metrics.py}
scripts/run_tiny_audio_jepa_demo.py
configs/{audio_jepa_tiny.yaml,masking_ablation.yaml,predictor_ablation.yaml,positional_ablation.yaml}
book/{00_intro.md,01_ssl_and_jepa.md,02_audio_tokens_and_masks.md,03_training_and_evaluation.md,04_build_audio_jepa.md}
reports/ablation_summary.md
```

---

# Final Audio JEPA Blueprint

## Input pipeline
1. Load mono waveform, fixed duration.
2. Resample to 16 kHz.
3. Compute log-mel: `n_fft=400`, `hop_length=160`, `win_length=400`, `n_mels=80`.
4. Normalize per clip or train-set stats.
5. Pad/crop to fixed `[80, T]`.
6. Patchify with `[8, 5]` or `[8, 10]` patches.

## Masking
- Context visible: 40–70% of patches.
- Targets: 2–4 time-frequency rectangles.
- Avoid context/target overlap.
- Target encoder sees full spectrogram; gather target patch embeddings.

## Encoder
- Tiny default: dim 192/256, depth 4–6, heads 3–4, MLP ratio 4, 2D sin-cos positions.
- Scaling: dim 384, depth 8–12, longer pretraining.

## Predictor
- Start with depth-2 transformer predictor.
- Input: context encoded tokens + target query/position tokens.
- Output: target predictions `[B, N_t, D]`.
- Baseline: MLP predictor using pooled context + target position embedding.

## Target encoder
- Same architecture as online encoder.
- Initialized from online encoder.
- No gradients.
- EMA update after optimizer step; momentum 0.996 → 1.0.

## Loss
- Primary: normalized MSE or cosine distance between prediction and EMA target embedding.
- Diagnostics: prediction norm, target norm, embedding std, covariance off-diagonal, singular values, online-target distance.

---

# Evaluation Metrics

Training:
- JEPA loss, LR, EMA momentum, grad norm, examples/sec, online-target distance, pred/target norm.

Collapse:
- mean/min/max embedding std, covariance off-diagonal mean absolute value, effective rank/singular entropy, near-constant dimension percentage.

Downstream:
- frozen linear top-1, balanced accuracy, few-shot top-1, kNN top-1, retrieval recall@1/5/10, confusion matrix.

Audio robustness:
- cosine similarity under time shift, gain change, additive noise, mild time stretch/pitch shift.

Efficiency:
- steps/sec, examples/sec, peak memory, checkpoint size.

---

# Math Exercise Set

1. JEPA loss derivation with context `C`, target `T`, batch objective, stop-gradient terms.
2. EMA dynamics: unroll `phi_t = m phi_{t-1} + (1-m) theta_t` and interpret teacher as temporal ensemble.
3. Collapse analysis: constant-output solution and why asymmetry/EMA/normalization help but do not guarantee safety.
4. Patch complexity: token counts and attention cost `O(N^2D)`.
5. Mask expectation: expected coverage and overlap probability by simulation.
6. Probe protocol: frozen linear probe vs fine-tuning.
7. Representation geometry: covariance, effective rank, anisotropy, retrieval failure.

---

# Final Chapter Plan: Build our own JEPA-style SSL for audio

## Goal
Train a small audio JEPA model from scratch, evaluate learned representations, and reason about failures through ablations.

## Chapter sections
1. **Why audio JEPA?** Reconstruction wastes capacity on nuisance detail; latent prediction targets semantic structure.
2. **From waveform to tokens** Waveform → log-mel → normalization → 2D patches → embeddings.
3. **Context and target masks** Audio-specific time/frequency/rectangle masks.
4. **Architecture** Online encoder, EMA target encoder, predictor, positional encodings.
5. **Objective** Formal loss, stop-gradient, EMA update, normalized MSE/cosine.
6. **Training loop walkthrough** Batch, features, masks, online path, target path, loss, optimizer, EMA.
7. **Evaluation** Linear probe, kNN/retrieval, invariance, collapse diagnostics.
8. **Ablations** Mask type, predictor depth, EMA momentum, loss type, MAE baseline.
9. **Failure modes** Collapse, easy masks, predictor shortcuts, leakage, loss/probe mismatch.
10. **Extensions** Raw waveform, multi-resolution mels, streaming JEPA, audio-text alignment.

## Chapter code milestones
- Plot log-mel patches and masks.
- Overfit synthetic JEPA batch.
- Train tiny JEPA on Speech Commands subset.
- Run probe and retrieval.
- Run ablations and write interpretation.

## Final demo narrative
1. Start with waveform.
2. Convert to log-mel.
3. Hide target time-frequency blocks.
4. Encode visible context.
5. Predict target representations, not spectrogram pixels.
6. Update online model with loss.
7. Slowly update teacher with EMA.
8. Freeze encoder and test whether embeddings classify/retrieve audio.

---

# GitHub Pages Single-Book Structure

```text
book/
  index.md
  00_prereqs.md
  01_jepa_intuition.md
  02_audio_frontend.md
  03_masks_and_tokens.md
  04_build_audio_jepa.md
  05_evaluation_and_ablations.md
  assets/{logmel_examples.png,mask_examples.png,architecture.png}
```

MkDocs option:

```bash
uv add mkdocs mkdocs-material pymdown-extensions
uv run mkdocs new .
uv run mkdocs serve
```

`mkdocs.yml` sketch:

```yaml
site_name: JEPA for Audio SSL
theme:
  name: material
nav:
  - Home: index.md
  - Prereqs: 00_prereqs.md
  - JEPA Intuition: 01_jepa_intuition.md
  - Audio Frontend: 02_audio_frontend.md
  - Masks and Tokens: 03_masks_and_tokens.md
  - Build Audio JEPA: 04_build_audio_jepa.md
  - Evaluation and Ablations: 05_evaluation_and_ablations.md
markdown_extensions:
  - pymdownx.arithmatex
  - pymdownx.highlight
  - pymdownx.superfences
```

---

# Suggested Success Criteria by End of 4 Weeks

Minimum:
- Explain JEPA mathematically and intuitively.
- Working PyTorch audio JEPA prototype.
- Stable synthetic training without collapse.
- Beats random encoder on at least one frozen probe or retrieval metric.

Strong:
- Trains on Speech Commands or ESC-50 subset.
- Ablations show meaningful differences.
- Book chapter includes code, diagrams, interpretation.
- Repo can be run with `uv` and one command.

Stretch:
- Multi-resolution audio JEPA.
- Streaming/causal variant.
- Comparison against AudioMAE and BYOL-A-like baseline.
- GitHub Pages book published with reproducible reports.
