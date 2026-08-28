# Conformer ASR

A from-scratch PyTorch implementation of the [Conformer](https://arxiv.org/abs/2005.08100) architecture for Automatic Speech Recognition (ASR), trained with CTC loss on the LibriSpeech dataset.

The model combines convolutional subsampling, multi-headed self-attention with relative positional encoding, and depthwise convolution modules to capture both local and global dependencies in speech, following the original Conformer paper. Training also supports an auxiliary intermediate CTC loss for improved convergence.

## Features

- Conformer encoder built from scratch (feed-forward, multi-head self-attention with relative positional encoding, convolution, and residual modules)
- CTC-based training and greedy CTC decoding
- WordPiece tokenizer training/loading via Hugging Face `tokenizers`
- On-the-fly log-mel spectrogram extraction with SpecAugment
- Mixed-precision training with gradient accumulation and gradient clipping
- Transformer-style learning rate scheduler with warmup
- Intermediate (auxiliary) CTC loss at a configurable encoder block
- WER/CER tracking during training and evaluation
- Checkpointing and resumable training

## Repository Structure

```
Conformer_ASR/
├── config.yaml                  # All model, dataset, tokenizer, and training hyperparameters
├── train.py                     # Entry point: builds dataset, model, optimizer, and starts training
├── engine.py                    # Training/evaluation loops (train_step, test_step, train)
├── utils.py                     # Checkpointing, entropy/blank-probability metrics, CTC post-processing
├── tokenizer.json                # Pretrained/saved WordPiece tokenizer
├── dataset/
│   ├── custom_dataset.py        # Dataset class pairing audio waveforms with tokenized transcripts
│   ├── custom_collate.py        # Batch collation with padding
│   ├── waveform_pipeline.py     # Waveform -> log-mel spectrogram pipeline
│   ├── spec_aug.py              # SpecAugment (frequency/time masking)
│   └── utils.py                 # File discovery + tokenizer training/loading
└── model/
    ├── scheduler.py              # Transformer LR scheduler (warmup + inverse sqrt decay)
    ├── utils.py                  # Model-side helper utilities
    └── modules/
        ├── conformer.py               # Top-level Conformer model (encoder + CTC heads)
        ├── conformer_encoder.py       # Stack of Conformer blocks + subsampling + positional encoding
        ├── conformer_block.py         # Single Conformer block (FF -> MHSA -> Conv -> FF)
        ├── feed_forward_module.py     # Macaron-style feed-forward module
        ├── mhsa_module.py             # Multi-head self-attention module wrapper
        ├── relative_mhsa.py           # Relative-position multi-head self-attention
        ├── relative_positional_encoding.py
        ├── convolution_module.py      # Conformer convolution module
        ├── convolution_subsampling.py # Initial 4x time-downsampling convolutional front-end
        ├── depthwise.py               # Depthwise convolution layer
        ├── pointwise.py               # Pointwise (1x1) convolution layer
        ├── residual_connection.py     # Residual/scaled-residual wrapper
        ├── noisy_layer.py             # Noisy linear layer utility
        └── transpose.py               # Small tensor-transpose helper module
```

## Requirements

- Python 3.9+
- PyTorch (with CUDA recommended for training)
- torchaudio
- [tokenizers](https://github.com/huggingface/tokenizers)
- [jiwer](https://github.com/jitsi/jiwer) (WER/CER computation)
- PyYAML
- soundfile

Install with:

```bash
pip install torch torchaudio tokenizers jiwer pyyaml soundfile
```

> No `requirements.txt` is included in the repository yet; install the packages above (matching your CUDA version for `torch`/`torchaudio`).

## Dataset

The project is set up for [LibriSpeech](https://www.openslr.org/12), expecting FLAC audio files paired with LibriSpeech-style transcript files (`.trans.txt`) in the same directory tree. `dataset/utils.py::get_files` walks the given directories and separates `.flac` audio files from transcript files automatically.

Download and extract the LibriSpeech splits you need (e.g. `train-clean-100`, `train-clean-360`, `train-other-500`, `test-clean`), then point `dataset.train_path` / `dataset.test_path` in `config.yaml` at their locations.

## Configuration

All hyperparameters live in `config.yaml`, split into four sections:

- **model** — encoder dimensionality, number of attention heads, number of Conformer blocks, subsampling factor, vocab size, etc.
- **dataset** — paths to train/test data, sample rate, STFT/mel-spectrogram settings, and SpecAugment parameters.
- **tokenizer** — path to the tokenizer file, whether to train a new WordPiece tokenizer or load a pretrained one, and special tokens.
- **training** — batch size, optimizer betas/eps/weight decay, warmup steps, number of epochs, mixed precision, gradient accumulation, intermediate loss ratio, and checkpoint paths.

Edit `config.yaml` before training to match your environment (in particular, update `dataset.train_path` and `dataset.test_path` to your local LibriSpeech location).

## Training

Once `config.yaml` is set up and the dataset is downloaded, start training with:

```bash
python train.py
```

This will:

1. Index the training/test audio and transcript files.
2. Train a new WordPiece tokenizer from the transcripts (or load an existing one if `tokenizer.pretrained_tokenizer: true`).
3. Build the mel-spectrogram + SpecAugment pipeline and data loaders.
4. Construct the Conformer model, optimizer (Adam), and the Transformer-style LR scheduler.
5. Run the training loop, printing loss, gradient norm, entropy, blank probability, WER, and CER at the interval set by `training.monitor_steps`.
6. Save a checkpoint whenever test loss improves, to `f"{checkpoint_path}_{epoch}.pt"`.

### Resuming training

Set `training.retraining: true` and `training.load_checkpoint_path` to a saved checkpoint in `config.yaml`, then re-run `python train.py`. Model, optimizer, scheduler, and scaler states will be restored, and training resumes from the saved epoch and best loss.

## Model Details

- **Input**: log-mel spectrograms (`n_mels` bins, configurable window/hop length).
- **Subsampling**: convolutional front-end reduces time resolution by a factor of ~4 before entering the Conformer stack.
- **Encoder**: a stack of `block_num` Conformer blocks, each composed of a feed-forward module, relative-position multi-head self-attention, a depthwise convolution module, and a second feed-forward module, with residual connections and layer normalization throughout.
- **Output head**: a linear CTC projection over the vocabulary; the model can optionally emit an auxiliary intermediate CTC prediction from a configurable block (`training.inter_block`) to stabilize deeper training, weighted by `training.inter_loss_ratio`.
- **Loss**: `torch.nn.CTCLoss`, decoded greedily with a custom CTC collapse (`utils.ctc_decode`) plus WordPiece cleanup (`utils.clean_wp`) for WER/CER scoring.

## License

No license file is currently included in the repository. Add one if you intend to share or reuse this code publicly.
