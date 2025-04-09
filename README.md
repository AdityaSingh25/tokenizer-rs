# Basic Byte Pair Encoding (BPE) Tokenizer

A minimal but production-ready implementation of a Byte Pair Encoding (BPE) tokenizer in Rust.

## Features

- Byte-level vocabulary initialization (0–255).
- BPE training with deterministic merges.
- Encode & decode functions.
- Save/load model as JSON (with versioning).
- CLI for training, encoding, and decoding.

## Usage

### Build

```bash
cargo build --release
```

### Train a Model

```bash
./target/release/bpe train 300 corpus.txt model.json
```

- `300` → target vocabulary size
- `corpus.txt` → training text file
- `model.json` → output model file

### Encode Text

```bash
./target/release/bpe encode model.json "banana bandana"
# Output: 98,257,300
```

### Decode IDs

```bash
./target/release/bpe decode model.json "98,257,300"
# Output: banana bandana
```

## Run tests:

```bash
cargo test
```
