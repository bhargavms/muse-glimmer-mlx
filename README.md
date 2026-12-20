# muse-glimmer-mlx

Eval scripts and recorded results for the MLX quants of [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

The weights themselves live on Hugging Face:

- [mogra-ai/Muse-Glimmer-1.5-30B-oQ5e](https://huggingface.co/mogra-ai/Muse-Glimmer-1.5-30B-oQ5e) — 5-bit mixed-precision build for 36 GB Macs
- Local `oQ6e` comparison checkpoint used in these evals

This repository does not contain model weights.

## Layout

- `eval/oq5e_continue.py` — text, image, and 4K/8K KV-cache smoke tests
- `eval/oq5e_proof.py` — WikiText/code fidelity vs `oQ6e`, tool-calling, vision, and 16K/32K context
- `results/` — recorded JSON from the M4 Max runs
- `assets/` — synthetic images used by the vision checks

## Requirements

Apple Silicon Mac, local copies of the quantized checkpoints, and a `mlx-vlm` build that supports Muse Glimmer 1.5 image positions:

```bash
pip install "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm.git@fe418e09cfbade5e3629ef0c4b3961571c6c8ebf" pillow datasets numpy
```

By default the scripts look for:

```text
~/Models/Muse-Glimmer-1.5-30B-oQ5e
~/Models/Muse-Glimmer-1.5-30B-oQ6e
```

Override the model root with `MUSE_MODELS_DIR`.

## Run

```bash
python eval/oq5e_continue.py
python eval/oq5e_proof.py --phase fidelity
python eval/oq5e_proof.py --phase usability
python eval/oq5e_proof.py --phase context
```

Fidelity writes large `.npz` logit dumps under `results/`. Those files are gitignored.

The BF16 base checkpoint does not fit in 48 GB unified memory, so the proof script compares `oQ5e` with `oQ6e` rather than with BF16.

## Contributing

Only the repository owner has write access. Everyone else must fork this repository and open a pull request from that fork. CI runs on `pull_request` with read-only `GITHUB_TOKEN` permissions and does not use repository secrets.

## CI

Pull requests run `python scripts/ci_check.py`. That check compiles the eval scripts, validates the recorded JSON, and confirms the vision fixtures are present. It does not download model weights or run MLX.

## License

Apache License 2.0. The original model is by Meta Superintelligence Labs.
