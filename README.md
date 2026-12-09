# SHIFT

SVD-Hilbert Informed Functional Temporal decomposition for pulmonary ventilation and perfusion assessment in dynamic lung MRI.

## Install

```bash
pip install -r requirements.txt
```

## Quick Start

Run the notebook demo from the repository root:

```bash
jupyter notebook demo.ipynb
```

Or run the CLI on a MAT file:

```bash
python shift.py --data-path data/pre_exercise.mat --data-key image --mask-key mask --dt 0.2052
```

## Repository Layout

- `shift.py`: core SHIFT pipeline, plotting utilities, and CLI entry point.
- `demo.ipynb`: notebook demo for the bundled in-vivo and phantom examples.
- `data/`: bundled demo inputs.

## Bundled Demo Data

- `data/phantom.mat` — digital phantom with known ventilation and perfusion defects.
- `data/pre_exercise.mat` and `data/post_exercise.mat` — paired dynamic lung MRI examples.

Each in-vivo file contains the image series, lung mask, respiratory-belt waveform and ECG heart-rate reference. The phantom includes simulated truth maps, defect masks and reference respiratory and cardiac rates.

Pass `--output-dir` to write a single `shift_results.mat` file with the computed maps and physiological estimates.

## License

MIT. See `LICENSE`.
