# Daneel — Computational Astrophysics 2026–27

A teaching package for modelling exoplanet transits and building detection
pipelines. The repository contains the course example code, a runnable CLI,
and Sphinx documentation.

Documentation: <https://tiziano1590.github.io/comp_astro_26/>.

## Installation

### Prerequisites

- Python >= 3.10

### Install from source

```bash
git clone https://github.com/tiziano1590/comp_astro_26.git
cd comp_astro_26
pip install .
```

### Development installation

```bash
pip install -e '.[dev,docs]'
```

## Usage

After installation, you can run daneel from the command line:

```bash
daneel -i <input_file> --transit [--output lightcurve.png]
```

### Command-line options

- `-i, --input`: Input parameter file (required)
- `-t, --transit`: Generate a transit light curve from the YAML input
- `-d, --detect`: Run a machine learning or a deep learning model for characterization.
- `--dream`: Train a GAN on light curves and generate synthetic transits (see below)
- `-a, --atmosphere`: Reserved for the course atmosphere exercise
- `-o, --output`: Output path for the transit plot (default: `lc.png`)

### Examples

```bash
# Run exoplanet detection
daneel -i examples/params.yaml --transit --output lightcurve.png

# Run a random forest model
daneel -i examples/params.yaml --detect rf

# Run a Convolutional Neural Network model
daneel -i examples/params.yaml --detect cnn

# Run both detection and atmospheric analysis
daneel -i examples/params.yaml --atmosphere

# Dream new worlds: train a GAN and generate synthetic transit light curves
daneel -i examples/params.yaml --dream
```

### Dreaming new worlds (`--dream`, Assignment 2 Task I)

`daneel.dream` trains a Generative Adversarial Network (a 2D-convolutional
DCGAN, written with TensorFlow/Keras) on TESS light curves and generates new,
synthetic transit light curves. All settings live in the `dream:` section of
the YAML file:

```yaml
dream:
  CSV_PATH: '/ca26/comp_astro_26/examples/tess_data.csv'  # training data; relative paths are resolved from the YAML file's folder
  label: 1                   # 1 = planets, 0 = non-planets, None = all curves
  n_samples: 2000            # light curves are resampled onto 2000 samples...
  image_side: 44             # ...truncated to 44*44 = 1936 points and reshaped to 44 x 44
  latent_dim: 100
  epochs: 300
  batch_size: 32
  learning_rate: 0.0002
  beta_1: 0.5
  n_generate: 8              # number of synthetic curves to generate
  random_state: 42
  output_dir: 'dream_output'
```

What the command does:

1. Reads the `flux_XXXX` columns of the CSV and keeps the requested class.
2. Normalises each curve to its own transit depth (baseline = 0, transit bottom
   ≈ -1, clipped to [-1, 1], which matches the generator's `tanh` output).
3. Resamples each curve onto 2000 samples (`tess_data.csv` has 1000 bins),
   truncates it to 1936 points and reshapes it into a 44 x 44 image.
4. Trains the generator and discriminator against each other.
5. Generates new 44 x 44 images and flattens them back into 1936-point 1D light
   curves.

Output in `output_dir`:

- `dream_generated_curves.png`: generated curves in their original 1D
  representation, next to real training curves. Dotted lines mark the image row
  boundaries.
- `dream_generated_images.png`: the same curves as the 44 x 44 images the GAN works with.
- `dream_losses.png`: generator and discriminator losses per epoch.
- `dream_generated_curves.npy`, `dream_generator.keras`: the generated curves and the trained generator.

**Limitations of the 44 x 44 representation**

- *Fake neighbourhoods:* pixels that are vertical neighbours in the image are
  44 samples apart in time. The 2D convolution kernels mix them as if they were
  adjacent, so the network learns correlations that do not exist in the light
  curve.
- *Broken continuity:* the last pixel of a row and the first pixel of the next
  row are consecutive in time but sit at opposite edges of the image. Generated
  curves therefore tend to show seams or jumps every 44 samples (see the dotted
  lines in the plot).
- *Time shifts are not image shifts:* moving a transit in time moves it across
  row boundaries instead of translating it in the image, so the translation
  equivariance of 2D convolutions does not match the physics.
- *Information loss:* truncating 2000 → 1936 discards the last 64 samples
  (3.2 % of the window), resampling 1000 → 2000 adds no information, and every
  curve must have the same fixed length.
- *No absolute depths:* curves are normalised to their own depth, so the GAN
  learns transit shapes and noise, not planet radii.
- *Small dataset:* about 470 planet curves makes the GAN prone to mode collapse
  and unstable training.

A 1D-convolutional (or recurrent) GAN working directly on the time series would
avoid the first four problems.

## Input File Format

The input file should be a YAML file containing the necessary parameters for the analysis.

## Development

Run the test suite and style checks with:

```bash
pytest
ruff check .
```

Build the documentation with `make -C docs html`.

## License

This project is licensed under the GNU General Public License v3.0.

## Author

Tiziano Zingales (tiziano.zingales@unipd.it)
