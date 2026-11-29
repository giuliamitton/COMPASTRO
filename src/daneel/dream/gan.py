"""
daneel.dream -- a Generative Adversarial Network that "dreams" synthetic
transit light curves (Assignment 2, Task I).

Pipeline
--------
1. Read the TESS light curves (``flux_0000 ... flux_NNNN`` columns) from the
   CSV given in the YAML file and keep the requested class (planets by default).
2. Normalise every curve to its own transit depth:
       y = (flux - median) / (median - low_percentile)
   so the out-of-transit baseline sits at 0 and the bottom of the transit at
   about -1, then clip to [-1, 1] (outliers are removed, and the range matches
   the ``tanh`` output of the generator).
3. Resample every curve onto ``n_samples`` (= 2000) points, truncate it to
   ``image_side**2`` (= 44 x 44 = 1936) points and reshape it into a square
   44 x 44 "image", which is what a 2D-convolutional DCGAN expects.
4. Train a DCGAN (generator + discriminator, Adam, binary cross-entropy).
5. Generate new 44 x 44 images, flatten them back to 1936-point 1D light
   curves and plot them next to real training curves.

Limitations of the 44 x 44 representation (see also the README)
---------------------------------------------------------------
* Two pixels that are vertical neighbours in the image are 44 samples apart in
  time, while the last pixel of a row and the first pixel of the next row are
  consecutive in time but sit at opposite edges of the image. The 2D
  convolution kernels therefore learn a neighbourhood that does not exist in
  the light curve, and the generated curves tend to show seams/discontinuities
  every 44 samples.
* Translation equivariance of 2D convolutions does not correspond to a time
  shift: shifting a transit in time moves it across row boundaries.
* Truncating to 1936 points throws away the last 64 samples (3.2 % of the
  window), and the 1000 -> 2000 resampling adds no new information.
* Each curve is normalised to its own depth, so absolute depths (i.e. planet
  radii) are not learned; the output is in "depth units".
* A small training set (~470 curves) makes the GAN prone to mode collapse.
A 1D-convolutional (or recurrent) GAN acting directly on the time series
avoids the first three problems.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class Dream:
    """Train a DCGAN on TESS light curves and generate synthetic transits."""

    def __init__(self, params_dict, base_dir="."):
        params_dict = params_dict or {}
        csv_path = Path(params_dict.get("CSV_PATH", "tess_data.csv"))
        # Relative paths are resolved against the YAML file's folder first,
        # then against the current working directory.
        if not csv_path.is_absolute() and not csv_path.is_file():
            csv_path = Path(base_dir) / csv_path
        self.csv_path = csv_path

        self.label = params_dict.get("label", 1)  # 1 = planets, 0 = non-planets, None = all
        self.n_samples = int(params_dict.get("n_samples", 2000))
        self.image_side = int(params_dict.get("image_side", 44))
        self.latent_dim = int(params_dict.get("latent_dim", 100))
        self.epochs = int(params_dict.get("epochs", 300))
        self.batch_size = int(params_dict.get("batch_size", 32))
        self.learning_rate = float(params_dict.get("learning_rate", 2e-4))
        self.beta_1 = float(params_dict.get("beta_1", 0.5))
        self.n_generate = int(params_dict.get("n_generate", 8))
        self.random_state = int(params_dict.get("random_state", 42))
        self.output_dir = Path(params_dict.get("output_dir", "dream_output"))

        self.n_pixels = self.image_side**2
        if self.n_pixels > self.n_samples:
            raise ValueError(
                f"image_side**2 = {self.n_pixels} is larger than n_samples = {self.n_samples}"
            )

    # ------------------------------------------------------------------ data
    def load_data(self):
        """Read, normalise, resample, truncate and reshape the light curves."""
        df = pd.read_csv(self.csv_path)
        flux_cols = sorted(c for c in df.columns if c.startswith("flux_") and not c.startswith("flux_err"))
        if self.label is not None:
            df = df[df["label"] == self.label]
        flux = df[flux_cols].to_numpy(dtype=float)
        print(f"Loaded {len(flux)} light curves with {flux.shape[1]} bins from {self.csv_path}")

        # Depth normalisation: baseline -> 0, transit bottom -> -1
        median = np.median(flux, axis=1, keepdims=True)
        low = np.percentile(flux, 0.5, axis=1, keepdims=True)
        depth = np.clip(median - low, 1e-12, None)
        norm = np.clip((flux - median) / depth, -1.0, 1.0)

        # Resample onto n_samples points (2000), then truncate to side**2 (1936)
        old_x = np.linspace(0.0, 1.0, norm.shape[1])
        new_x = np.linspace(0.0, 1.0, self.n_samples)
        resampled = np.array([np.interp(new_x, old_x, curve) for curve in norm])
        truncated = resampled[:, : self.n_pixels]

        images = truncated.reshape(-1, self.image_side, self.image_side, 1).astype("float32")
        print(
            f"Curves: {flux.shape[1]} bins -> {self.n_samples} samples -> truncated to "
            f"{self.n_pixels} -> images of shape {images.shape[1:]}"
        )
        return images

    # ---------------------------------------------------------------- models
    def build_generator(self):
        from tensorflow.keras import layers, models

        s = self.image_side // 4  # 44 -> 11
        return models.Sequential(
            [
                layers.Input(shape=(self.latent_dim,)),
                layers.Dense(s * s * 128, use_bias=False),
                layers.BatchNormalization(),
                layers.LeakyReLU(0.2),
                layers.Reshape((s, s, 128)),
                layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),  # 22x22
                layers.BatchNormalization(),
                layers.LeakyReLU(0.2),
                layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False),  # 44x44
                layers.BatchNormalization(),
                layers.LeakyReLU(0.2),
                layers.Conv2D(1, 3, padding="same", activation="tanh"),
            ],
            name="generator",
        )

    def build_discriminator(self):
        from tensorflow.keras import layers, models

        return models.Sequential(
            [
                layers.Input(shape=(self.image_side, self.image_side, 1)),
                layers.Conv2D(32, 4, strides=2, padding="same"),  # 22x22
                layers.LeakyReLU(0.2),
                layers.Dropout(0.3),
                layers.Conv2D(64, 4, strides=2, padding="same"),  # 11x11
                layers.LeakyReLU(0.2),
                layers.Dropout(0.3),
                layers.Flatten(),
                layers.Dense(1),  # logits
            ],
            name="discriminator",
        )

    # -------------------------------------------------------------- training
    def train(self, images):
        import tensorflow as tf

        tf.random.set_seed(self.random_state)
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()
        self.generator.summary()
        self.discriminator.summary()

        bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        g_opt = tf.keras.optimizers.Adam(self.learning_rate, beta_1=self.beta_1)
        d_opt = tf.keras.optimizers.Adam(self.learning_rate, beta_1=self.beta_1)

        @tf.function
        def train_step(real):
            noise = tf.random.normal([tf.shape(real)[0], self.latent_dim])
            with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
                fake = self.generator(noise, training=True)
                real_logits = self.discriminator(real, training=True)
                fake_logits = self.discriminator(fake, training=True)
                # one-sided label smoothing (0.9) stabilises the discriminator
                d_loss = bce(0.9 * tf.ones_like(real_logits), real_logits) + bce(
                    tf.zeros_like(fake_logits), fake_logits
                )
                g_loss = bce(tf.ones_like(fake_logits), fake_logits)
            g_opt.apply_gradients(
                zip(g_tape.gradient(g_loss, self.generator.trainable_variables),
                    self.generator.trainable_variables)
            )
            d_opt.apply_gradients(
                zip(d_tape.gradient(d_loss, self.discriminator.trainable_variables),
                    self.discriminator.trainable_variables)
            )
            return g_loss, d_loss

        dataset = (
            tf.data.Dataset.from_tensor_slices(images)
            .shuffle(len(images), seed=self.random_state)
            .batch(self.batch_size)
        )

        self.history = {"g_loss": [], "d_loss": []}
        print(f"\nTraining GAN for {self.epochs} epochs on {len(images)} curves")
        for epoch in range(1, self.epochs + 1):
            g_losses, d_losses = [], []
            for batch in dataset:
                g_loss, d_loss = train_step(batch)
                g_losses.append(float(g_loss))
                d_losses.append(float(d_loss))
            self.history["g_loss"].append(np.mean(g_losses))
            self.history["d_loss"].append(np.mean(d_losses))
            if epoch == 1 or epoch % 25 == 0 or epoch == self.epochs:
                print(f"  epoch {epoch:4d}  G loss {np.mean(g_losses):.4f}  D loss {np.mean(d_losses):.4f}")

    def generate(self, n):
        import tensorflow as tf

        noise = tf.random.normal([n, self.latent_dim], seed=self.random_state)
        images = self.generator(noise, training=False).numpy()
        return images, images.reshape(n, self.n_pixels)  # back to 1D light curves

    # ---------------------------------------------------------------- plots
    def plot_losses(self, path):
        plt.figure(figsize=(8, 4))
        plt.plot(self.history["g_loss"], label="Generator")
        plt.plot(self.history["d_loss"], label="Discriminator")
        plt.xlabel("Epoch")
        plt.ylabel("Binary cross-entropy loss")
        plt.title("GAN training losses")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    def plot_curves(self, real_curves, fake_curves, path):
        """Generated curves in their original 1D representation, next to real ones."""
        n = len(fake_curves)
        t = np.arange(self.n_pixels)
        fig, axes = plt.subplots(n, 2, figsize=(14, 2.2 * n), sharex=True, sharey=True)
        axes = np.atleast_2d(axes)
        for i in range(n):
            axes[i, 0].plot(t, real_curves[i], lw=0.6, color="tab:blue")
            axes[i, 1].plot(t, fake_curves[i], lw=0.6, color="tab:red")
            for ax in axes[i]:
                # dotted lines mark the row boundaries of the 44 x 44 image
                for b in range(self.image_side, self.n_pixels, self.image_side):
                    ax.axvline(b, color="grey", lw=0.3, ls=":", alpha=0.5)
                ax.grid(alpha=0.2)
            axes[i, 0].set_ylabel("Norm. flux\n(depth units)")
        axes[0, 0].set_title("Real TESS light curves (training set)")
        axes[0, 1].set_title("GAN-generated light curves")
        axes[-1, 0].set_xlabel(f"Sample index (resampled to {self.n_samples}, truncated to {self.n_pixels})")
        axes[-1, 1].set_xlabel(f"Sample index (resampled to {self.n_samples}, truncated to {self.n_pixels})")
        fig.suptitle("daneel --dream: synthetic transit light curves (0 = baseline, -1 = transit depth)")
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_images(self, real_images, fake_images, path):
        """The same curves in the 44 x 44 representation the GAN actually sees."""
        n = len(fake_images)
        fig, axes = plt.subplots(2, n, figsize=(1.8 * n, 4))
        for i in range(n):
            axes[0, i].imshow(real_images[i, :, :, 0], cmap="viridis", vmin=-1, vmax=1)
            axes[1, i].imshow(fake_images[i, :, :, 0], cmap="viridis", vmin=-1, vmax=1)
            axes[0, i].axis("off")
            axes[1, i].axis("off")
        axes[0, 0].set_title("real", loc="left")
        axes[1, 0].set_title("generated", loc="left")
        fig.suptitle(f"{self.image_side} x {self.image_side} image representation")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------ run
    def run(self):
        rng = np.random.default_rng(self.random_state)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        images = self.load_data()
        self.train(images)
        fake_images, fake_curves = self.generate(self.n_generate)

        idx = rng.choice(len(images), self.n_generate, replace=False)
        real_images = images[idx]
        real_curves = real_images.reshape(self.n_generate, self.n_pixels)

        out = self.output_dir
        self.plot_losses(out / "dream_losses.png")
        self.plot_curves(real_curves, fake_curves, out / "dream_generated_curves.png")
        self.plot_images(real_images, fake_images, out / "dream_generated_images.png")
        np.save(out / "dream_generated_curves.npy", fake_curves)
        self.generator.save(out / "dream_generator.keras")

        print(f"\nSaved to {out}/:")
        for name in (
            "dream_generated_curves.png",
            "dream_generated_images.png",
            "dream_losses.png",
            "dream_generated_curves.npy",
            "dream_generator.keras",
        ):
            print(f"  - {name}")
