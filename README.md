<div align="center">
<h1>The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show</h1>

**Parsa Esmati**\* · **Somjit Nath**\*
<br>
**Katja Hofmann** · **Derek Nowrouzezahrai** · **Samira Ebrahimi Kahou**† · **Majid Mirmehdi**†
<br>
**\*Equal contribution · †Equal supervision**

**Accepted at NeurIPS 2026 (Spotlight 🌟)**

<a href="https://arxiv.org/abs/2606.05328"><img src="https://img.shields.io/badge/arXiv-2606.05328-b31b1b" alt="arXiv"></a>
</div>

## Start here

Imagine two short videos. In both, a ball rolls behind a screen. In video A, it comes out on the other side. In video B, the screen moves away and the ball has disappeared.

**Can we tell which event is physically possible by looking inside a video model?**

This repository contains the code for [The Invisible Hand of Physics](https://arxiv.org/abs/2606.05328). We give a pretrained model a video and record the numbers it computes inside each layer. We then train a small model called a **linear probe** to read those numbers. The original video model stays fixed.

The toy examples below use made-up numbers to explain the code.

[Follow one video](#follow-one-video) · [Choose an experiment](#choose-an-experiment) · [Run the code](#run-the-code) · [Read the results](#read-the-results) · [Find a script](#find-a-script)

### Watch the 90-second overview

https://github.com/user-attachments/assets/0b41cf71-b8c6-4012-af8e-675a375f580a

## Follow one video

Let's follow video A through the Wan 2.1 experiment.

### Where does the correct answer come from?

The dataset gives the answer. For IntPhys, the script reads `is_possible` from `status.json`. It writes one row per video in a table called a CSV. Video A gets label `1` (plausible). Video B gets label `0` (impossible).

We use many labeled videos to train the probe. We save some scenarios for later so we can test it on new examples.

### What does Wan do with the video?

Wan first turns the video into a smaller set of numbers called a **latent**. It then moves this latent toward noise, one step at a time. This is **inversion**. The frames stay in their original time order.

During inversion, Wan runs the video through a series of layers called **blocks**. Each block passes a set of numbers, called **features**, to the next part of the model. These numbers are its **hidden states**. A **forward hook** records them as the block finishes.

| Term | What it means | Example |
| --- | --- | --- |
| Frame | One image in the video | Frame 12 shows the ball near the screen. |
| Step | One update of the video latent | At step 50 we record features for the whole clip. |
| Block | One layer inside the transformer | We can read block 12 at both step 10 and step 50. |
| Token | One unit of input to a block | A token can represent a small patch of the compressed video. |

### What do we save?

Imagine one block produces four tokens. Each token has two features. To keep one vector for the video, the code takes the average of each column. This is **mean pooling**.

| Token | Feature 1 | Feature 2 |
| --- | ---: | ---: |
| 1 | 1 | 3 |
| 2 | 5 | 7 |
| 3 | 9 | 11 |
| 4 | 13 | 15 |
| **Mean** | **7** | **9** |

The probe gets `[7, 9]` for this block. The average loses the order of the tokens. It cannot tell us which token contained 13.

For Wan 2.1 T2V 1.3B, saving all blocks gives a tensor of shape `[30, 1, 1536]` for one video at one step. That means 30 blocks, one pooled vector per block and 1,536 numbers per vector.

| File inside a video's folder | What it contains |
| --- | --- |
| `meta.json` | The input path, prompt, label and run settings |
| `step_0050/block_outputs.pt` | Features from step 50, if you chose that step |
| `noise_latent.pt` | The noise recovered at the end of inversion, used to regenerate the video |

### How does the probe learn?

Choose one saved step, for example step 50. Each block gets its own linear classifier. The classifier for block 12 sees only block 12's vector from each video.

For each label, the classifier multiplies the features by weights, adds them up and adds a constant called a bias. For the vector `[7, 9]`, weights `[1, −1]` and a bias of 3 give a score of `7 × 1 + 9 × (−1) + 3 = 1`. The other label has its own weights and bias. During training, the probe adjusts these values to give the correct label a higher score.

We keep all versions of the same scenario together when splitting the data. That keeps video A and video B on the same side of the training and validation split.

Suppose one classifier gives these scores on a pair in the validation set. The higher score decides the label.

| Video | True label | Impossible score | Plausible score | Prediction | Plausible minus impossible |
| --- | --- | ---: | ---: | --- | ---: |
| A | Plausible | 2 | 1 | Impossible | −1 |
| B | Impossible | 3 | 1 | Impossible | −2 |

- **Per-video accuracy** asks whether each prediction is correct. Only B is correct, so the accuracy is 1/2 = **50%**.
- **Pairwise accuracy** asks whether the plausible video ranks higher. A scores −1 and B scores −2. Since −1 is higher, the pair is correct, giving 1/1 = **100%**.

The classifier got A's label wrong but still ranked the videos correctly. Training uses individual videos. Evaluation compares every plausible video with every impossible video in the same scenario. A tie earns half a point.

## Choose an experiment

| Your question | Data | What to run |
| --- | --- | --- |
| Can the probe tell possible and impossible events apart? | IntPhys or InfLevel | Extract features, then run [probe_pairwise.py](probe_pairwise.py). |
| Can it estimate where the ball started and how fast it moved? | PhyWorld | Extract features, then run [probe_regress.py](probe_regress.py). |
| Does a video encoder also contain useful information? | The same clips | Use [encode_video_encoder.py](encode_video_encoder.py) to extract features in one pass, then train the matching probe. |
| What changes if we add noise inside one block? | Plausible clips from a text-to-video inversion run | Use the saved noise and trained classifier in [intervention.py](intervention.py). |

**For a first run**, choose Wan 2.1 and IntPhys. Prepare the IntPhys CSV, run the first Wan command, then train the IntPhys probe. You can stop there. The other models and the intervention are separate experiments.

## Run the code

Run the commands from the repository root, the folder that contains this README. If you use Conda, [environment.yaml](environment.yaml) defines the project environment.

```bash
conda env create -f environment.yaml
conda activate vdmphys
```

Replace the example paths with your own. `CKPT` holds the pretrained models, `DATA` holds the datasets and `OUT` is where the scripts write results.

```bash
CKPT=/path/to/checkpoints
DATA=/path/to/datasets
OUT=/path/to/results
```

### Step 1. Prepare the data

Download the dataset you want to use. The links below point to the dataset projects.

- [IntPhys](https://intphys.cognitive-ml.fr/download.html) uses the dev set with folders `O1`, `O2` and `O3`.
- [InfLevel](https://github.com/allenai/inflevel) uses InfLevel-Lab. The script reads event codes from file names to assign labels.
- [PhyWorld](https://github.com/phyworld/phyworld) uses the parabola evaluation set. Its HDF5 file already contains the videos and their starting values.

For IntPhys or InfLevel, run the line for your dataset.

```bash
python create_intphys_csv.py /path/to/datasets/intphys/dev      # the folder with O1/ O2/ O3/
python create_inflevel_csv.py /path/to/datasets/inflevel_lab    # the folder with continuity/ gravity/ solidity/
```

IntPhys creates `intphys_dev.csv`. InfLevel creates `inflevel.csv` and a file for each principle found in the data, such as `inflevel_gravity.csv`, `inflevel_solidity.csv` and `inflevel_continuity.csv`.

For PhyWorld, skip the CSV step. You can download the evaluation data with this command.

```bash
hf download magicr/phyworld --repo-type dataset --include "*parabola*eval*" --local-dir /path/to/datasets/phyworld
```

### Step 2. Extract features

Download the checkpoint for the model you choose. The [Hugging Face guide](https://huggingface.co/docs/huggingface_hub/guides/cli) explains how to use the `hf` command. For Wan, use the following command.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir $CKPT/Wan2.1-T2V-1.3B-Diffusers
```

The diffusion scripts create a folder with the date and time under `--output-dir`. Keep that folder path for step 3.

| Flag | What it does |
| --- | --- |
| `--reverse_sample` | Starts inversion from an existing video. |
| `--steps 100` | Runs 100 updates, numbered 0 through 99. |
| `--capture-steps 0 10 50` | Saves features at these three steps. The model still runs all 100 updates. |
| `--batch-size 16` | Loads up to 16 videos at a time. Try a smaller value if you run out of GPU memory. |

#### Wan 2.1

Use [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). Choose the part for your dataset. For IntPhys, stop before the InfLevel loop.

```bash
# IntPhys
python inference.py \
  --ckpt-dir $CKPT/Wan2.1-T2V-1.3B-Diffusers \
  --data-dir $DATA/intphys/dev --dataset intphys --meta-csv intphys_dev.csv \
  --output-dir $OUT/wan/intphys \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16

# InfLevel, one run per principle
for p in gravity solidity continuity; do
  python inference.py \
    --ckpt-dir $CKPT/Wan2.1-T2V-1.3B-Diffusers \
    --data-dir $DATA/inflevel_lab --dataset inflevel --meta-csv inflevel_$p.csv \
    --output-dir $OUT/wan/inflevel_$p \
    --reverse_sample --steps 100 --guidance-scale 1 \
    --capture-steps 0 10 20 30 40 50 60 70 80 90 \
    --height 256 --width 256 --num-frames 100 --batch-size 16
done

# PhyWorld
python inference.py \
  --ckpt-dir $CKPT/Wan2.1-T2V-1.3B-Diffusers \
  --data-dir $DATA/phyworld/id_ood_data/parabola_eval.hdf5 --dataset phyworld --phyworld-split 00000 \
  --output-dir $OUT/wan/phyworld \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16 --num-workers 16
```

<details>
<summary>CogVideoX-2b commands</summary>

Use the [CogVideoX-2b checkpoint](https://huggingface.co/zai-org/CogVideoX-2b).

```bash
# IntPhys
python cogvideox_inference.py \
  --ckpt-dir $CKPT/CogVideoX-2b \
  --data-dir $DATA/intphys/dev --dataset intphys --meta-csv intphys_dev.csv \
  --output-dir $OUT/cogvideox/intphys \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16

# InfLevel, one run per principle
for p in gravity solidity continuity; do
  python cogvideox_inference.py \
    --ckpt-dir $CKPT/CogVideoX-2b \
    --data-dir $DATA/inflevel_lab --dataset inflevel --meta-csv inflevel_$p.csv \
    --output-dir $OUT/cogvideox/inflevel_$p \
    --reverse_sample --steps 100 --guidance-scale 1 \
    --capture-steps 0 10 20 30 40 50 60 70 80 90 \
    --height 256 --width 256 --num-frames 100 --batch-size 16
done

# PhyWorld
python cogvideox_inference.py \
  --ckpt-dir $CKPT/CogVideoX-2b \
  --data-dir $DATA/phyworld/id_ood_data/parabola_eval.hdf5 --dataset phyworld --phyworld-split 00000 \
  --output-dir $OUT/cogvideox/phyworld \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16 --num-workers 16
```

</details>

<details>
<summary>LTX-Video commands</summary>

Use the [LTX-Video checkpoint](https://huggingface.co/Lightricks/LTX-Video).

```bash
# IntPhys
python ltx_inference.py \
  --ckpt-dir $CKPT/LTX-Video \
  --data-dir $DATA/intphys/dev --dataset intphys --meta-csv intphys_dev.csv \
  --output-dir $OUT/ltx/intphys \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16

# InfLevel, one run per principle
for p in gravity solidity continuity; do
  python ltx_inference.py \
    --ckpt-dir $CKPT/LTX-Video \
    --data-dir $DATA/inflevel_lab --dataset inflevel --meta-csv inflevel_$p.csv \
    --output-dir $OUT/ltx/inflevel_$p \
    --reverse_sample --steps 100 --guidance-scale 1 \
    --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
    --height 256 --width 256 --num-frames 100 --batch-size 16
done

# PhyWorld
python ltx_inference.py \
  --ckpt-dir $CKPT/LTX-Video \
  --data-dir $DATA/phyworld/id_ood_data/parabola_eval.hdf5 --dataset phyworld --phyworld-split 00000 \
  --output-dir $OUT/ltx/phyworld \
  --reverse_sample --steps 100 --guidance-scale 1 \
  --capture-steps 0 10 20 30 40 50 60 70 80 90 99 \
  --height 256 --width 256 --num-frames 100 --batch-size 16 --num-workers 16
```

</details>

<details>
<summary>Compare with V-JEPA 2 or VideoMAE-Large</summary>

[encode_video_encoder.py](encode_video_encoder.py) reads the pixels once. The prompt stays in the metadata. [block_capture.py](models/block_capture.py) records each block's output. The script also saves the encoder's final output as one extra row. For a 24-block encoder, that gives 25 rows.

The script writes directly to `--output-dir`. It uses the folder name `step_0000` so the same probe can load the features. There is no inversion loop here.

```bash
python encode_video_encoder.py --ckpt facebook/vjepa2-vitl-fpc64-256 \
  --data-dir $DATA/intphys/dev --dataset intphys --meta-csv intphys_dev.csv \
  --output-dir $OUT/vjepa2/intphys \
  --num-frames 64 --image-size 256 --input-layout BTCHW
```

For VideoMAE-Large, use `--ckpt MCG-NJU/videomae-large --num-frames 16 --image-size 224`. Match `--input-layout` to your checkpoint. `BTCHW` puts time before color channels. `BCTHW` puts color channels before time.

</details>

### Step 3. Train the probe

Set `RUN` to the folder created in step 2. Replace the example timestamps below. Choose a step you actually saved. For example, `--step 50` reads the files in `step_0050`. To compare steps 10 and 50, train a separate probe for each step.

Match the probe size to the file. These examples assume you saved all blocks.

| Model | `--num-blocks` | `--hidden-dim` |
| --- | ---: | ---: |
| Wan 2.1 T2V 1.3B | 30 | 1536 |
| CogVideoX-2b | 30 | 1920 |
| LTX-Video | 28 | 2048 |
| V-JEPA 2, VideoMAE-Large | 25 | 1024 |

For the video encoders, use `--step 0` and set `--run-dir` to the encoder's `--output-dir`. Both probe scripts log to Weights & Biases by default. Add `--no-wandb` to turn this off.

#### IntPhys and InfLevel

The IntPhys example trains separate probes for O1, O2 and O3. The InfLevel example uses the gravity folder. The five seeds repeat training with different starting weights and data splits.

```bash
# IntPhys: --per-class trains a separate probe for O1, O2 and O3
RUN=$OUT/wan/intphys/2026-04-16_11-53-37    # the timestamped folder written in step 2
python probe_pairwise.py --run-dir $RUN \
  --num-blocks 30 --hidden-dim 1536 \
  --scenario-mode intphys --step 50 --per-class --seeds 0,1,2,3,4

# InfLevel: run once per principle folder, without --per-class
RUN=$OUT/wan/inflevel_gravity/2026-04-21_17-20-33
python probe_pairwise.py --run-dir $RUN \
  --num-blocks 30 --hidden-dim 1536 \
  --scenario-mode inflevel --step 50 --seeds 0,1,2,3,4
```

#### PhyWorld

The regression probe predicts two numbers for each video. `x0` is the initial horizontal position in meters. `v0` is the initial speed in meters per second. Each block has a separate linear predictor for each number.

> **Check the prompt before interpreting the result.** The [default PhyWorld prompt](data_pipeline/phyworld_dataset.py) includes both numbers. Wan reads the prompt during text-to-video inversion, even with `--guidance-scale 1`. A good prediction could come from the text, the video or both. To test the video alone, you would need a comparison run with those numbers removed from the prompt.

```bash
RUN=$OUT/wan/phyworld/2026-04-27_19-45-49
python probe_regress.py --run-dir $RUN \
  --num-blocks 30 --hidden-dim 1536 --step 50
```

### Read the results

Open the CSV for the step you trained on. Each row describes one block or, for a video encoder, the extra final output. With multiple seeds, look in `seed0/`, `seed1/` and the other seed folders under `RUN`.

| File | What to look for |
| --- | --- |
| `probe_pairwise_results_step0050*.csv` | Compare `per_video_acc` and `pair_acc` across blocks. Higher is better. |
| `probe_pairwise_pervideo_step0050*.csv` | Check the prediction and score for a particular video. |
| `probe_pairwise_perpair_step0050*.csv` | Find the pairs a block ranked correctly (1), tied (0.5) or reversed (0). |
| `probe_regress_results_step0050.csv` | Compare position and speed errors separately. Lower MSE and MAE are better. Higher R² is better. |

For example, if the true starting speeds are 2 and 4 m/s and the probe predicts 2 and 3 m/s, the absolute errors are 0 and 1 m/s. The mean absolute error (MAE) is **0.5 m/s**. The mean squared error (MSE) is **0.5 (m/s)²**.

R² compares the predictions with always guessing the mean speed. Guessing 3 m/s twice gives a total squared error of 2. The probe gives a total of 1, so R² is **1 − 1/2 = 0.5**.

A strong probe tells us that a block's features contain information we can read. To ask what happens when we change those features, try the next experiment.

### Step 4. Change one block at a time (optional)

[intervention.py](intervention.py) uses a text-to-video inversion run and a trained classification probe. It starts with scenes labeled plausible.

1. Generate a **baseline** video from the recovered noise and the original prompt.
2. Start from the same recovered noise again. Add random noise to the output of one chosen block each time it runs. Repeat for each block you want to test.
3. Invert each generated video again. At the probe's training step, read the features and score them with the trained classifiers.
4. Compare each score with the baseline score for that scene.

For one token, suppose its features are `[1, 3, 5]`. Their standard deviation is 2. With `--alpha 0.5`, the noise scale is 0.5 × 2 = 1. If the random values are `[1, −0.5, 0.25]`, the new features are `[2, 2.5, 5.25]`.

**Surprise** is the impossible score minus the plausible score, averaged over the probe's blocks. Its sign is the reverse of the ranking score in the earlier example. If baseline surprise is −1.5 and the new surprise is 0.5, the change is **+2.0**. The probe now leans more toward “impossible.”

> **What can change?** The noise hook stays active during both video generation and the second inversion. The score can change because the video changed, because the features used to score it changed, or both. The shift alone cannot tell these effects apart.

#### Run the intervention

For the Figure 5 setup, train one probe across the IntPhys groups at step 50. Use the run folder for your model and omit `--per-class` and `--seeds`. For Wan, after setting `RUN` to your IntPhys folder, use this command.

```bash
python probe_pairwise.py --run-dir "$RUN" \
  --num-blocks 30 --hidden-dim 1536 --scenario-mode intphys --step 50
```

Use the checkpoint saved in that folder. A checkpoint is a file containing the trained weights. For another model, match its dimensions in the table above and train on that model's features. For a different probe checkpoint, set `--step` to the step used during training.

```bash
# Wan 2.1
RUN=$OUT/wan/intphys/2026-04-16_11-53-37    # the timestamped folder written in step 2
python intervention.py --model wan \
  --ckpt-dir $CKPT/Wan2.1-T2V-1.3B-Diffusers --run-dir $RUN \
  --probe-ckpt $RUN/probe_pairwise_step0050_last.ckpt --step 50 --alpha 0.5

# CogVideoX-2b
RUN=$OUT/cogvideox/intphys/2026-04-17_10-02-11
python intervention.py --model cogvideox \
  --ckpt-dir $CKPT/CogVideoX-2b --run-dir $RUN \
  --probe-ckpt $RUN/probe_pairwise_step0050_last.ckpt --step 50 --alpha 0.5

# LTX-Video
RUN=$OUT/ltx/intphys/2026-04-18_09-31-47
python intervention.py --model ltx \
  --ckpt-dir $CKPT/LTX-Video --run-dir $RUN \
  --probe-ckpt $RUN/probe_pairwise_step0050_last.ckpt --step 50 --alpha 0.5
```

For a small first test, add `--blocks 0 1 --num-scenes 1 --output-dir "$RUN/intervention_test"`. Each scene needs one generation and one inversion for the baseline and another generation and inversion for every selected block. Add `--save-videos` to keep `baseline.mp4` and `block_<NN>.mp4`.

By default, results go into `intervention_step0050/` for step 50.

- Each scene's `surprise.json` holds its baseline score and one score per tested block.
- `surprise_per_scene.csv` gives the change for each block in each scene.
- `surprise_per_block.csv` gives the mean change, standard deviation and scene count for each block.

To split a large run across N jobs, use `--shard i --num-shards N` with job numbers from 0 to N − 1. Finished scenes are skipped. Run the command again after all jobs finish to refresh the summary. Use a fresh output folder if you change the seed or block list.

## Find a script

| What you want to understand | Where to look |
| --- | --- |
| How labels are read | [create_intphys_csv.py](create_intphys_csv.py) and [create_inflevel_csv.py](create_inflevel_csv.py) |
| How clips become batches | [data_modules.py](data_pipeline/data_modules.py), [inflevel_dataset.py](data_pipeline/inflevel_dataset.py) and [phyworld_dataset.py](data_pipeline/phyworld_dataset.py) |
| How Wan runs and saves features | [inference.py](inference.py), [wan_pipeline.py](models/wan_pipeline.py) and [wan_inversion.py](models/wan_inversion.py) |
| How Euler and Heun update a latent | [integrators.py](models/integrators.py) |
| How the other diffusion models run | [cogvideox_inference.py](cogvideox_inference.py) and [ltx_inference.py](ltx_inference.py) |
| How an encoder records hidden states | [encode_video_encoder.py](encode_video_encoder.py) and [block_capture.py](models/block_capture.py) |
| How the probes read files and learn | [probe_dataset.py](data_pipeline/probe_dataset.py), [probe_pairwise.py](probe_pairwise.py) and [probe_regress.py](probe_regress.py) |
| How noise changes a block's output | [intervention.py](intervention.py) |
