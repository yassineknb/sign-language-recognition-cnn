# ASL alphabet recognition

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassineknb/sign-language-recognition-cnn/blob/main/notebooks/Alphabet_ASL_Colab.ipynb)
[Interactive notebook](notebooks/Alphabet_ASL_Colab.ipynb) · [Webcam setup](#run-the-webcam-app) · [Per-letter results](resultats_AZ.csv)

Recognize **A–Z hand poses** from a webcam using two convolutional neural networks and 21 hand landmarks. The app compares the image with reference poses, waits for a stable prediction and shows `?` when the evidence is ambiguous. You can correct any letter by pressing its key.

![Hand landmarks for A, C, R, U and V from the reference collection](docs/landmarks.png)

*The crossed fingers in R and the spacing between the fingertips in U and V illustrate why the app considers hand geometry alongside image scores.*

## Try it in Colab

Open the [French-language tutorial](https://colab.research.google.com/github/yassineknb/sign-language-recognition-cnn/blob/main/notebooks/Alphabet_ASL_Colab.ipynb) and choose **Runtime → Run all**. It includes compressed copies of 3,302 photos, both networks, precomputed landmarks and training history. No separate dataset upload, Drive mount or webcam is required.

Choose a letter in the single-image prediction cell to compare its image with all 26 scores. Set `POURSUIVRE = True` to continue training a copy of the RGB network. The default run uses stored weights. The notebook evaluates individual frames and the desktop app adds temporal smoothing.

## Run the webcam app

Use Python 3.11 and a webcam. The trained inference models are included.

```bash
git clone https://github.com/yassineknb/sign-language-recognition-cnn.git
cd sign-language-recognition-cnn
```

**Windows:** double-click `LANCER_WINDOWS.bat` to create a local virtual environment, install dependencies and start the app. Alternatively, run these commands from the project directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe alphabet.py
```

**Linux or macOS:** use a Python 3.11 environment with compatible TensorFlow and MediaPipe wheels.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python alphabet.py
```

Place one hand inside the square on the right, keep your fingertips visible and hold the pose for about a second. Use `python alphabet.py --camera 1` to select a second camera. If the camera is busy, close other video apps first.

| Control or message | Meaning |
|---|---|
| **A–Z** | Hold the intended pose and press its letter to save a local correction. This includes **Q**. |
| **Esc** | Close the webcam and exit. |
| **Aucune main** / **Recentrer** | No hand detected, or the hand needs to move inside the square. |
| **Analyse…** / **?** | The app is collecting observations or the leading choices are too close. |

Inference runs locally. Corrections store six geometric descriptions per letter in `models/profil_az.npz`. Pressing the same key again replaces that correction. To reset the profile, close the app and rename the file. The three displayed scores rank candidates and are not calibrated probabilities.

## How a frame becomes a letter

1. **Find the hand.** MediaPipe checks the frame and retries a padded crop and its horizontal reflection if necessary. Losing the hand clears the previous prediction.
2. **Classify the image.** A 64 × 64 RGB CNN scores 26 letters and three auxiliary classes (`del`, `nothing`, `space`). A second CNN scores A–Z using 40 × 40 normalized brightness and red–blue contrast channels.
3. **Compare the pose.** The app normalizes landmarks relative to the wrist and palm size, then compares finger positions and pairwise distances with 12 references per letter.
4. **Stabilize the result.** The app combines the two CNN outputs with the pose match. A letter needs at least four consistent observations within a six-frame window.

See [alphabet.py](alphabet.py) for the decision rules, [webcam_app.py](webcam_app.py) for detection and [poses.py](poses.py) for geometry.

## Evaluation

The collection contains **3,049 letter photos**, 127 deletion gestures and 126 space gestures. The RGB training pipeline also generated empty backgrounds because the collection contained no `nothing` images.

| Desktop evaluation, one image at a time | Correct | Incorrect | No decision | Correct / total |
|---|---:|---:|---:|---:|
| Original letter photos | 537 | 0 | 0 | 100.0% |
| Same photos with simulated changes | 485 | 5 | 47 | 90.3% |

The perturbations varied lighting, background, scale, rotation and position. The five errors involved M/N, U/R, U/K and W/K. Refusals count against the reported rate. See the [per-letter breakdown](resultats_AZ.csv).

In a separate [RGB adaptation experiment](evaluation_rgb.json) that included `del` and `space`, correct predictions on 581 perturbed images increased from **212 to 431**. The Colab notebook recomputes results with compressed images and quantized weights, so its counts can differ slightly.

**Scope and limitations.** These are development measurements on frames from the same capture sessions used for training. The original RGB checkpoint may also have seen overlapping examples. Performance on new signers and live backgrounds has not been independently measured. J and Z are represented by fixed poses, so the system cannot verify their motion. It recognizes isolated alphabet poses and does not translate continuous signing.

## Collect data and train

Run these commands in the activated environment. The webcam app itself does not save photos. The separate collection tool does.

```bash
python collecte.py
```

Select a letter with **A–Z**, toggle recording with **Space** and quit with **Esc**. The number keys **0**, **1** and **2** select `nothing`, `del` and `space`. Images are saved as 64 × 64 PNGs under `data_perso3/<class>/`. Keep new recording sessions separate for independent testing.

For local training, create a ZIP with class folders such as `A/A_0000.png`. The standalone notebook already contains its own compressed data. Back up the bundled weights and reports before retraining because the scripts overwrite their outputs.

| Command | Purpose |
|---|---|
| `python entrainer.py data_perso3.zip` | Train the two-channel network with at least 20 photos for each letter. |
| `python adapter_rgb.py data_perso3.zip` | Adapt the RGB classifier on A–Z, `del` and `space`. Requires the original checkpoint below. |
| `python tester.py data_perso3.zip` | Replay samples through the earlier two-channel webcam pipeline. |
| `python -m unittest discover -s tests -v` | Check model loading, hand detection, smoothing and profile storage without opening the camera. |

For RGB retraining only, download [the upstream checkpoint](https://github.com/evanescencee/cnn-langue-des-signes/blob/98e3209357362f102744ae8dc88f07b67cb8a298/models/modele_final_perso3.keras) to `models/modele_final_perso3.keras`. The bundled adapted model is sufficient for inference.

## Data and credits

The [standalone notebook](notebooks/Alphabet_ASL_Colab.ipynb) contains recoverable photos from the personal collection. New capture folders, raw ZIP archives and local calibration profiles are ignored by Git.

- [evanescencee/cnn-langue-des-signes](https://github.com/evanescencee/cnn-langue-des-signes/tree/98e3209357362f102744ae8dc88f07b67cb8a298) supplied the starting RGB checkpoint and class ordering.
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) supplies the hand landmark model.
- The [TensorFlow Fashion MNIST tutorial](https://colab.research.google.com/drive/1nPxxNXqhDCWoErpE4Du0TsAPEPoqDXMx) inspired the notebook’s teaching sequence.
