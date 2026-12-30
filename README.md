<div align="center">

# SignVoice AI

**Sign language in, voice out.** A camera watches the hands, names the sign and says it aloud. It knows 250 American Sign Language signs and runs on a laptop CPU.

<img src="docs/demo.gif" width="420" alt="People signing hello and mom, with the recognised word shown on screen">

[Watch the demo with sound](https://github.com/shafaymirza/SignVoiceAI/releases/download/v1.0/SignVoiceAI_demo.mp4)

<sub>An edited demo built by <code>tools/make_reel.py</code> from clips of people the model never saw in training. Separate clips are joined, and I picked clips the app gets right. The words, percentages and hand outlines come from the same recogniser as the app.</sub>

</div>

## Try it

```bash
git clone https://github.com/shafaymirza/SignVoiceAI
cd SignVoiceAI
pip install -e .

signvoice run samples/test_signs.mp4 --show --speak   # live window with speech, press q to stop
signvoice run 0 --speak                               # your webcam
signvoice run myvideo.mp4                             # writes annotated.mp4 and signs.csv to runs/myvideo
signvoice words                                       # the 250 signs it knows
```

Python 3.10 or newer, no GPU. The model weights are in the repo. Built and tested on Windows 11 with Python 3.12.

For the webcam, sit so your head, shoulders and hands are in view, and make one sign at a time.

## Results

PopSign's own split is used: 31 people for training, 8 for validation, 8 for testing. **Nobody appears in two groups**, so every number below is about people the model has never seen.

| Test | Score |
|---|---|
| Model, 33,572 test clips, right sign first | **94.0%** |
| Model, right sign in its top 5 | 99.2% |
| Full app, 200 random raw videos: exactly the right word and nothing else | **88.0%** |
| Full app, wrong word spoken | 6.5% |
| Full app, stayed silent | 5.5% |
| Full app, the same 200 videos played back to back: signs found | **87.5%** |
| Extra wrong words in that stream, per sign | 6.0% |

The app scores lower than the model because it has to do more: find the start and end of each sign in raw video, choose from all 250 signs, and stay silent when unsure. The model test uses clips already cut to the sign.

It is not equally good for everyone. Across the 8 test people the model ranges from 87.7% to 97.2%.

## How it works

| Step | What happens |
|---|---|
| 1. Track | MediaPipe Holistic finds 144 points per frame: both hands, lips, eyes, eyebrows, shoulders and arms |
| 2. Normalise | Points are measured from the shoulders and scaled by shoulder width. Left-handed signing is mirrored |
| 3. Classify | SignNet, 2.4M parameters, reads the movement: temporal convolutions plus light attention. About 7 ms per reading on a Ryzen 5 laptop |
| 4. Split | A sign ends when the hand leaves the picture, or when the model was sure and the next movement begins |
| 5. Speak | The word is shown, saved to `signs.csv` and spoken by the system voice. Below 50% confidence it says nothing |

## Three things that mattered

- **Video shape.** Points are stored as fractions of the frame. Training phones filmed almost all in 3:4 but five of the eight test signers are in 9:16, so the same body looks a third thinner. I read the real shape from the raw files and corrected it for each person.
- **A "no sign" answer.** 7% of every training batch is the end of one sign glued to the start of another, or a frozen hand, labelled "no sign". The app also uses it to notice that one sign has ended and another has begun.
- **Hands that never leave the picture.** My first version only split signs when the hand dropped out of view, and it found just 68% of signs in continuous video on my development clips. Using the model's own confidence to split raised that to about 86%.

## I retrained it, and kept the original

I tried to beat this model with three more: one the same size, two about twice as big, all trained on signs with bits of the neighbouring sign attached and on hands only starting to move.

| | Original | Original + retrained, averaged |
|---|---|---|
| 33,572 test clips | 94.0% | **94.6%** |
| Full app, 200 raw test videos | **88.0%** | 85.0% |
| Full app, 256 raw development videos | **85.5%** | 84.4% |

It looked better on neat clips but not in the real app, so the original stays. The retrained small model alone was worse on the raw development videos (80.1%). The app gaps are small enough to be partly chance, but none favour the new model. My validation clips had the frames without a hand removed, which real video does not, so they were a poor guide to the app. The averaged row for the 200 videos also used a splitting rule tuned on those clips. The next real gain probably needs training on raw, uncut video. Scores and logs are in `docs/retraining/`, the script in `kaggle/train_v2/`.

## Limits

- **It recognises single signs. It does not translate ASL.** ASL has its own grammar, facial expressions and use of space, and the dataset authors say this data is not suited to continuous signing or translation.
- 250 signs only, mostly everyday words from a children's vocabulary list, in one variant each and mostly one-handed. A sign it does not know may be called something else.
- Similar signs get confused, such as "awake" and "wake".
- Trained on phone selfie videos. I have not measured accuracy on webcam footage.
- Do not rely on it for medical, legal or emergency communication.

## Train it yourself

```bash
bash kaggle/train/build.sh             # joins model.py and train_body.py into one Kaggle script
kaggle kernels push -p kaggle/train    # change the username in kernel-metadata.json first
python tools/eval_app.py clips.csv VIDEO_FOLDER
python tools/tune_split.py val_clips.npz       # splitting rules on validation clips from train_v2
pip install -e .[dev] && pytest
```

90 epochs took about 80 minutes on a Kaggle T4. The epoch is chosen on the validation people only. `docs/` has the training log and full scores.

I set the app's splitting rules on 256 other clips from the same 8 test people, not on the 200 scored videos. The people overlap, the videos do not. The aspect ratio of 3 validation people was assumed, not checked.

## Credits

- **Data, sample video and demo footage:** [PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/) by Thad Starner and colleagues, Georgia Institute of Technology and the Deaf Professional Arts Network, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Clips are cropped, resized and joined, and the demo has overlays added. The signers are not connected with this project and do not endorse it.
- **Landmarks for training:** [PopSign ASL Landmarks](https://www.kaggle.com/datasets/tait3r/popsign-asl-landmarks) by tait3r, CC BY 4.0. Raw test videos from the [Kaggle mirror](https://www.kaggle.com/datasets/mrgeislinger/popsign-asl-v1-0-game-test) by mrgeislinger.
- **Tracking:** [MediaPipe Holistic](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) by Google, Apache 2.0. `src/signvoice/weights/holistic_landmarker.task` is Google's file.
- **Model idea:** the convolution plus attention layout popularised by the winning entry in Kaggle's Google Isolated Sign Language Recognition competition. The code here is my own PyTorch version.

Code: MIT. Built by [Shafay Mirza](https://github.com/shafaymirza).
