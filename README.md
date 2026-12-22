# Audio Keyword Spotting with a Small-Footprint Network

Mini-project for the *Deep Learning and Signal Processing* course, by Quentin Rapaille and Bastien Jacques.

**How many parameters does it take to reliably recognize short words ("yes", "stop", "left"...) in one-second audio clips?**

To answer this, we compare a classical baseline, a reference CNN, and a depthwise separable CNN (DS-CNN) built in several sizes.

> **Status:** project just starting, no results yet.

## Data

We use [Google Speech Commands v2](https://huggingface.co/datasets/google/speech_commands), a public dataset of about 105,000 clips with official speaker-independent splits.

We follow the standard 12-class task so that our results can be compared with published ones:

- **10 words:** `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`
- **`silence`**: no speech
- **`unknown`**: any other word in the dataset

## Methods

| Model | Input | Role |
| --- | --- | --- |
| SVM or DTW | MFCC | Classical baseline |
| CNN | Log-mel spectrogram | Reference network |
| DS-CNN, several sizes | Log-mel spectrogram | Study of model efficiency |

## Evaluation

- Accuracy on the official test split
- Confusion matrix over the 12 classes
- Trade-off between accuracy and number of parameters
- Analysis of failure cases

## Results

To be completed.

| Model | Parameters | Test accuracy |
| --- | --- | --- |
| MFCC + SVM or DTW | – | – |
| CNN | – | – |
| DS-CNN | – | – |

## Roadmap

- [ ] Data preparation (12 classes, official splits)
- [ ] Classical baseline
- [ ] Reference CNN
- [ ] DS-CNN in several sizes
- [ ] Model comparison and error analysis
- [ ] *Time permitting:* adding a new word from a few examples (few-shot)

## References

- P. Warden, [*Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*](https://arxiv.org/abs/1804.03209), 2018.
- Y. Zhang, N. Suda, L. Lai and V. Chandra, [*Hello Edge: Keyword Spotting on Microcontrollers*](https://arxiv.org/abs/1711.07128), 2017.
