# Calibration Lab: Fixing an Overconfident CNN with Temperature Scaling

I trained a 2.4M-parameter CNN on CIFAR-10 in PyTorch, found it was badly
overconfident (ECE 19.4%), and reduced its calibration error to 1.0% with
temperature scaling, with accuracy unchanged (73.8%).

## Why calibration matters

A model is **calibrated** when its confidence matches how often it is right:
of all predictions made with 80% confidence, about 80% should be correct.
Modern neural networks are often accurate but **overconfident**. In high-stakes
settings such as medical diagnosis, a confident wrong answer is more dangerous
than an uncertain one, because people are more likely to trust it.

## What I did

- **Data:** CIFAR-10 (60,000 32×32 colour images, 10 classes). The 50,000
  training images were split into 45,000 train / 5,000 validation with a fixed
  seed for reproducibility. The 10,000 test images were held out until the end.
- **Model:** a CNN with two convolutional blocks (3→64→64 channels, max pool;
  64→128→128 channels, max pool; ReLU activations), followed by fully connected
  layers 8192→256→10. 2,360,138 parameters.
- **Training:** cross-entropy loss, batch size 64, 15 epochs on a Colab GPU.
  I first tried SGD, but validation accuracy was unstable, so I switched to
  Adam (learning rate 0.001).
- **Measuring calibration:** Expected Calibration Error (ECE). Predictions are
  grouped into 10 equal-width confidence bins; for each bin I take
  |accuracy − average confidence|, weight it by the fraction of all predictions
  in that bin, and sum over bins. I also plotted reliability diagrams.
- **Fixing it:** temperature scaling, which divides the logits by a single
  number T before the softmax. I chose T by grid search (0.5 to 5.0, step 0.05),
  keeping the value with the lowest cross-entropy on the **validation** set.
  The test set was never used for this, so the test results remain an honest
  estimate. Best T = 4.10.

## Results (test set, 10,000 images)

|                | Accuracy | Avg. confidence | ECE   |
|----------------|----------|-----------------|-------|
| Before (T = 1) | 73.8%    | 93.3%           | 19.4% |
| After (T = 4.10) | 73.8%  | 72.9%           | 1.0%  |

Accuracy cannot change: dividing every logit by the same positive T never
changes which class has the highest score. It only changes how confident the
model is.

## Reliability diagrams

![Reliability diagram after temperature scaling](reliability_diagrams.png)
Before scaling, the bars sit well below the diagonal: the model is more
confident than it is accurate. After scaling, they sit close to the diagonal,
with a few slightly above it (mildly underconfident).

## What I learned and limitations

- **Overfitting drives overconfidence.** Training loss approached zero while
  validation accuracy plateaued around 74%, so the model became extremely sure
  of itself and carried that certainty to test images it got wrong. The large
  T (4.10) reflects how overconfident it was.
- **One T for all classes**: temperature scaling cannot fix miscalibration that
  differs between classes.
- **Slight underconfidence** remains after scaling.
- **Single training run with one seed**; ECE also depends on the number of bins.
- Temperature scaling improves calibration, **not accuracy**.

## How to run

Open `day6.ipynb` in Google Colab, select a GPU runtime
(Runtime → Change runtime type → T4 GPU), and run all cells in order.
The notebook caches CIFAR-10 in Google Drive; change `DATA_DIR` if running
elsewhere.
