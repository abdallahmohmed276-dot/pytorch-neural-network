# A Small Neural Network in PyTorch

The task: look at an 8x8 image of a handwritten digit and say which digit it is, out of ten
classes. This is the first project in this series that does not write the model by hand: PyTorch
keeps track of every operation so it can compute the gradients automatically, which is why a
network with two hidden layers is a few lines instead of a page of calculus.

## The model

```
64 inputs -> Linear(64, 64) -> ReLU -> Dropout(0.2)
          -> Linear(64, 32) -> ReLU
          -> Linear(32, 10)
```

6570 learnable parameters, trained with Adam at a learning rate of 1e-3, batch size 64, for 60
epochs, on the cross-entropy loss. Each hidden layer is a linear map followed by ReLU, which is
what lets the network learn curves instead of only straight lines. Dropout switches off a random
20% of the neurons during training so the network cannot rely on any single one of them.

## The data

The 8x8 handwritten digits dataset from scikit-learn: 1,797 images of 64 pixels each, ten classes,
split 75% training and 25% test with a fixed seed. Pixels are 0-16, so they are divided by 16 to
bring them into 0-1, which makes the optimiser's job easier.

## Results

| | accuracy |
|---|---|
| train | 0.9896 |
| test | 0.9711 |

Per-class precision and recall are printed for all ten digits. The confusion matrix shows where the
errors are: the largest single group is 8s predicted as 1s.

![Confusion matrix on the test set](figures/02_confusion_matrix.png)

A fair note on what this number means: this dataset is easy, and a plain linear classifier reaches
the same 0.9711 on it. The value of the project is the training loop, the model definition and the
evaluation, not a state-of-the-art score. On a harder dataset the same code would separate from a
linear model; here it does not.

## Training

![Training loss and accuracy per epoch](figures/01_training_curves.png)

Left: cross-entropy loss falling over the 60 epochs. Right: train and test accuracy per epoch. The
two curves stay close together, which is what a model that is not overfitting looks like.

## Files

```
pytorch_neural_network.py   the whole project, one file
requirements.txt            numpy, scikit-learn, matplotlib and torch
figures/                    the two figures above
```

## How to run

```
pip install -r requirements.txt
python pytorch_neural_network.py
```

If PyTorch is missing the script stops immediately with a message telling you to run
`pip install torch`, rather than failing with a traceback. It uses a GPU automatically when one is
available and the CPU otherwise, and it writes both figures into `figures/`. The seed is fixed, so
the numbers reproduce.
