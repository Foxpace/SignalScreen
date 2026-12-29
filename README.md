<p align="center">
  <img src="docs/images/readme/icon.svg" width="132" alt="SignalScreen icon">
</p>

<h1 align="center">SignalScreen</h1>

<p align="center">
  See which parts of a one-dimensional signal influence a TensorFlow prediction.
</p>

<p align="center">
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white">
  <img alt="TensorFlow 2.x" src="https://img.shields.io/badge/TensorFlow-2.x-DB6700?logo=tensorflow&amp;logoColor=white">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-228363"></a>
</p>

## The idea

A classifier gives a score for a whole recording. Which stretch of the signal mattered for that score? Choose a class and compare three views of the same input in the [example notebook](example.ipynb).

| Method | What to look for |
| --- | --- |
| [Occlusion sensitivity](https://arxiv.org/abs/1311.2901) | Where does the score change when you replace a window of samples with zeros? |
| [Saliency maps](https://arxiv.org/abs/1312.6034) | Which input samples have the strongest local gradients? |
| [Grad-CAM](https://arxiv.org/abs/1610.02391) | Which regions stand out in the class-weighted convolutional features? |

## Installation

Copy [signal_screen.py](signal_screen.py) and [signal_screen_tools.py](signal_screen_tools.py) into your project. Keep the two files together so Python can import both modules.

**Tested for configuration:**
* Tensorflow 2.3.2
* Python 3.6.7

**Required libraries:**
* [Tensorflow 2.x.x](https://www.tensorflow.org/install)
* [NumPy](https://numpy.org/install/)
* [Matplotlib](https://matplotlib.org/users/installing.html)
* [SciPy](https://www.scipy.org/)
* [tqdm](https://github.com/tqdm/tqdm) - optional

## Usage
### Occlusion sensitivity
```python
import signal_screen
import signal_screen_tools
import matplotlib.pyplot as plt
import numpy as np

# preprocess your data
# create your model

number_of_classes = 5

# set up chart by yourself
fig, axs = plt.subplots(nrows=number_of_classes, ncols=1)
fig.suptitle("Occlusion sensitivity")
fig.tight_layout()
fig.set_size_inches(10, 10)
axs = axs.ravel()

# iterate through your data, which you want to visualise
for c, row, ax, title in zip(range(number_of_classes), examples_to_visualise, axs, titles):
    # pass model and input for the model - multiple inputs could be done by 
    # e.g. np.expand_dims(X_test[5:10, :], axis=(2))
    sensitivity, _ = signal_screen.calculate_occlusion_sensitivity(model=model, # your model
                                                                   # input of the model
                                                                   data=np.expand_dims(X_test[row, :], axis=(0, 2)), 
                                                                   c=c,  # index of class to visualise
                                                                   number_of_zeros=[15])  # length of window 

    # create gradient plot - inner tool for gradient chart
    signal_screen_tools.plot_with_gradient(ax=ax, y=X_test[row, :].ravel(), gradient=sensitivity[0], title=title)

plt.show()
```

![Occlusion sensitivity across the input signal](images/occlusion_sensitivity.png)

### Saliency maps

```python
# the same imports and preprocessing
number_of_classes = 5

# set up chart by yourself
fig, axs = plt.subplots(nrows=number_of_classes, ncols=1)
fig.suptitle("Saliency maps")
fig.tight_layout()
fig.set_size_inches(10, 10)
axs = axs.ravel()

# iterate through your data, which you want to visualise
for c, row, ax, title in zip(range(number_of_classes), examples_to_visualise, axs, titles):
    # pass model and input for the model - multiple inputs could be done by 
    # e.g. np.expand_dims(X_test[5:10, :], axis=(2))
    saliency_map = signal_screen.calculate_saliency_map(model=model, # your model
                                                        # input of the model
                                                        data=np.expand_dims(X_test[row, :], axis=0),
                                                        c=c)  # index of class to visualise
    # create gradient plot - inner tool for gradient chart
    signal_screen_tools.plot_with_gradient(ax=ax, y=X_test[row, :].ravel(), gradient=saliency_map, title=title)

plt.show()
```

![Saliency map over the input signal](images/saliency_map.png)

### Grad-CAM
```python
# the same imports and preprocessing
number_of_classes = 5

# set up chart by yourself
fig, axs = plt.subplots(nrows=number_of_classes, ncols=1)
fig.suptitle("Grad-CAM")
fig.tight_layout()
fig.set_size_inches(10, 10)
axs = axs.ravel()

# iterate through your data, which you want to visualise
for c, row, ax, title in zip(range(number_of_classes), examples_to_visualise, axs, titles):
    # pass model and input for the model - multiple inputs could be done by 
    # e.g. np.expand_dims(X_test[5:10, :], axis=(2))
    grad_cam = signal_screen.calculate_grad_cam(model=model,
                                                # in case of one input, expand dims is required with axis 0
                                                data=X_test[row:row+5, :], 
                                                c=c) # index of class to visualise
                                                
    grad_cam = np.average(grad_cam, axis=0)  # averaging outputs of grad-cam
    
    # create gradient plot - inner tool for gradient chart
    signal_screen_tools.plot_with_gradient(ax=ax, y=X_test[row, :].ravel(), gradient=grad_cam, title=title)

plt.show()
```

![Grad-CAM over the input signal](images/grad_cam.png)



## References:
* [Occlusion sensitivity - "Visualizing and Understanding Convolutional Networks" by Matthew D Zeiler, Rob Fergus](https://arxiv.org/abs/1311.2901)
* [Saliency maps - "Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps" by Karen Simonyan, Andrea Vedaldi, Andrew Zisserman](https://arxiv.org/abs/1312.6034)
* [Grad-CAM - "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization" by Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, Dhruv Batra](https://arxiv.org/abs/1610.02391)

## Other useful libraries for images and other models:
* [SHAP](https://github.com/slundberg/shap) - A game theoretic approach to explain the output of any machine learning model
* [tf-explain](https://github.com/sicara/tf-explain) - Interpretability Methods for tf.keras models with Tensorflow 2.x
* [tf-keras-vis](https://github.com/keisen/tf-keras-vis) - Neural network visualization toolkit for tf.keras
