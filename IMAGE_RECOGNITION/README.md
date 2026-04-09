#This is a 4 layer NN with 2 hidden layers which takes MNIST supplied handwritten numbers  
# (28 x 28 pixels) and trains the model to identify handwrittend numbers.
#This was built compatible for use on RTX-3050
#Also built and tested on RTX-3090 CUDA 12.2 Driver 535.288.01
## Requirements

- NVIDIA GPU (≥4GB VRAM)
- NVIDIA driver ≥ 535.288
- CUDA 12.x (tested with 12.2)
- TensorFlow ≥ 2.14.0 with GPU support
#Using Conda install the following:
conda create -n <your_environment>
conda activate <your_environment>
conda install tensorflow=2.15.0=cuda120py311h5cbd639_2 -c conda-forge

#For plotting install:
pip install matplotlib

#The training data is provided in project but can be downloaded at:
https://www.kaggle.com/datasets/hojjatk/mnist-dataset

#Running the model
CUDA_VISIBLE_DEVICE=0 python 4_layer.py
#Several Models are available feel free to play around with them
-4_layer.py = standard 4 layer NN 97.29% accuracy
-4_layer_dropouts.py = standard 4 layer NN with Dropouts added %97.59 accuracy
-4_layer_dropouts_cnn = standard 4 layer NN with Convolutional Neural Network with Dropouts 99.17% accuracy

#Helpful Tip:
#Make sure the package of Tensorflow you install matches your CudaToolkit version.  You may need to install a different version than
#what is listed above to be compatible with your machine.  If so, use the following to find a version that is compatible:

#Find your version of CudaToolkit
nvidia-smi

#Find compatible Tensorflow on conda-forge
conda search tensorflow -c conda-forge

#Alternatively you may be able to update your CudaToolkit within your environment:
conda search cudatoolkit -c conda-forge

#Make sure your conda environment is in your PATH so that your machine can find everything.
