# Preface 

Got TensorFlow running on Docker with:

    $ docker run -it -p 8888:8888 gcr.io/tensorflow/tensorflow

#Let's follow the Tutorial

* [1_hello_tensorflow.ipynb](http://localhost:8888/notebooks/1_hello_tensorflow.ipynb)

* Tensors are multidimensional arrays, as described here:

    TensorFlow is a general-purpose system for graph-based computation. A typical use is machine learning. In this notebook, we'll introduce the basic concepts of TensorFlow using some simple examples.

    TensorFlow gets its name from [tensors](https://en.wikipedia.org/wiki/Tensor), which are arrays of arbitrary dimensionality. A vector is a 1-d array and is known as a 1st-order tensor. A matrix is a 2-d array and a 2nd order tensor. The "flow" part of the name refers to computation flowing through a graph. Training and inference in a neural network, for example, involves the propagation of matrix computations through many nodes in a     computational graph.

    When you think of doing things in TensorFlow, you might want to think of creating tensors (like matrices), adding operations (that output other tensors), and then executing the computation (running the computational graph). In particular, it's important to realize that when you add an operation on tensors, it doesn't execute immediately. Rather, TensorFlow waits for you to define all the operations you want to perform. Then, TensorFlow optimizes the computation graph, deciding how to execute the computation, before generating the data. Because of this, a tensor in TensorFlow isn't so much holding the data as a placeholder for holding the data, waiting for the data to arrive when a computation is executed.

* [get_started/basic_usage.html](https://www.tensorflow.org/versions/r0.10/get_started/basic_usage.html)

* Nth-order Tensor - How many dimensions the matrix has
* Tensors - not the data themselves but define it's shape for the pending computations
* Computation Graph - 
* Construction Phase -
* Execution Phase - 
* Constant - 
* Variable - 
* Session - ```with tf.Session():``` In this block we can eval the operations

* Ops (operations) - Constructed during the Construction Phase