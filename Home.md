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

# Terms

* Nth-order Tensor - How many dimensions the matrix has
* Tensors - not the data themselves but define it's shape for the pending computations
* Computation Graph - 
* Construction Phase -
* Execution Phase - 
* Constant - 
* Variable - 
* Ops (operations) - Constructed during the Construction Phase
* Session - ```with tf.Session():``` In this block we can eval the operations


# Session Example
     import tensorflow as tf
     with tf.Session():
        # Create a Constant op that produces a 1x2 matrix.  The op is
        # added as a node to the default graph.
        #
        # The value returned by the constructor represents the output
        # of the Constant op.
        matrix1 = tf.constant([[4., 4.]])
        # Create another Constant that produces a 2x1 matrix.
        matrix2 = tf.constant([[2.],[2.]])
        # Create a Matmul op that takes 'matrix1' and 'matrix2' as inputs.
        # The returned value, 'product', represents the result of the matrix
        # multiplication.
        product = tf.matmul(matrix1, matrix2)
        result = product.eval() # Can only be done in a Session
        print result


# Computational Graph

The graph is build up from the operations in the construction phase. Not until we eval the result in the execution phase is the graph evaluated and the results generated. This allows the engine to split up the computational tasks in efficient ways as it sees fit.

