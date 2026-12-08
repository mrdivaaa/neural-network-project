import numpy as np

inputs = np.array([2, 3, 1])

class neuron:
    def __init__(self, weights, bias):
        self.weights = np.array(weights)
        self.bias = bias
        self.last_inputs = None
        self.last_z = None
        self.last_output = None
    def forward(self, inputs):
       self.last_inputs = np.array(inputs)
       z = np.dot(self.weights, self.last_inputs) + self.bias
       self.last_z = z
       self.last_output = 1 / (1 + np.exp(-z))
       return self.last_output
    def backwards(self, delta):
        gradients = delta * self.last_inputs
        bias_gradients = delta
        self.last_delta = delta
        return gradients, bias_gradients
    def update_weights(self, gradients, learning_rate):
        self.weights -= learning_rate * gradients
        return self.weights
    def update_bias(self, bias_gradients, learning_rate):
        self.bias -= learning_rate * bias_gradients
        return self.bias


class Layer:
    def __init__(self, weights, biases):
        self.weights = np.array(weights)
        self.biases = np.array(biases)
        self.last_inputs = None
        self.last_z = None
        self.last_outputs = None
    def forward(self, inputs):
        self.last_inputs = np.array(inputs)
        self.last_z = np.dot(self.weights, self.last_inputs) + self.biases
        self.last_outputs = 1 / (1 + np.exp(-self.last_z))
        return self.last_outputs
    def backward(self, dl_da):
        sigmoid_derivative = self.last_outputs * (1 - self.last_outputs)
        delta = dl_da * sigmoid_derivative
        weight_gradients = np.outer(delta, self.last_inputs)
        bias_gradients = delta
        self.last_delta = delta
        return weight_gradients, bias_gradients, delta
    def update_weights(self, gradients, learning_rate):
        self.weights -= learning_rate * gradients
        return self.weights
    def update_bias(self, bias_gradients, learning_rate):
        self.biases -= learning_rate * bias_gradients
        return self.bias
    
        

