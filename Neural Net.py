#Hey Trev. This is your new ai project for the holiday. You are making a simple neural network.
#formula = y = wx + b
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))


class Neuron:
    def __init__(self, weights, bias, inputs, sigmoid):
        self.weights = weights
        self.bias = bias
        self.inputs = inputs 
        self.sigmoid = sigmoid

    def forward(self):
        z = 0
        total_1 = 0
        for index, input in enumerate(self.inputs):
          total_1 += input * self.weights[index] 
        z = total_1 + self.bias
        return self.sigmoid(z)