#Hey Trev. This is your new ai project for the holiday. You are making a simple neural network.
#formula = z = wx + b
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

inputs = [2, 3, 1]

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

neuron1 = Neuron([0.5, 0.2, 0.8], 0.4, inputs, sigmoid)

neuron2 = Neuron([0.3, 0.7, 0.1], 0.2, inputs, sigmoid)

neuron3 = Neuron([0.9, 0.4, 0.6], 0.1, inputs, sigmoid)
class Layer:
    def __init__(self, neurons):
        self.neurons = neurons
    def forward(self):
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron.forward())
        return outputs

layer1 = Layer([neuron1, neuron2, neuron3])
outputs = layer1.forward()
print(outputs)