#Hey Trev. This is your new ai project for the holiday. You are making a simple neural network.
#formula = z = wx + b
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

inputs = [2, 3, 1]

class Neuron:
    def __init__(self, weights, bias, sigmoid):
        self.weights = weights
        self.bias = bias
        self.sigmoid = sigmoid

    def forward(self, inputs):
        total_1 = 0
        for index, input in enumerate(inputs):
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
neuron4 = Neuron([0.2, 0.7, 0.8], 0.6, outputs, sigmoid)
neuron5 = Neuron([0.9, 0.10, 0.3], 0.5, outputs, sigmoid)
layer2 = Layer([neuron4, neuron5])
f_outputs = layer2.forward()
print(f_outputs)

class Network:
    def __init__(self, layers):
        self.layers = layers
    def forward(self):
        outputs = self.layers[0].forward()
        for layer in self.layers[1]:
            current_outputs = layer.forward()
        return current_outputs


        