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
        self.last_z = None
        self.last_output = None
        self.sigmoid = sigmoid

    def forward(self, inputs):
        total_1 = 0
        for index, input in enumerate(inputs):
          total_1 += input * self.weights[index] 
        z = total_1 + self.bias
        self.last_z = z
        self.last_output = self.sigmoid(z)
        return self.last_output

neuron1 = Neuron([0.5, 0.2, 0.8], 0.4, sigmoid)
neuron2 = Neuron([0.3, 0.7, 0.1], 0.2, sigmoid)
neuron3 = Neuron([0.9, 0.4, 0.6], 0.1, sigmoid)
class Layer:
    def __init__(self, neurons):
        self.neurons = neurons
    def forward(self, inputs):
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron.forward(inputs))
        return outputs

layer1 = Layer([neuron1, neuron2, neuron3])
neuron4 = Neuron([0.2, 0.7, 0.8], 0.6, sigmoid)
neuron5 = Neuron([0.9, 0.10, 0.3], 0.5, sigmoid)
layer2 = Layer([neuron4, neuron5])


class Network:
    def __init__(self, layers):
        self.layers = layers
    def forward(self, inputs):
      outputs = inputs
      for layer in self.layers:
        outputs = layer.forward(outputs)
      return outputs

network = Network([layer1, layer2])
prediction = network.forward(inputs)
print(prediction)

def mse(target, prediction):
    total_error = 0
    for tar , pred in zip(target, prediction):
        total_error += (tar - pred) ** 2
    return total_error / len(target)
       
target = [1, 0]
error = mse(target, prediction)
print(error)
