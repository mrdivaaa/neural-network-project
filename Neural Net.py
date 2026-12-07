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
        self.last_inputs = inputs
        total_1 = 0
        for index, input in enumerate(inputs):
          total_1 += input * self.weights[index] 
        z = total_1 + self.bias
        self.last_z = z
        self.last_output = self.sigmoid(z)
        return self.last_output

    def backward(self, delta):
        gradient = []
        bias_gradient = delta
        for input in self.last_inputs:
            dl_dw = delta * input
            gradient.append(dl_dw)
        self.last_delta = delta
        return gradient, bias_gradient

    def update_weights(self, gradients, learning_rate):
        for index, gradient in enumerate(gradients):
            self.weights[index] -= learning_rate * gradient
        return self.weights

    def update_bias(self, bias_gradient, learning_rate):
        self.bias -= learning_rate * bias_gradient
        return self.bias
    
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
    def backward(self, targets):
        gradients =[]
        for index, neuron in enumerate(self.neurons):
            gradients.append(neuron.backward(targets[index]))
        return gradients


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
    def backward(self, targets):
        for index, layer in enumerate(reversed(self.layers)):
            if index == 0:
                delta = layer.backward(targets)
            else:
                delta = layer.backward(delta)

            

network = Network([layer1, layer2])
prediction = network.forward(inputs)
print(prediction)

gradients_4 = neuron4.backward(1)
gradients_5 = neuron5.backward(0)

neuron1_error = (
    gradients_4[1] * neuron4.weights[0] +
    gradients_5[1] * neuron5.weights[0]
)

print(neuron1_error)

neuron1_delta = neuron1_error * neuron1.last_output * (1 - neuron1.last_output)

print(neuron1_delta)
neuron1_gradients = []

for input in inputs:
    neuron1_gradients.append(neuron1_delta * input)

neuron1_bias_gradient = neuron1_delta

print(neuron1_gradients)
print(neuron1_bias_gradient)

hidden_deltas = []

for neuron in layer1.neurons:
    error = 0
    for next_neuron in layer2.neurons:
        error += next_neuron.last_delta * next_neuron.weights[layer1.neurons.index(neuron)]
    delta = error * neuron.last_output * (1 - neuron.last_output)
    hidden_deltas.append(delta)

print(hidden_deltas)

hidden_gradients = []

hidden_bias_gradients = hidden_deltas.copy()

print(hidden_bias_gradients)

for delta in hidden_deltas:
    gradients = []

    for input in inputs:
        gradients.append(delta * input)
    hidden_gradients.append(gradients)

print(hidden_gradients)

learning_rate = 0.1

neuron4.update_weights(gradients_4[0], learning_rate)
neuron4.update_bias(gradients_4[1], learning_rate)

neuron5.update_weights(gradients_5[0], learning_rate)
neuron5.update_bias(gradients_5[1], learning_rate)

for index, neuron in enumerate(layer1.neurons):
    neuron.update_weights(hidden_gradients[index], learning_rate)
    neuron.update_bias(hidden_bias_gradients[index], learning_rate)

def mse(target, prediction):
    total_error = 0
    for tar , pred in zip(target, prediction):
        total_error += (tar - pred) ** 2
    return total_error / len(target)
       
target = [1, 0]
error = mse(target, prediction)

print("Before update:", error)

updated_prediction = network.forward(inputs)
updated_error = mse(target, updated_prediction)

print("After update:", updated_error)