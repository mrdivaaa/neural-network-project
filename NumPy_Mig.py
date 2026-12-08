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


class layer:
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
        return self.biases

class Network:
    def __init__(self, layers):
        self.layers = layers
    def forward(self, inputs):
      outputs = inputs
      for layer in self.layers:
        outputs = layer.forward(outputs)
      return outputs
    def backward(self, targets, learning_rate):
        n = len(self.layers[-1].last_outputs)
        dl_da = 2 * (self.layers[-1].last_outputs - targets) / n 
        weight_gradients, bias_gradients, delta = self.layers[-1].backward(dl_da)
        dl_da_hidden = self.layers[-1].weights.T @ delta
        self.layers[-1].update_weights(weight_gradients, learning_rate)
        self.layers[-1].update_bias(bias_gradients, learning_rate)
        for layer in reversed(self.layers[:-1]):
            weight_gradients, bias_gradients, delta = layer.backward(dl_da_hidden)
            new_delta = layer.weights.T @ delta
            dl_da_hidden = new_delta
            layer.update_weights(weight_gradients, learning_rate)
            layer.update_bias(bias_gradients, learning_rate)
        
#We are entering the training stage of the model after a week of fighting calculus.

weights1 = np.random.randn(3, 2)
biases1 = np.random.randn(3)

weights2 = np.random.randn(1, 3)
biases2 = np.random.randn(1)

layer1 = layer(weights1, biases1)
layer2 = layer(weights2, biases2)

nexus = Network([layer1, layer2])

x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])


loss_history = []

for epoch in range(100000):
    for i in range(len(x)):
        nexus.forward(x[i])
        nexus.backward(y[i], 0.01)

    if epoch % 100 == 0:
        total_loss = 0

        for i in range(len(x)):
            prediction = nexus.forward(x[i])
            loss = np.mean((prediction - y[i]) ** 2)
            total_loss += loss

        average_loss = total_loss / len(x)
        loss_history.append(average_loss)

for i in range(len(x)):
    prediction = nexus.forward(x[i])
    print(f"Input: {x[i]} | Target: {y[i]} | Prediction: {prediction}")

total_loss = 0

for i in range(len(x)):
    prediction = nexus.forward(x[i])
    loss = np.mean((prediction - y[i]) ** 2)
    total_loss += loss

average_loss = total_loss / len(x)

print("Average loss:", average_loss)

test = np.array([0.2, 0.8])

prediction = nexus.forward(test)

print("Unseen input:", test)
print("Prediction:", prediction)

import matplotlib.pyplot as plt

plt.plot(loss_history)
plt.xlabel("Training checkpoints (every 100 epochs)")
plt.ylabel("Average loss")
plt.title("NEXUS Learning Curve")
plt.show()