#Hey Trev. This is your new ai project for the holiday. You are making a simple neural network.
#formula = y = wx + b
import math

x =  [2, 3, 1]
weights = [0.5, 0.2, 0.8]
bias = 0.4


z = 0
total_1 = 0
for index, input in enumerate(x):
    total_1 += input * weights[index] 

z = total_1 + bias

print(z)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

print(sigmoid(z))