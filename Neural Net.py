#Hey Trev. This is your new ai project for the holiday. You are making a simple neural network.
#formula = y = wx + b

x =  [2, 3, 1]
weights = [0.5, 0.2, 0.8]
bias = 0.4


total = 0
total_1 = 0
for index, input in enumerate(x):
    total_1 += input * weights[index] 

total = total_1 + bias

print(total)