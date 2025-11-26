import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

def read_dataset():
    df = pd.read_csv("C:/Users/harsh/Desktop/Study/Machine Learning/")
    # print (len(df.columns))
    x = df[df.columns[0:44]].values
    y = df[df.columns[4]]

    # encode the dependent variable
    encoder = LabelEncoder()
    encoder.fit(y)
    y = encoder.transform(y)
    y = one_hot_encode(y)
    print(x.shape)
    return (x, y)

def one_hot_encode(labels):
    n_labels = len(labels)
    n_unique_labels = len(np.unique(labels))
    one_hot_encode = np.zeros((n_labels, n_unique_labels))
    one_hot_encode[np.arange(n_labels), labels] = 1
    return one_hot_encode

# read the dataset
X, Y = read_dataset()
# shuffle the dataset
X, Y = shuffle(X, Y, random_state=1)
# convert the dataset into train and test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=1234)

# inspect the shape of the dataset
print (X_train.shape)
print (Y_train.shape)
print (X_test.shape)
print (Y_test.shape)

# define the important parameters and variables
learning_rate = 0.3
training_epochs = 100
cost_history = np.empty(shape=[1], dtype=float)
n_dim = X.shape[1]
print(n_dim)
n_class = 2
model_path = "C:/Users/harsh/Desktop/Study/Machine Learning/Model/nn_model.ckpt"

# define the number of hidden layers and number of neurons for each layer
n_hidden_1 = 10
n_hidden_2 = 10
n_hidden_3 = 10
n_hidden_4 = 10

x = tf.placeholder(tf.float32, [None, n_dim])
y_ = tf.placeholder(tf.float32, [None, n_class])
W = tf.Variable(tf.zeros([n_dim, n_class]))
b = tf.Variable(tf.zeros([n_class]))

def multilayer_perceptron(x, weights, biases):
    # hidden layer with RELU activation
    layer_1 = tf.add(tf.matmul(x, weights['h1']), biases['b1'])
    layer_1 = tf.nn.sigmoid(layer_1)

    # hidden layer with sigmoid activation
    layer_2 = tf.add(tf.matmul(layer_1, weights['h2']), biases['b2'])
    layer_2 = tf.nn.sigmoid(layer_2)

    # hidden layer with sigmoid activation
    layer_3 = tf.add(tf.matmul(layer_2, weights['h3']), biases['b3'])
    layer_3 = tf.nn.sigmoid(layer_3)    

    # hidden layer with RELU activation
    layer_4 = tf.add(tf.matmul(layer_3, weights['h4']), biases['b4'])
    layer_4 = tf.nn.sigmoid(layer_4)

    # output layer with linear activation   
    out_layer = tf.matmul(layer_4, weights['out']) + biases['out']
    return out_layer

# define the weights and biases for each layer

weights = {
    'h1': tf.Variable(tf.random_normal([n_dim, n_hidden_1])),
    'h2': tf.Variable(tf.random_normal([n_hidden_1, n_hidden_2])),
    'h3': tf.Variable(tf.random_normal([n_hidden_2, n_hidden_3])),
    'h4': tf.Variable(tf.random_normal([n_hidden_3, n_hidden_4])),
    'out': tf.Variable(tf.random_normal([n_hidden_4, n_class]))
}
biases = {
    'b1': tf.Variable(tf.random_normal([n_hidden_1])),
    'b2': tf.Variable(tf.random_normal([n_hidden_2])),
    'b3': tf.Variable(tf.random_normal([n_hidden_3])),
    'b4': tf.Variable(tf.random_normal([n_hidden_4])),
    'out': tf.Variable(tf.random_normal([n_class]))
}

# initialize all the variables
init = tf.global_variables_initializer()
saver = tf.train.Saver()

# call your model defined above
y = multilayer_perceptron(x, weights, biases)

# define the cost function and optimizer
cost_function = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=y, labels=y_))
training_step = tf.train.GradientDescentOptimizer(learning_rate).minimize(cost_function)    

sess = tf.Session()
sess.run(init)

# calculate the cost and accuracy for each epoch

mse_history = []
accuracy_history = []

# for every epoch calculate change in error
for epoch in range(training_epochs):
    sess.run(training_step, feed_dict={x: X_train, y_: Y_train})
    cost = sess.run(cost_function, feed_dict={x: X_train, y_: Y_train})
    cost_history = np.append(cost_history, cost)
    correct_prediction = tf.equal(tf.argmax(y, 1), tf.argmax(y_, 1))
    accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
    pred_y = sess.run(y, feed_dict={x: X_test})
    mse = tf.reduce_mean(tf.square(pred_y - Y_test))
    mse_ = sess.run(mse)
    mse_history.append(mse_)
    accuracy = (sess.run(accuracy, feed_dict={x: X_test, y_: Y_test}))
    accuracy_history.append(accuracy)
    
    print("Epoch:", epoch, " - Cost:", cost, " - MSE:", mse_, " - Accuracy:", accuracy)

save_path = saver.save(sess, model_path)
print("Model saved in file: %s" % save_path)

# plot the accuracy graph
plt.plot(accuracy_history)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()

# print the final accuracy

correct_prediction = tf.equal(tf.argmax(y, 1), tf.argmax(y_, 1))
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
print("Test Accuracy: ", sess.run(accuracy, feed_dict={x: X_test, y_: Y_test})) 

# print the final mean square error

pred_y = sess.run(y, feed_dict={x: X_test})
mse = tf.reduce_mean(tf.square(pred_y - Y_test))
print("Mean Square Error: ", sess.run(mse))