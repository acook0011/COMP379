import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
import random


class Perceptron(object):
    """Perceptron classifier.

    Developed with inspiration from the AdalineGD model and comparisons to Perceptron model
    found here: https://github.com/rasbt/python-machine-learning-book-3rd-edition/blob/master/ch02/ch02.py """

    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        """ Fit the training data."""
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.error_ = []

        for x in range(self.n_iter):
            err = 0
            for attempt, actual in zip(X, y):
                # ∆wj = η(y^(i) -  ŷ^(i))xj^(i)
                guess = self.eta * (actual - self.predict(attempt))
                self.w_[1:] += guess * attempt
                self.w_[0] += guess
                err += int(guess != 0.0)
            self.error_.append(err)
        return self

    def net_input(self, X):
        """Calculate net input"""
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        """Return class label after unit step"""
        return np.where(self.net_input(X) >= 0.0, 1, -1)

    def accuracy(self, X, y):
        """ Return ratio of correct predictions"""
        z = np.empty(y.shape)
        ctr = 0
        for xi, target in zip(X, y):
            result = self.predict(xi)
            if not target - result == 0:
                z[ctr] = 0
            else:
                z[ctr] = 1
            ctr = ctr + 1
        return z


class AdalineGD(object):
    """ADAptive LInear NEuron classifier.

    Code borrowed from: https://github.com/rasbt/python-machine-learning-book-3rd-edition/blob/master/ch02/ch02.py

    Parameters
    ------------
    eta : float
      Learning rate (between 0.0 and 1.0)
    n_iter : int
      Passes over the training dataset.
    random_state : int
      Random number generator seed for random weight
      initialization.


    Attributes
    -----------
    w_ : 1d-array
      Weights after fitting.
    cost_ : list
      Sum-of-squares cost function value in each epoch.

    """
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        """ Fit training data.

        Parameters
        ----------
        X : {array-like}, shape = [n_examples, n_features]
          Training vectors, where n_examples is the number of examples and
          n_features is the number of features.
        y : array-like, shape = [n_examples]
          Target values.

        Returns
        -------
        self : object

        """
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.cost_ = []

        for i in range(self.n_iter):
            net_input = self.net_input(X)
            # Please note that the "activation" method has no effect
            # in the code since it is simply an identity function. We
            # could write `output = self.net_input(X)` directly instead.
            # The purpose of the activation is more conceptual, i.e.,
            # in the case of logistic regression (as we will see later),
            # we could change it to
            # a sigmoid function to implement a logistic regression classifier.
            output = self.activation(net_input)
            errors = (y - output)
            self.w_[1:] += self.eta * X.T.dot(errors)
            self.w_[0] += self.eta * errors.sum()
            cost = (errors**2).sum() / 2.0
            self.cost_.append(cost)
        return self

    def net_input(self, X):
        """Calculate net input"""
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, X):
        """Compute linear activation"""
        return X

    def predict(self, X):
        """Return class label after unit step"""
        return np.where(self.activation(self.net_input(X)) >= 0.0, 1, -1)

    def accuracy(self, X, y):
        z = np.empty(y.shape)
        ctr = 0
        for xi, target in zip(X, y):
            result = self.predict(xi)
            if not target - result == 0:
                z[ctr] = 0
            else:
                z[ctr] = 1
            ctr = ctr + 1
        return z


class Baseline(object):
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        return self

    def net_input(self, X):
        """Calculate net input"""
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        """Return class label after unit step"""
        return np.where(self.net_input(X) >= 0.0, 1, -1)

    def accuracy(self, X, y):
        z = np.empty(y.shape)
        ctr = 0
        for xi, target in zip(X, y):
            result = self.predict(xi)
            if not target - result == 0:
                z[ctr] = 0
            else:
                z[ctr] = 1
            ctr = ctr + 1
        return z


def randomize_points(linear=False, nonlinear=False):
    """ Generates random data for linear and nonlinear datasets """
    if linear:
        # Based on a slope 2x + 6
        linear_points = [["Data1", "Data2", "Truth"]]
        for i in range(15):
            data1 = round(random.uniform(0, 10), 2)
            data2 = round((2*data1 + 6 + random.uniform(1, 2)), 2)
            linear_points.append([data1, data2, "Y"])
        for i in range(15):
            data1 = round(random.uniform(0, 10), 2)
            data2 = round(((2*data1 + 6) - random.uniform(1, 2)), 2)
            linear_points.append([data1, data2, "N"])
        pd.DataFrame(linear_points).to_csv("linear-ex.csv", index=False, header=False)

    if nonlinear:
        # Based on a square with corners (3, 2) and (6, 5)
        nonlinear_points = [["Data1", "Data2", "Truth"]]
        for i in range(15):
            data1 = round(random.uniform(3, 6), 2)
            data2 = round(random.uniform(2, 5), 2)
            nonlinear_points.append([data1, data2, "Y"])
        for i in range(25):
            decision = random.choice([1, 2])
            if decision == 1:
                # Full Vertical
                data1 = round(random.choice([random.uniform(2.5, 3), random.uniform(6, 6.5)]), 2)
                data2 = round(random.uniform(1.5, 5.5), 2)
            else:
                # Full Horizontal
                data1 = round(random.uniform(2.5, 6.5), 2)
                data2 = round(random.choice([random.uniform(1.5, 2), random.uniform(5, 5.5)]), 2)
            nonlinear_points.append([data1, data2, "N"])
        pd.DataFrame(nonlinear_points).to_csv("nonlinear-ex.csv", index=False, header=False)


def plot_decision_regions(X, y, classifier, resolution=0.02):
    """ Code borrowed from:
    https://github.com/rasbt/python-machine-learning-book-3rd-edition/blob/master/ch02/ch02.py """
    # setup marker generator and color map
    markers = ('s', 'x', 'o', '^', 'v')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    # plot the decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))
    Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    Z = Z.reshape(xx1.shape)
    plt.contourf(xx1, xx2, Z, alpha=0.3, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    # plot class examples
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0],
                    y=X[y == cl, 1],
                    alpha=0.8,
                    c=colors[idx],
                    marker=markers[idx],
                    label=cl,
                    edgecolor='black')


def nonlinear_analysis(randomize=False, eta=0.1, n=200, counter=1, save=False, show_graph=True):
    """ Analyzes the nonlinear data """
    if save and not os.path.exists("graphs"):
        os.makedirs("graphs")
    randomize_points(nonlinear=randomize)

    # based on square with corners (3, 2) and (6, 5)
    nonlinear_df = pd.read_csv("nonlinear-ex.csv")
    y = nonlinear_df.iloc[0:45, 2].values
    y = np.where(y == 'Y', 1, -1)
    X = nonlinear_df.iloc[0:45, [0, 1]].values

    if show_graph:
        plt.scatter(X[:15, 0], X[:15, 1],
                    color='blue', marker='x', label='good')
        plt.scatter(X[15:, 0], X[15:, 1],
                    color='red', marker='s', label='bad')
        plt.xlabel('Data1')
        plt.ylabel('Data2')
        plt.title('Nonlinear Points #' + str(counter))
        plt.legend(loc='upper left')
        if save:
            plt.savefig('graphs/nonlinear-points' + str(counter) + '.png', dpi=300)
        plt.show()

    # Trains the perceptron Model
    percy = Perceptron(eta=eta, n_iter=n)
    percy.fit(X, y)
    if show_graph:
        plt.plot(range(1, len(percy.error_) + 1), percy.error_, marker='o')
        plt.xlabel('Epochs')
        plt.ylabel('Number of updates')
        plt.title('Nonlinear in Perceptron #' + str(counter))
        if save:
            plt.savefig('graphs/nonlinear-perc' + str(counter) + '.png', dpi=300)
        plt.show()

        plot_decision_regions(X, y, classifier=percy)
        plt.xlabel('Data1')
        plt.ylabel('Data2')
        plt.title('Nonlinearly Separable #' + str(counter))
        plt.legend(loc='upper left')
        if save:
            plt.savefig('graphs/nonlinear-converge' + str(counter) + '.png', dpi=300)
        plt.show()

    return X, y, percy


def linear_analysis(randomize=False, eta=0.1, n=1500, counter=1, save=False, show_graph=True):
    """ Analyzes the linear data """
    if save and not os.path.exists("graphs"):
        os.makedirs("graphs")
    randomize_points(linear=randomize)

    # based on above or below slope 2x + 6
    linear_df = pd.read_csv("linear-ex.csv")
    y = linear_df.iloc[0:30, 2].values
    y = np.where(y == 'Y', 1, -1)
    X = linear_df.iloc[0:30, [0, 1]].values

    # plot data
    if show_graph:
        plt.scatter(X[:15, 0], X[:15, 1],
                    color='blue', marker='x', label='good')
        plt.scatter(X[15:, 0], X[15:, 1],
                    color='red', marker='s', label='bad')

        plt.xlabel('Data1')
        plt.ylabel('Data2')
        plt.title('Linear Points #' + str(counter))
        plt.legend(loc='upper left')
        if save:
            plt.savefig('graphs/linear-points' + str(counter) + '.png', dpi=300)
        plt.show()

    # Trains the perceptron Model
    percy = Perceptron(eta=eta, n_iter=n)
    percy.fit(X, y)
    if show_graph:
        plt.plot(range(1, len(percy.error_) + 1), percy.error_, marker='o')
        plt.xlabel('Epochs')
        plt.ylabel('Number of updates')
        plt.title('Linear in Perceptron #' + str(counter))
        if save:
            plt.savefig('graphs/linear-perc' + str(counter) + '.png', dpi=300)
        plt.show()

        plot_decision_regions(X, y, classifier=percy)
        plt.xlabel('Data1')
        plt.ylabel('Data2')
        plt.title('Linearly Separable #' + str(counter))
        plt.legend(loc='upper left')
        if save:
            plt.savefig('graphs/linear-converge' + str(counter) + '.png', dpi=300)
        plt.show()

    return X, y, percy


def accuracy_graph(X_list, y_list, classifier_list, label_list, title="Accuracy of Results", save=False):
    """ Creates bar graphs that allow comparisons of the accuracy of multiple datasets.

    X_list should be a list of data input into the models.
    y_list should be a list of the ground truths of the data.
    classifier_list should be a list of the trained models.
    label_list should be a list that identifies the data and model.

    Expects user to properly align corresponding data, truths, and trained models in the lists. """
    wrong = []
    correct = []
    labels = []
    for Xi, yi, cl, gr in zip(X_list, y_list, classifier_list, label_list):
        z = cl.accuracy(Xi, yi)
        zero = np.count_nonzero(z == 0)
        one = np.count_nonzero(z == 1)
        wrong.append(zero)
        correct.append(one)
        acc_percent = round(one/(one+zero), 5)
        labels.append(gr + "\n" + str(acc_percent))
    plt.bar(labels, correct)
    plt.bar(labels, wrong, bottom=correct)
    plt.legend(["Correct", "Wrong"])
    plt.title(title)
    if save:
        plt.savefig('graphs/accuracy-comparison-' + title[:3].lower() + '.png', dpi=300)
    plt.show()


""" # For generating graphs for reporting linear and nonlinear datasets
list_x = []
list_y = []
list_cl = []
list_la = []

for i in range(3):
    X_li, y_li, cl_li = linear_analysis(randomize=True, counter=i+1, save=True)
    list_x.append(X_li)
    list_y.append(y_li)
    list_cl.append(cl_li)
    list_la.append("Linear #" + str(i+1))
X_nl, y_nl, cl_nl = nonlinear_analysis(save=False)
list_x.append(X_nl)
list_y.append(y_nl)
list_cl.append(cl_nl)
list_la.append("Nonlinear")
accuracy_graph(list_x, list_y, list_cl, list_la, title="Synthetic Data in Perceptron Accuracy", save=True)
"""

# Set to False for submission
print_graphs = False

# Runs Perceptron on linear example and nonlinear example
linear_analysis(randomize=False, save=False, show_graph=print_graphs)
nonlinear_analysis(randomize=False, save=False, show_graph=print_graphs)


def split_titanic_data(save=False):
    """ Randomly splits titanic dataset into training and testing datasets. """
    titanic_df = pd.read_csv("titanic.csv")
    count_ids = len(titanic_df.index)
    bag_ids = list(range(1, count_ids+1))
    thirty_percent = round((30 * count_ids)/100)
    testing_ids = []
    # Selects the data meant for testing. The remainder will be training
    for i in range(thirty_percent):
        select = random.choice(bag_ids)
        testing_ids.append(select)
        bag_ids.remove(select)
    testing_ids.sort()
    testing_df = titanic_df.loc[[i - 1 for i in testing_ids], :]
    training_df = titanic_df.loc[[i - 1 for i in bag_ids], :]
    # Saves the new datasets to csv sheets
    if save:
        pd.DataFrame(training_df).to_csv("titanic-training.csv", index=False)
        pd.DataFrame(testing_df).to_csv("titanic-testing.csv", index=False)
    return training_df, testing_df


def normalize_age(x):
    # 80 is max age on Titanic data
    return x/80


def titanic_data_conv(df):
    """ Leaves only Survived, Pclass, Sex, and Age remaining.

    The output: Survived, Age, Female, Male, 1st Class, 2nd Class, 3rd Class

     Age is normalized as a digit between 0 and 1.
     The rest are booleans converted to 0 or 1. """

    df = df.drop(["PassengerId", "Name", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked"], axis=1)

    # Age
    aver_age = df["Age"].sum()/df["Age"].shape[0]
    df["Age"] = df["Age"].fillna(aver_age)
    df["Age"] = df["Age"].apply(normalize_age)

    # Sex
    sex = pd.get_dummies(df["Sex"])
    df = df.join(sex)
    df["female"] = df["female"].apply(int)
    df["male"] = df["male"].apply(int)
    df = df.drop(["Sex"], axis=1)

    # Pclass
    pclass = pd.get_dummies((df["Pclass"]))
    pclass.columns = ["1st", "2nd", "3rd"]
    df = df.join(pclass)
    df["1st"] = df["1st"].apply(int)
    df["2nd"] = df["2nd"].apply(int)
    df["3rd"] = df["3rd"].apply(int)
    df = df.drop(["Pclass"], axis=1)

    return df


def titanic_weights(classifier):
    """ Assumes a model that had taken the Titanic dataset is input.

    For displaying purposes only. Do not print in submission. """
    weights = classifier.w_

    print("Age: " + str(weights[1]))
    print("Sex: " + str(weights[2]))
    print("1st Class: " + str(weights[3]))
    print("2nd Class: " + str(weights[4]))
    print("3rd Class: " + str(weights[5]))


# True randomly splits (Testing purposes), False keeps current split (Submission)
randomize_titanic = False
if randomize_titanic:
    train_df, test_df = split_titanic_data(save=True)
else:
    train_df = pd.read_csv("titanic-training.csv")
    test_df = pd.read_csv("titanic-testing.csv")

# Titanic Training Dataset
train_df = titanic_data_conv(train_df)
y_train = train_df.iloc[:, 0].values
y_train = np.where(y_train == 1, 1, -1)
# Does not use the 'male' column because 'female' column implies male column
X_train = train_df.iloc[:, [1, 2, 4, 5, 6]].values

# Titanic Testing Dataset
test_df = titanic_data_conv(test_df)
y_test = test_df.iloc[:, 0].values
y_test = np.where(y_test == 1, 1, -1)
X_test = test_df.iloc[:, [1, 2, 4, 5, 6]].values

ada = AdalineGD(n_iter=100, eta=0.001).fit(X_train, y_train)
# titanic_weights(ada1)  # Shows the features of training dataset

# Test Titanic datasets on Perceptron and Baseline model
perc = Perceptron().fit(X_train, y_train)
base = Baseline().fit(X_train, y_train)

# Shows accuracy of Adaline, Perceptron, and Baseline models on graph
if print_graphs:
    list_X_titanic = [X_train, X_test, X_train, X_test, X_train, X_test]
    list_Y_titanic = [y_train, y_test, y_train, y_test, y_train, y_test]
    list_alg_titanic = [ada, ada, perc, perc, base, base]
    list_title_titanic = ["Train [A]", "Test [A]", "Train [P]", "Test [P]",
                          "Train [B]", "Test [B]"]
    accuracy_graph(list_X_titanic, list_Y_titanic, list_alg_titanic, list_title_titanic,
                   title="Multiple Models on Titanic Data", save=True)
