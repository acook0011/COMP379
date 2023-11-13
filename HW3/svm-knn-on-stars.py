import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import sys
from sklearn import svm
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from statistics import mode
import seaborn as sns


class KNN(object):
    """K-Nearest Neighbors classifier"""

    def __init__(self, k=5, p=2):
        """ k should be odd to prevent ties.
        p should be either 1 (Manhattan) or 2 (Euclidean)"""
        self.k = k
        self.p = p

    def fit(self, X, y):
        """ Stores the training data"""
        self.X_data = X
        self.y_data = y
        return self

    def distance(self, xi, xj):
        """ Apply distance metric on to data"""
        if self.p == 1:
            # Manhattan Distance Metric
            dist = np.sum(np.absolute((xi - xj)))  # , axis=1
        else:
            # Euclidean Distance Metric
            dist = np.sqrt(np.sum((xi - xj)**2))  # , axis=1
        return dist

    def predict(self, X_test):
        """Vote with the k-nearest neighbors"""
        preds = []
        for xi in X_test:
            dist_list = []
            for i in range(len(self.X_data)):
                # Calculate the distance
                dist = self.distance(xi, np.array(self.X_data[i, :]))
                dist_list.append(dist)
            dist_list = np.array(dist_list)
            # Take the k-nearest neighbors
            k_dist = np.argsort(dist_list)[:self.k]
            # Find y values of k-nearest neighbors
            y_k = self.y_data[k_dist]
            # Vote based on k-nearest neighbors
            vote = mode(y_k)
            preds.append(vote)
        return preds

    def accuracy(self, X, y):
        """ Determine accuracy of predictions"""
        preds = self.predict(X)
        # print(preds)
        # print(y)
        acc = sum(preds == y) / len(y)
        return acc


def split_data(df, dev_size=.15, test_size=.15, save=False, filename="hw3"):
    """ Randomly splits dataset into training, development, and testing datasets. """
    if dev_size + test_size >= 1:
        sys.exit("SPLIT_DATA ERROR: "
                 "Development and Testing Percentage leaves no room for Training data. Lower & retry.")
    # df = pd.read_csv(df_name)
    df["grab_id"] = df.index
    count_ids = len(df.index)
    bag_ids = list(range(0, count_ids))
    # Selects the data for Testing
    test_portion = round((test_size * count_ids))
    test_ids = []
    for i in range(test_portion):
        select = random.choice(bag_ids)
        test_ids.append(select)
        bag_ids.remove(select)
    test_ids.sort()
    # Selects data for Development
    dev_portion = round((dev_size * count_ids))
    dev_ids = []
    for i in range(dev_portion):
        select = random.choice(bag_ids)
        dev_ids.append(select)
        bag_ids.remove(select)
    dev_ids.sort()
    # Remaining data for Training
    df = df.drop(["grab_id"], axis=1)
    tr_df = df.loc[[i for i in bag_ids], :]
    te_df = df.loc[[i for i in test_ids], :]
    d_df = df.loc[[i for i in dev_ids], :]
    # Saves the new datasets to csv sheets
    if save:
        pd.DataFrame(tr_df).to_csv(filename + "-training.csv", index=False)
        pd.DataFrame(te_df).to_csv(filename + "-testing.csv", index=False)
        pd.DataFrame(d_df).to_csv(filename + "-development.csv", index=False)
    return tr_df, te_df, d_df


def accuracy_graph(variables, accuracies, labels=[], save=False,
                   x_label="Variable", y_label="Accuracy", title="Accuracy Graph", filename="hw3"):
    """ Accuracy graphed on a line graph with respect to one given variable.
    Multiple datasets being evaluated on same metric can be shown on same graph.
    Variables and Accuracies must be given as a list of lists. """
    fig, ax = plt.subplots()
    for var, acc in zip(variables, accuracies):
        ax.plot(var, acc)
    if labels:
        ax.legend(labels)
    # Forces graph to show from 0% to 100% instead of focusing
    ax.set_ylim([0, 1.05])
    ax.set(xlabel=x_label, ylabel=y_label, title=title)
    if save:
        plt.savefig('accuracy-chart-' + filename + '.png', dpi=300)
    plt.show()


def accuracy_comp(accuracies, label_list, save=False,
                  title="Accuracy Comparison", filename="hw3"):
    """ Accuracy graphed on a bar chart that represents % out of 100%"""
    difference = []
    labels = []
    for a, la in zip(accuracies, label_list):
        # Prints accuracy on chart
        a_percent = round(a*100, 2)
        labels.append(la + "\n" + str(a_percent) + "%")
        # Calculates difference for top portion of bar chart
        diff = 1 - a
        difference.append(diff)
    plt.bar(labels, accuracies)
    plt.bar(labels, difference, bottom=accuracies)
    plt.legend(["Correct", "Wrong"])
    plt.title(title)
    if save:
        plt.savefig('accuracy-comparison-' + filename + '.png', dpi=300)
    plt.show()


def stars_data_conv(df):
    """ Adjusts the Stars dataset for use by classifiers.

    The predictive features kept are Temperature (K), Luminosity(L/Lo),
    Radius(R/Ro), and Absolute magnitude(Mv)"""

    # Standardization
    # df["Temperature (K)"] = (df["Temperature (K)"] - df["Temperature (K)"].mean()) / df["Temperature (K)"].std()
    df["Luminosity(L/Lo)"] = (df["Luminosity(L/Lo)"] - df["Luminosity(L/Lo)"].mean()) / df["Luminosity(L/Lo)"].std()
    df["Radius(R/Ro)"] = (df["Radius(R/Ro)"] - df["Radius(R/Ro)"].mean()) / df["Radius(R/Ro)"].std()
    # df["Absolute magnitude(Mv)"] = (df["Absolute magnitude(Mv)"] - df["Absolute magnitude(Mv)"].mean()) / df["Absolute magnitude(Mv)"].std()

    df["Star type"] = df["Star type"].map(
        {0: "Brown Dwarf", 1: "Red Dwarf", 2: "White Dwarf", 3: "Main Sequence",
         4: "Supergiant", 5: "Hypergiant"})

    X_data = df.drop("Star type", axis=1)
    y_data = df["Star type"]
    return X_data, y_data


def iris_verify_knn(k_list):
    """ Used to verify that KNN is operational, but bad on Stars Dataset.
    Do not run without iris.csv"""
    iris_df = pd.read_csv("iris.csv")
    iris_train, iris_test, iris_dev = split_data(iris_df, save=False, filename="iris")
    X_train_iris = iris_train.drop("class", axis=1)
    y_train_iris = iris_train["class"]
    # X_test_iris = iris_test.drop("class", axis=1)
    # y_test_iris = iris_test["class"]
    X_dev_iris = iris_dev.drop("class", axis=1)
    y_dev_iris = iris_dev["class"]

    iris_k_accuracy = []
    for k_var in k_list:
        k_neigh = KNN(k=k_var).fit(X_train_iris.values, y_train_iris.values)
        k_accuracy = round(k_neigh.accuracy(X_dev_iris.values, y_dev_iris.values), 4)
        iris_k_accuracy.append(k_accuracy)
    return iris_k_accuracy


# SET FALSE FOR SUBMISSION. Iris.csv required if set to True
print_data = False

""" The data recorded in stars.csv used for this assignment was found on kaggle. 
    https://www.kaggle.com/datasets/deepu1109/star-dataset """
stars_df = pd.read_csv("stars.csv")
stars_df = stars_df.drop(["Star color", "Spectral Class"], axis=1)
if print_data:
    # Read again to not modify original dataframe
    print_stars_df = pd.read_csv("stars.csv")
    print_stars_df["Star type"] = print_stars_df["Star type"].map(
            {0: "Brown Dwarf", 1: "Red Dwarf", 2: "White Dwarf", 3: "Main Sequence",
             4: "Supergiant", 5: "Hypergiant"})
    # Show graphs of all features
    sns.pairplot(print_stars_df, hue='Star type', palette='Dark2')
    plt.savefig('stars-visual-data.png', dpi=300)
    plt.show()
stars_train, stars_test, stars_dev = split_data(stars_df, save=print_data, filename="stars")
X_train, y_train = stars_data_conv(stars_train)
X_test, y_test = stars_data_conv(stars_test)
X_dev, y_dev = stars_data_conv(stars_dev)

# Question 1 - Default SVM
default_svm = svm.SVC()
default_svm.fit(X_train, y_train)
y_predict_default = default_svm.predict(X_dev)
default_accuracy = round(metrics.accuracy_score(y_dev, y_predict_default), 4)

# Question 2 - Adjusted Hyperparameters SVM
C_list = [.0001, .001, .01, .1, 1, 10, 100, 1000, 10000, 100000, 1000000, 10000000]
star_svm_accuracy = []
# Max accuracy used to save the best SVM classifier
max_svm_accuracy = -1
best_adj_svm = svm.SVC()
for c_var in C_list:
    # Iterate through potential C options
    adjusted_svm = svm.SVC(C=c_var)
    adjusted_svm.fit(X_train, y_train)
    y_predict_adjusted = adjusted_svm.predict(X_dev)
    adj_accuracy = round(metrics.accuracy_score(y_dev, y_predict_adjusted), 4)
    if adj_accuracy > max_svm_accuracy:
        # Best SVM Model
        max_svm_accuracy = adj_accuracy
        best_adj_svm = adjusted_svm
    star_svm_accuracy.append(adj_accuracy)
    # print("Accuracy of SVM where C=" + str(c_var) + ": " + str(adj_accuracy) + "%")
if print_data:
    # Charts the accuracy based on C value
    accuracy_graph(variables=[C_list], accuracies=[star_svm_accuracy], save=True,
                   x_label="C variable", title="Stars Development Set Accuracy on SVM", filename="SVM")
    # Compares default SVM to adjusted SVM
    accuracy_comp(accuracies=[default_accuracy, max_svm_accuracy], label_list=["Default SVM", "Improved SVM"],
                  save=True, title="Default vs. Improved SVM on Stars Development Set", filename="SVM")

    print(metrics.classification_report(y_dev, y_predict_default))

# Question 3 - KNN
k_list = [1, 3, 5, 7, 9, 11]
star_k_accuracy = []
# Max accuracy used to save the best KNN classifier
max_k_accuracy = -1
best_k = KNN().fit(X_train.values, y_train.values)
for k_var in k_list:
    # Iterate through potential k neighbors
    k_neigh = KNN(k=k_var).fit(X_train.values, y_train.values)
    k_accuracy = round(k_neigh.accuracy(X_dev.values, y_dev.values), 4)
    if k_accuracy > max_k_accuracy:
        # Best KNN Model
        max_k_accuracy = k_accuracy
        best_k = k_neigh
    star_k_accuracy.append(k_accuracy)
if print_data:
    # To verify KNN is operational, compare to
    iris_k_accuracy = iris_verify_knn(k_list)
    # Chart Iris and Stars Development Sets to compare accuracy based on K value
    accuracy_graph(variables=[k_list, k_list], accuracies=[star_k_accuracy, iris_k_accuracy],
                   labels=["Stars", "Iris"], x_label="K variable", save=True,
                   title="Stars vs. Iris Development Set Accuracy on KNN", filename="KNN")
    # Best accuracy of KNN classifier
    print(round(max_k_accuracy, 4))

# Question 4 - Dummy
dummy_freq = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
y_dum_freq = dummy_freq.predict(X_dev)
# print(metrics.accuracy_score(y_dev, y_dum_freq))
dummy_strat = DummyClassifier(strategy="stratified").fit(X_train, y_train)
y_dum_strat = dummy_strat.predict(X_dev)
# print(metrics.accuracy_score(y_dev, y_dum_strat))

# Question 5 - Results on Test set
accuracy_tests = []
# Best SVM classifier
svm_acc = metrics.accuracy_score(y_test, best_adj_svm.predict(X_test))
accuracy_tests.append(svm_acc)
# Best KNN classifier
knn_acc = best_k.accuracy(X_test.values, y_test.values)
accuracy_tests.append(knn_acc)
# Dummy classifier using "most frequent" strategy
dummy_freq_acc = metrics.accuracy_score(y_test, dummy_freq.predict(X_test))
accuracy_tests.append(dummy_freq_acc)
# Dummy classifier using "stratified" strategy
dummy_strat_acc = metrics.accuracy_score(y_test, dummy_strat.predict(X_test))
accuracy_tests.append(dummy_strat_acc)
list_classifiers = ["SVM", "KNN", "Dummy (Freq)", "Dummy (Strat)"]
if print_data:
    accuracy_comp(accuracies=accuracy_tests, label_list=list_classifiers, save=True,
                  title="Accuracy on Stars Test Set")
