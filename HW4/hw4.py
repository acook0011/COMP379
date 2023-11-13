import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import sys
from sklearn import svm
from sklearn import metrics
import time
import os
import warnings


def split_data(df, test_size=.20, save=False, filename="hw4"):
    """ Randomly splits dataset into training and testing datasets. """
    if test_size >= 1:
        sys.exit("SPLIT_DATA ERROR: "
                 "Testing Percentage leaves no room for Training data. Lower & retry.")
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
    # Remaining data for Training
    df = df.drop(["grab_id"], axis=1)
    tr_df = df.loc[[i for i in bag_ids], :]
    te_df = df.loc[[i for i in test_ids], :]
    # Saves the new datasets to csv sheets
    if save:
        pd.DataFrame(tr_df).to_csv(filename + "-training.csv", index=False)
        pd.DataFrame(te_df).to_csv(filename + "-testing.csv", index=False)
    return tr_df, te_df


def stars_data_conv(df):
    """ Adjusts the Stars dataset for use by classifiers.

    The predictive features kept are Temperature (K), Luminosity(L/Lo),
    Radius(R/Ro), and Absolute magnitude(Mv)"""

    # Standardization
    # df["Temperature (K)"] = (df["Temperature (K)"] - df["Temperature (K)"].mean()) / df["Temperature (K)"].std()
    df["Luminosity(L/Lo)"] = (df["Luminosity(L/Lo)"] - df["Luminosity(L/Lo)"].mean()) / df["Luminosity(L/Lo)"].std()
    df["Radius(R/Ro)"] = (df["Radius(R/Ro)"] - df["Radius(R/Ro)"].mean()) / df["Radius(R/Ro)"].std()
    # df["Absolute magnitude(Mv)"] = (df["Absolute magnitude(Mv)"] - df["Absolute magnitude(Mv)"].mean()) / df["Absolute magnitude(Mv)"].std()

    if 0 in df["Star type"].tolist():
        df["Star type"] = df["Star type"].map(
            {0: "Brown Dwarf", 1: "Red Dwarf", 2: "White Dwarf", 3: "Main Sequence",
             4: "Supergiant", 5: "Hypergiant"})

    X_data = df.drop("Star type", axis=1)
    y_data = df["Star type"]
    return X_data, y_data


def k_fold(data, k=5):
    # Randomizes the dataset
    data = data.reindex(np.random.permutation(data.index))
    data = data.reset_index(drop=True)
    data_size = len(data.index)
    fold_size = data_size // k
    fold_list = []
    index = 0
    # Splits into k folds
    for i in range(k):
        new_fold = data.loc[index:index+fold_size-1]
        # print("Fold #" + str(i) + " - Start: " + str(index) + " End: " + str(index+fold_size-1) + " Len: " + str(len(new_fold)))
        fold_list.append(new_fold)
        index += fold_size
    data_list = []
    # Makes k instances  where each fold is used as a training set at each once
    for i in range(len(fold_list)):
        save_item = fold_list.pop(i)
        training = pd.concat(fold_list)
        testing = save_item
        data_list.append([training, testing])
        fold_list.insert(i, save_item)
    return data_list


def grid_search(k_folds, clf, C_list, kernel_list, status=False):
    best_score = 0
    best_param = []
    list_scores = []
    # Used for ignoring ConvergenceWarning Spam that come from terminating on max iterations
    if not sys.warnoptions:
        warnings.simplefilter("ignore")
        os.environ["PYTHONWARNINGS"] = "ignore"
    # Iterate through each C value on each kernel
    for kern in kernel_list:
        # Tracks how each kernel's score changes with C value
        kern_scores = []
        for c in C_list:
            if status:
                print("Now checking: C=" + str(c) + " & kernel=" + kern)
            # Terminates on max iterations to avoid excessively long runtime (takes well over 10 minutes otherwise)
            clf.set_params(max_iter=500000, C=c, kernel=kern)
            scores = score_folds(k_folds, clf)
            # Takes the average of all the scored accuracies
            mean_score = sum(scores) / len(scores)
            kern_scores.append(mean_score)
            # The hyperparameters associated with the highest mean are saved
            if mean_score > best_score:
                best_score = mean_score
                best_param = [c, kern]
        list_scores.append(kern_scores)
    # Stops ignoring warnings
    if not sys.warnoptions:
        warnings.simplefilter("default")
        os.environ["PYTHONWARNINGS"] = "default"
    return best_score, best_param, list_scores


def score_folds(folds, clf, report=False):
    """ Finds the accuracy of every score and returns them as a list """
    scores = []
    # Iterate through each group of folds
    for fold in folds:
        tr_fold = fold[0]
        te_fold = fold[1]
        train_x, train_y = stars_data_conv(tr_fold)
        test_x, test_y = stars_data_conv(te_fold)
        clf.fit(train_x, train_y)
        test_predict = clf.predict(test_x)
        if report:
            print(metrics.classification_report(test_y, test_predict))
        score = round(metrics.accuracy_score(test_y, test_predict), 4)
        scores.append(score)
    return scores


def accuracy_line(variables, accuracies, labels, save=False,
                  x_label="Variable", y_label="Accuracy", title="Accuracy Graph", filename="hw4"):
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
        plt.savefig('accuracy-line-' + filename + '.png', dpi=300)
    plt.show()


def accuracy_bar(accuracies, label_list, save=False, title="Accuracy Comparison", filename="hw4"):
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
        plt.savefig('accuracy-bar-' + filename + '.png', dpi=300)
    plt.show()


# SET FALSE FOR SUBMISSION
print_data = False
save_data = False
stars_df = pd.read_csv("stars.csv")
stars_df = stars_df.drop(["Star color", "Spectral Class"], axis=1)
stars_train, stars_test = split_data(stars_df, save=save_data, filename="stars")
k_folds = k_fold(data=stars_train)

test_svm = svm.SVC()
# Values used for finding best hyperparameters
C_choices = [.0001, .001, .01, .1, 1, 10, 100, 1000, 10000, 100000, 1000000]
kernel_choices = ['linear', 'poly', 'rbf', 'sigmoid']
start_time = time.time()
# Determines the best hyperparameters
score, params, all_scores = grid_search(k_folds, test_svm, C_choices, kernel_choices, status=print_data)
end_time = time.time()
# print("Time Taken: " + str(end_time-start_time))
if print_data:
    print("Best Score: " + str(score))
    print("Best Hyperparameters: " + str(params))
    x_axis_split = ["10^-4", "10^-3", "10^-2", "10^-1", "10^0", "10^1", "10^2", "10^3", "10^4", "10^5", "10^6"]
    accuracy_line(variables=[x_axis_split, x_axis_split, x_axis_split, x_axis_split], accuracies=all_scores,
                  labels=["linear", "poly", "rbf", "sigmoid"], x_label="C variable", save=save_data,
                  title="Stars Accuracy based on C value & Kernel", filename="grid")
best_svm = svm.SVC(C=params[0], kernel=params[1])

# Uses the best hyperparameters to fit entire training dataset
X_train, y_train = stars_data_conv(stars_train)
best_svm.fit(X_train, y_train)
y_train_predict = best_svm.predict(X_train)
train_accuracy = round(metrics.accuracy_score(y_train, y_train_predict), 4)
X_test, y_test = stars_data_conv(stars_test)
y_test_predict = best_svm.predict(X_test)
test_accuracy = round(metrics.accuracy_score(y_test, y_test_predict), 4)
if print_data:
    print("Training Data Classification Report")
    print(metrics.classification_report(y_train, y_train_predict))
    print("Testing Data Classification Report")
    print(metrics.classification_report(y_test, y_test_predict))

    accuracy_bar(accuracies=[train_accuracy, test_accuracy], label_list=["Training", "Testing"], save=save_data,
                 title="Accuracy of Stars Training Set vs. Testing Set")
