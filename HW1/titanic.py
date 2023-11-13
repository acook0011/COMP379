import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import random


def show_survival_rate(train_df):
    """ Prints references for survival rates based
        on one attribute from the training data. """
    # Pclass
    first = train_df.loc[train_df.Pclass == 1]["Survived"]
    second = train_df.loc[train_df.Pclass == 2]["Survived"]
    third = train_df.loc[train_df.Pclass == 3]["Survived"]
    pclass_labels = ['First Class', 'Second Class', 'Third Class']
    pclass_survived = [sum(first), sum(second), sum(third)]
    pclass_died = [len(first)-sum(first), len(second)-sum(second), len(third)-sum(third)]
    plt.bar(pclass_labels, pclass_survived)
    plt.bar(pclass_labels, pclass_died, bottom=pclass_survived)
    plt.legend(["Survived", "Died"])
    plt.title("Pclass")
    plt.show()
    # Sex
    men = train_df.loc[train_df.Sex == "male"]["Survived"]
    women = train_df.loc[train_df.Sex == "female"]["Survived"]
    sex_labels = ['Women', 'Men']
    sex_survived = [sum(women), sum(men)]
    sex_died = [len(women)-sum(women), len(men)-sum(men)]
    plt.bar(sex_labels, sex_survived)
    plt.bar(sex_labels, sex_died, bottom=sex_survived)
    plt.legend(["Survived", "Died"])
    plt.title("Sex")
    plt.show()
    # Age
    children = train_df.loc[train_df.Age <= 12]["Survived"]  # children are 12 and younger
    adult = train_df.loc[train_df.Age > 12]["Survived"]
    age_labels = ['Adults ( > 12)', 'Children ( <= 12)']
    age_survived = [sum(adult), sum(children)]
    age_died = [len(adult)-sum(adult), len(children)-sum(children)]
    plt.bar(age_labels, age_survived)
    plt.bar(age_labels, age_died, bottom=age_survived)
    plt.legend(["Survived", "Died"])
    plt.title("Age")
    plt.show()
    # Embarked
    cherbourg = train_df.loc[train_df.Embarked == "C"]["Survived"]
    queenstown = train_df.loc[train_df.Embarked == "Q"]["Survived"]
    southampton = train_df.loc[train_df.Embarked == "S"]["Survived"]
    em_labels = ['Cherbourg', 'Queenstown', 'Southampton']
    em_survived = [sum(cherbourg), sum(queenstown), sum(southampton)]
    em_died = [len(cherbourg)-sum(cherbourg), len(queenstown)-sum(queenstown), len(southampton)-sum(southampton)]
    plt.bar(em_labels, em_survived)
    plt.bar(em_labels, em_died, bottom=em_survived)
    plt.legend(["Survived", "Died"])
    plt.title("Embarked")
    plt.show()


def rate_dictionary(train_data):
    """ Creates a dictionary of possible attributes with pre-calculated
    rates of survival for passengers with said attribute based on
    data provided by given dataframe. """
    rate_dict = {}
    # Pclass
    first = train_data.loc[train_data.Pclass == 1]["Survived"]
    rate_dict["1"] = sum(first)/len(first)
    second = train_data.loc[train_data.Pclass == 2]["Survived"]
    rate_dict["2"] = sum(second)/len(second)
    third = train_data.loc[train_data.Pclass == 3]["Survived"]
    rate_dict["3"] = sum(third)/len(third)
    rate_dict["PclassAvg"] = (rate_dict["1"] + rate_dict["2"] + rate_dict["3"])/3
    # Sex
    men = train_data.loc[train_data.Sex == "male"]["Survived"]
    rate_dict["male"] = sum(men)/len(men)
    women = train_data.loc[train_data.Sex == "female"]["Survived"]
    rate_dict["female"] = sum(women)/len(women)
    rate_dict["SexAvg"] = (rate_dict["male"] + rate_dict["female"])/2
    # Age
    child = train_data.loc[train_data.Age <= 12]["Survived"]  # children are 12 and younger
    rate_dict["child"] = sum(child)/len(child)
    adult = train_data.loc[train_data.Age > 12]["Survived"]
    rate_dict["adult"] = sum(adult)/len(adult)
    rate_dict["AgeAvg"] = (rate_dict["child"] + rate_dict["adult"])/2
    # Embarked
    cherbourg = train_data.loc[train_data.Embarked == "C"]["Survived"]
    rate_dict["C"] = sum(cherbourg)/len(cherbourg)
    queenstown = train_data.loc[train_data.Embarked == "Q"]["Survived"]
    rate_dict["Q"] = sum(queenstown)/len(queenstown)
    southampton = train_data.loc[train_data.Embarked == "S"]["Survived"]
    rate_dict["S"] = sum(southampton)/len(southampton)
    rate_dict["EmbarkedAvg"] = (rate_dict["C"] + rate_dict["Q"] + rate_dict["S"])/3
    return rate_dict


def dataframe_conversion(df_data):
    """ Takes a dataframe of Titanic passengers (training or testing)
        and converts it into an array of arrays.

        Each attribute used (Pclass, Sex, Age, Embarked) is converted
        from their label to the survival rate of people with the given attribute
        according to the data from the training dataframe. """
    # Array containing converted dataframe
    converted_data = []
    # Loads pre-calculated dictionary of survival rates
    rates = rate_dictionary(training_df)
    # Iterates through each row of dataframe
    for i in range(len(df_data)):
        row = df_data.iloc[i]
        # Determines Pclass attribute and survival rate
        pclass_rate = rates[str(row["Pclass"])]
        # Determines Sex attribute and survival rate
        sex_rate = rates[row["Sex"]]
        # Determines Age attribute and survival rate
        if row["Age"] <= 12:
            # Considers anyone 12 or younger as a child
            age_rate = rates["child"]
        else:
            # Considers anyone 13 or older as an adult
            age_rate = rates["adult"]
        # Determines Embarked  attribute and survival rate
        if row["Embarked"] != "C" or row["Embarked"] != "Q" or row["Embarked"] != "S":
            # To avoid divide by 0 errors given nan, use average of three attributes for rate
            embarked_rate = rates["EmbarkedAvg"]
        else:
            # Embarked attribute found
            embarked_rate = rates[row["Embarked"]]
        # Put attribute survival rates into an array
        attr = [pclass_rate, sex_rate, age_rate, embarked_rate]
        # Determines if reading training or testing dataframe
        if "Survived" in df_data.columns:
            # Training dataframe - results known
            outcome = [row["Survived"]]
        else:
            # Testing dataframe - results unknown
            outcome = []
        # Append array of arrays
        converted_data.append([attr, outcome])
    return converted_data


def net_input(weight, attr):
    """ The sum of the attributes multiplied by their weights (z). """
    # Initialize z as None as failsafe
    z = None
    if len(weight) == len(attr):
        z = 0
        for i in range(len(attr)):
            z += weight[i]*attr[i]
    return z


def net_input_test(train_data):
    """ For testing purposes to gauge results of net_input()
        and estimate potential threshold for heaviside_step().

        Not to be run for final product but kept for reference."""
    weights = []
    # Assumes all weights are .5
    for i in range(len(train_data[0][0])):
        weights.append(.5)
    print(weights)
    # Sum of net_input for surviving passengers
    survived_input = 0
    # Number of surviving passengers
    survived_counter = 0
    # Minimum net_input result of surviving passengers
    survived_min = math.inf
    # Sum of net_input for deceased passengers
    died_input = 0
    # Number of deceased passengers
    died_counter = 0
    # Maximum net_input result of deceased passengers
    died_max = 0
    for j in range(len(train_data)):
        # Determine if passenger survived or died
        if train_data[j][1][0] == 1:
            # Passenger survived; evaluate net_input result
            curr_input = net_input(weights, train_data[j][0])
            # Sum net_input results of surviving passengers
            survived_input += curr_input
            survived_counter += 1
            # Update minimum net_input
            survived_min = min(curr_input, survived_min)
        else:
            # Passenger is deceased; evaluate net_input result
            curr_input = net_input(weights, train_data[j][0])
            # Sum net_input results of deceased passengers
            died_input += curr_input
            died_counter += 1
            # Update maximum net_input
            died_max = max(curr_input, died_max)
    # Print results to use for reference
    print("Survived: " + str(survived_counter) + " | Avg Net_Input: "
          + str(survived_input/survived_counter) + " | Min: " + str(survived_min))
    print("Died: " + str(died_counter) + " | Avg Net_Input: "
          + str(died_input/died_counter) + " | Max: " + str(died_max))


def sigmoid(z):
    """ An alternative activation function. """
    return 1/(1+math.exp(-z))


def heaviside_step(z, threshold=0.75):
    """ A heaviside step activation function.
        0.8 threshold estimated based on net_input_test results. """
    return 0 if z < threshold else 1


def activate(z, activation_function):
    """ For choosing activation function of choice to organize net inputs """
    return activation_function(z)


def train_perceptron(train_df, learn_rate=0.2, tolerance=0.001, cutoff=1000, active_func=heaviside_step):
    """ Using the training data in a dataframe, determine the weights of each attribute.
        Return the weights as an array. """
    # Convert from dataframe to an array of arrays
    train_data = dataframe_conversion(train_df)
    attr_count = len(train_data[0][0])
    weights = []
    # Initialize the weights by randomizing them
    for i in range(attr_count):
        weights.append(random.random())
    # Iterate through each row of data
    for row in train_data:
        # Attributes: PClass, Sex, Age, Embarked
        attr = row[0]
        # Shows if survived or deceased
        desired = row[1][0]
        error = float('inf')
        # Track number of attempts to avoid infinite loop
        attempts = 0
        # Adjusts the weights until max attempts reached or result determined close enough
        while error > tolerance and attempts < cutoff:
            attempts += 1
            # Guesses if passenger survived or died (default activation function: heaviside step)
            actual = activate(net_input(weights, attr), active_func)
            # Square result to avoid negative
            epsilon = (desired-actual)*(desired-actual)
            # Tracks if result is correct (0) or not (1)
            if epsilon < error:
                error = epsilon
            for i in range(attr_count):
                # ∆wj = η(y^(i) -  ŷ^(i))xj^(i)
                weights[i] += learn_rate * (desired - actual) * attr[i]
                # weights[i] += learn_rate * epsilon * (1 - actual) * actual * attr[i]
    return weights


def apply_perceptron(test_df, weights, active_func=heaviside_step):
    """ Using weights trained by train_perceptron(), looks through
        testing data in dataframe and guesses if the passenger survived or died.

        Returns the results as a dataframe built by a dictionary. """
    test_data = dataframe_conversion(test_df)
    # Create a dictionary of PassengerIds and survival status. Lengths should always equal.
    fates = {"PassengerId": [], "Survived": []}
    # Tracks PassengerId. First PassengerId on test.csv
    counter = test_df.loc[0]["PassengerId"]
    # Iterate through each row and estimate result
    for row in test_data:
        # Attributes: PClass, Sex, Age, Embarked
        attr = row[0]
        # Guesses if passenger survived or died (default activation function: heaviside step)
        estimate_fate = activate(net_input(weights, attr), active_func)
        # Record current PassengerId
        fates["PassengerId"].append(counter)
        # Record if passenger survived (1) or died (0)
        fates["Survived"].append(estimate_fate)
        # Move to next PassengerId
        counter += 1
    # Convert dictionary to dataframe with headers PassengerId and Survived
    fates_df = pd.DataFrame.from_dict(fates)
    return fates_df


# Initialize the dataframes from csv files
training_df = pd.read_csv("train.csv")
testing_df = pd.read_csv("test.csv")

# Train the weights
trained_weights = train_perceptron(training_df)

# Estimate testing
results_df = apply_perceptron(testing_df, trained_weights)
results_df.to_csv('output.csv', index=False)
