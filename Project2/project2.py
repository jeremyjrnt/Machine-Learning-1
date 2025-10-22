import os
import sys
import argparse
import time
import itertools
import numpy as np
import pandas as pd


class PerceptronClassifier:
    def __init__(self):
        """
        Constructor for the PerceptronClassifier.
        """
        # TODO - Place your student IDs here. Single submitters please use a tuple like so: self.ids = (123456789,)
        self.ids = (346437023_931215248)
        self.number_of_features = 0
        self.labels_in_data = set()
        self.weight_vectors = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        This method trains a multiclass perceptron classifier on a given training set X with label set y.
        :param X: A 2-dimensional numpy array of m rows and d columns. It is guaranteed that m >= 1 and d >= 1.
        Array datatype is guaranteed to be np.float32.
        :param y: A 1-dimensional numpy array of m rows. it is guaranteed to match X's rows in length (|m_x| == |m_y|).
        Array datatype is guaranteed to be np.uint8.
        """
        x_including_bias = np.insert(X, 0, 1, axis=1)
        self.weight_vectors = []
        sample_is_misclassified = 1
        self.number_of_features = len(x_including_bias[1])
        self.labels_in_data = set(y)
        self.weight_vectors = np.zeros((len(self.labels_in_data), self.number_of_features))
        while sample_is_misclassified == 1:
            for j in range(len(X)):
                dot_products = np.dot(self.weight_vectors, x_including_bias[j])
                predicted_class_index = np.argmax(dot_products)
                predict_class = list(self.labels_in_data)[predicted_class_index]

                # if the predicted class is wrong we need to update the weight vector of the accurate class and the one of the wrong class
                if y[j] != predict_class:
                    self.weight_vectors[y[j]] += x_including_bias[j]
                    self.weight_vectors[predict_class] -= x_including_bias[j]
                    sample_is_misclassified = 1
                    break
                else:
                    sample_is_misclassified = 0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        This method predicts the y labels of a given dataset X, based on a previous training of the model.
        It is mandatory to call PerceptronClassifier.fit before calling this method.
        :param X: A 2-dimensional numpy array of m rows and d columns. It is guaranteed that m >= 1 and d >= 1.
        Array datatype is guaranteed to be np.float32.
        :return: A 1-dimensional numpy array of m rows. Should be of datatype np.uint8.
        """

        x_including_bias = np.insert(X, 0, 1, axis=1)
        predict_list = np.zeros(np.shape(X)[0], dtype=np.uint8)
        for j in range(len(X)):
            dot_products = np.dot(self.weight_vectors, x_including_bias[j])
            predicted_class_index = np.argmax(dot_products)
            predict_list[j] = list(self.labels_in_data)[predicted_class_index]

        return predict_list

        ### Example code - don't use this:
        # return np.random.randint(low=0, high=2, size=len(X), dtype=np.uint8)


if __name__ == "__main__":

    print("*" * 20)
    print("Started HW2_ID1_ID2.py")
    # Parsing script arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=str, help='Input csv file path')
    args = parser.parse_args()

    print("Processed input arguments:")
    print(f"csv = {args.csv}")

    print("Initiating PerceptronClassifier")
    model = PerceptronClassifier()
    print(f"Student IDs: {model.ids}")
    print(f"Loading data from {args.csv}...")
    data = pd.read_csv(args.csv, header=None)
    print(f"Loaded {data.shape[0]} rows and {data.shape[1]} columns")
    X = data[data.columns[:-1]].values.astype(np.float32)
    y = pd.factorize(data[data.columns[-1]])[0].astype(np.uint8)
    randomized_indices = np.random.permutation(np.arange(len(y)))
    X = X[randomized_indices]
    y = y[randomized_indices]

    print("Fitting...")
    is_separable = model.fit(X[0:120], y[0:120])
    print("Done")
    model.fit(X[0:120], y[0:120])
    print("Done")
    print("Predicting...")
    y_pred = model.predict(X[120:150])
    print("Done")
    accuracy = np.sum(y_pred == y[120:150]) / len(y[120:150])
    print(f"Train accuracy: {accuracy * 100 :.2f}%")

    print("*" * 20)
