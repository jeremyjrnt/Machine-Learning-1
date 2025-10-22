import os
import sys
import argparse
import time
import itertools
import numpy as np
import pandas as pd


class KnnClassifier:
    def __init__(self, k: int, p: float):
        """
        Constructor for the KnnClassifier.

        :param k: Number of nearest neighbors to use.
        :param p: p parameter for Minkowski distance calculation.
        """
        self.k = k
        self.p = p

        # initializing train_data and train_labels as empty as best practice since they will be used later in the code
        self.train_data = None
        self.train_labels = None

        # TODO - Place your student IDs here. Single submitters please use a tuple like so: self.ids = (123456789,)
        self.ids = (346437023,931215248)  # need Jeremy's ID

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        This method trains a k-NN classifier on a given training set X with label set y.

        :param X: A 2-dimensional numpy array of m rows and d columns. It is guaranteed that m >= 1 and d >= 1.
            Array datatype is guaranteed to be np.float32.
        :param y: A 1-dimensional numpy array of m rows. it is guaranteed to match X's rows in length (|m_x| == |m_y|).
            Array datatype is guaranteed to be np.uint8.
        """

        self.train_data = X
        self.train_labels = y

        pass


    def predict(self, X: np.ndarray) -> np.ndarray:
        # Compute distances
        distances = np.linalg.norm(self.train_data[None, :, :] - X[:, None, :], ord=self.p, axis=2)

        # Sort indices based on distance and then create structured area with sorted labels and their corresponding distances
        sorted_indices = np.argsort(distances, axis=1)
        structured_neighbors = np.zeros(distances.shape, dtype=[('distance', 'f4'), ('label', 'i4')])
        structured_neighbors['label'] = self.train_labels[sorted_indices]
        structured_neighbors['distance'] = np.take_along_axis(distances, sorted_indices, axis=1)

        # sort by distance, then by label
        structured_neighbors.sort(order=['distance', 'label'], axis=1)

        # k-nearest neighbors selection with tie-breaking (if same distance) based on label
        labels = structured_neighbors['label'][:, :self.k]
        distances = structured_neighbors['distance'][:, :self.k]

        # Vectorized voting with tie-breaking based on distance
        bincounts = np.apply_along_axis(lambda x: np.bincount(x, minlength=self.train_labels.max() + 1), axis=1, arr=labels) #calculate the number of votes for each neighbor, for each test point
        max_votes = np.max(bincounts, axis=1, keepdims=True) #calculates the max number of votes for each test point
        ties_mask = bincounts == max_votes # Create a mask for labels that are part of a tie
        labels_with_ties_mask = ties_mask[np.arange(ties_mask.shape[0])[:, None], labels] #markes for each of k closest labels if they are in a vote tie or not
        min_distance_indices = np.argmax(labels_with_ties_mask, axis=1) #since labels are already sorted by distances, this takes the closest neighbor unmong the ties
        predictions = labels[np.arange(len(labels)), min_distance_indices] # Use these indices to select the corresponding label

        return predictions


def main():

    print("*" * 20)
    print("Started HW1_ID1_ID2.py")
    # Parsing script arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=str, help='Input csv file path')
    parser.add_argument('k', type=int, help='k parameter')
    parser.add_argument('p', type=float, help='p parameter')
    args = parser.parse_args()

    print("Processed input arguments:")
    print(f"csv = {args.csv}, k = {args.k}, p = {args.p}")

    print("Initiating KnnClassifier")
    model = KnnClassifier(k=args.k, p=args.p)
    print(f"Student IDs: {model.ids}")
    print(f"Loading data from {args.csv}...")
    data = pd.read_csv(args.csv, header=None)
    print(f"Loaded {data.shape[0]} rows and {data.shape[1]} columns")
    X = data[data.columns[:-1]].values.astype(np.float32)
    y = pd.factorize(data[data.columns[-1]])[0].astype(np.uint8)

    print("Fitting...")
    model.fit(X, y)
    print("Done")
    print("Predicting...")
    y_pred = model.predict(X)
    print("Done")
    accuracy = np.sum(y_pred == y) / len(y)
    print(f"Train accuracy: {accuracy * 100 :.2f}%")
    print("*" * 20)


if __name__ == "__main__":
    main()
