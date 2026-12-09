"""
classifiers.py
--------------
THE MAZE RUNNER - Mini Project 3: Classification

This is where you write your classifiers (Questions 1-4).

Every classifier has the same two methods:
    train(data, labels)    learns from the training examples
    classify(datum)        returns the predicted label of ONE example
and classifyAll(data), which is written for you.

  * A numeric example (scorch_map, flare) is a list of numbers, one per
    feature, e.g. [36.9, 71.0, 0.25, ...]. All examples have the same length.
  * A text example (transmissions) is a list of tokens (strings), e.g.
    ['come', 'to', 'the', 'safe', 'haven']. A token may appear several times.
  * Labels are strings, e.g. 'immune' or 'wckd'.
  * Do not change the training data you are given (copy it if you need to).
  * Do not import anything outside the Python standard library (no numpy,
    no scikit-learn). The math module is all you need.
"""

import math

import util


# ----------------------------------------------------------------------
# Q0 (worked example, not graded): the majority vote
# ----------------------------------------------------------------------
class MajorityClassifier:
    """
    Not a real learner: it always predicts the label that was most common in
    the training data. Every classifier you write must beat it. Try it:
        python classify.py -c majority -d flare
    """

    def train(self, data, labels):
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        # The most common label (ties: the first in alphabetical order).
        self.guess = max(sorted(counts), key=lambda label: counts[label])

    def classify(self, datum):
        return self.guess

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q1: Distances and feature scaling
# ----------------------------------------------------------------------
def euclideanDistance(a, b):
    """
    Q1: the straight-line distance between two examples (lists of numbers
    of the same length): sqrt((a1 - b1)^2 + (a2 - b2)^2 + ...).
    """
    total = 0.0
    for value_a, value_b in zip(a, b):
        # square each difference and add it up
        total += (value_a - value_b) ** 2
    return math.sqrt(total)


def manhattanDistance(a, b):
    """
    Q1: the sum of the absolute differences: |a1 - b1| + |a2 - b2| + ...
    """
    
    total = 0.0
    for value_a, value_b in zip(a, b):
        # add up the plain size of each difference
        total += abs(value_a - value_b)
    return total


class MinMaxScaler:
    """
    Q1: rescales every feature to the range [0, 1] of the data it was fitted on.

        scaler = MinMaxScaler().fit(trainData)
        scaledTrain = scaler.transform(trainData)
        scaledValidation = scaler.transform(validationData)   # SAME scaler

    For feature j, transform maps x to (x - min_j) / (max_j - min_j), where
    min_j and max_j are the smallest and largest value of feature j in the
    data passed to fit. Values outside that range are NOT clipped (a value
    above max_j becomes more than 1). If max_j == min_j, the feature becomes
    0.0 for every example.
    """

    def fit(self, data):
        """
        Remembers the minimum and maximum of every feature in data, in
        self.mins and self.maxs (two lists, one number per feature).
        Returns self, so that you can write MinMaxScaler().fit(data).
        """
        "*** YOUR CODE HERE ***"
        feature_count = len(data[0])
        self.mins = []
        self.maxs = []
        for feature_index in range(feature_count):
            # collect one feature from every example
            column = [example[feature_index] for example in data]
            self.mins.append(min(column))
            self.maxs.append(max(column))
        return self

    def transform(self, data):
        """
        Returns a NEW list of scaled examples (lists of floats). The data
        passed in must not change.
        """
        "*** YOUR CODE HERE ***"
        scaled_data = []
        for example in data:
            scaled_example = []
            for feature_index, value in enumerate(example):
                value_range = self.maxs[feature_index] - self.mins[feature_index]
                if value_range == 0:
                    # constant feature becomes zero
                    scaled_example.append(0.0)
                else:
                    # no clipping so values can go outside 0 to 1
                    scaled_example.append((value - self.mins[feature_index]) / value_range)
            scaled_data.append(scaled_example)
        return scaled_data


# ----------------------------------------------------------------------
# Q2: k-nearest neighbours
# ----------------------------------------------------------------------
class KNNClassifier:
    """
    Q2: classifies an example by a majority vote of its k nearest training
    examples.
    """

    def __init__(self, k=1, distance=euclideanDistance):
        self.k = k                      # how many neighbours vote
        self.distance = distance        # a function distance(a, b)

    def train(self, data, labels):
        """
        k-NN is a lazy learner: training only stores the examples. Keep them
        in their original order: training example i is data[i], labels[i].
        """
        "*** YOUR CODE HERE ***"
        self.train_data = list(data)
        self.train_labels = list(labels)

    def neighbours(self, datum):
        """
        Returns the INDICES of the k training examples closest to datum,
        according to self.distance, nearest first. When two training examples
        are at the same distance, the one with the smaller index comes first.
        You may assume that 1 <= k <= the number of training examples.
        """
        "*** YOUR CODE HERE ***"
        distance_index_pairs = []
        for index, example in enumerate(self.train_data):
            distance_value = self.distance(datum, example)
            distance_index_pairs.append((distance_value, index))
        # sorting pairs breaks equal distances by smaller index
        distance_index_pairs.sort()
        nearest_indices = []
        for pair in distance_index_pairs[:self.k]:
            nearest_indices.append(pair[1])
        return nearest_indices

    def classify(self, datum):
        """
        Returns the label that appears most often among the k neighbours.
        If several labels tie for the most votes, return the one whose
        nearest neighbour is closest, i.e. the tied label that appears FIRST
        in the list returned by neighbours.
        """
        "*** YOUR CODE HERE ***"
        nearest_indices = self.neighbours(datum)
        # count the votes for each label
        votes = {}
        for index in nearest_indices:
            label = self.train_labels[index]
            votes[label] = votes.get(label, 0) + 1
        most_votes = max(votes.values())
        # first label in the neighbour list with the most votes wins a tie
        for index in nearest_indices:
            label = self.train_labels[index]
            if (votes[label] == most_votes):
                return label

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q3 and Q4: Naive Bayes for text
# ----------------------------------------------------------------------
class NaiveBayesClassifier:
    """
    Bernoulli Naive Bayes over tokens, with Laplace (add-k) smoothing
    (Lecture 12, the spam filter).

    A document is a list of tokens, but the classifier only looks at WHICH
    vocabulary tokens are present and which are absent. How often a token
    occurs does not matter: ['safe', 'safe', 'haven'] is the same as
    ['haven', 'safe']. Every token of the vocabulary is a feature with two
    values, present or absent.
    """

    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing      # the k of add-k smoothing (k > 0)

    # Q3 ---------------------------------------------------------------
    def train(self, documents, labels):
        """
        Q3: counts everything the classifier needs. Afterwards:
          self.labels      the sorted list of distinct labels
          self.vocabulary  the set of all tokens in the training documents
        and prior and likelihood below can answer from your counts.
        Count DOCUMENTS, not occurrences: a token that occurs three times in
        one document counts once for that document.
        """
        "*** YOUR CODE HERE ***"
        self.labels = sorted(set(labels))
        self.vocabulary = set()
        self.total_documents = len(documents)
        # how many documents each label has
        self.documents_per_label = {label: 0 for label in self.labels}
        # for each label how many documents contain each word
        self.documents_with_word = {label: {} for label in self.labels}

        for document, label in zip(documents, labels):
            self.documents_per_label[label] += 1
            # set so a repeated word counts once per document
            unique_words = set(document)
            for word in unique_words:
                self.vocabulary.add(word)
                word_counts = self.documents_with_word[label]
                word_counts[word] = word_counts.get(word, 0) + 1

    def prior(self, label):
        """
        Q3: P(label) = (number of training documents with this label)
                       / (number of training documents)
        """
        "*** YOUR CODE HERE ***"
        return self.documents_per_label[label] / self.total_documents

    def likelihood(self, token, label):
        """
        Q3: P(token is present | label), the probability that a document
        with this label contains the token, with add-k smoothing,
        k = self.smoothing:

            docsWith(token, label) + k
            --------------------------
               docs(label) + 2 * k

        docsWith(token, label): how many training documents with this label
        contain the token (at least once); docs(label): how many training
        documents have this label. The 2 is there because a token has two
        possible values, present and absent (with k = 1 this is the
        (count + 1) / (emails in class + 2) of the lecture).
        You only need to handle tokens that are in the vocabulary.
        """
        "*** YOUR CODE HERE ***"
        word_documents = self.documents_with_word[label].get(token, 0)
        label_documents = self.documents_per_label[label]
        # add k smoothing with 2k because a word is present or absent
        return (word_documents + self.smoothing) / (label_documents + 2 * self.smoothing)

    # Q4 ---------------------------------------------------------------
    def logJointProbabilities(self, document):
        """
        Q4: returns a dictionary {label: log P(label, document)} with one
        entry per label, where

            log P(label, document) = log P(label)
                + sum over EVERY token w of the vocabulary of
                      log P(w | label)        if w is in the document
                      log (1 - P(w | label))  if w is not in the document

        Absent tokens count too: they are evidence. A token that occurs
        twice in the document counts once. Tokens of the document that are
        not in the vocabulary are ignored. Use math.log: the product of
        |vocabulary| probabilities is 0.0 in floating point for a large
        vocabulary (underflow).
        """
        present_words = set(document) & self.vocabulary
        log_joint = {}
        for label in self.labels:
            total = math.log(self.prior(label))
            for word in self.vocabulary:
                word_probability = self.likelihood(word, label)
                if word in present_words:
                    total += math.log(word_probability)
                else:
                    # absent words count as evidence too
                    total += math.log(1 - word_probability)
            log_joint[label] = total
        return log_joint

    def classify(self, document):
        """
        Q4: the label with the highest log joint probability (ties: the first
        of them in self.labels).
        """

        log_joint = self.logJointProbabilities(document)
        best_label = self.labels[0]
        for label in self.labels:
            # strictly greater so the first label wins a tie
            if log_joint[label] > log_joint[best_label]:
                best_label = label
        return best_label

    def posteriors(self, document):
        """
        Q4: returns {label: P(label | document)}. The values must add up to 1.
        Compute them from the log joint probabilities without underflow:
        util.logSumExp will help.
        """

        log_joint = self.logJointProbabilities(document)
        # logSumExp avoids underflow
        log_total = util.logSumExp(list(log_joint.values()))
        result = {}
        for label in self.labels:
            result[label] = math.exp(log_joint[label] - log_total)
        return result
        
    def classifyAll(self, documents):
        return [self.classify(d) for d in documents]
