import math
import json
import torch
import pickle
import numpy as np
import seaborn as sns
from tqdm import tqdm
import matplotlib as mpl
from typing import List
import matplotlib.pyplot as plt
from collections import OrderedDict
from collections import Counter


def cumulative_threshold_method(triples, triple_num=100):
    triples_l = list(OrderedDict.fromkeys((h, r, t, s) for h, r, t, s in triples))
    triples_l = triples_l[:triple_num]
    scores = [t[3] for t in triples_l]
    scores = np.array(scores)
    total_score = scores.sum()
    scores = scores / total_score
    scores_cumu = np.cumsum(scores)
    threshold_index = np.searchsorted(scores_cumu, 0.95) + 1
    return threshold_index

def gini_method(triples, triple_num=100):
    triples_l = list(OrderedDict.fromkeys((h, r, t, s) for h, r, t, s in triples))
    triples_l = triples_l[:triple_num]
    scores = [t[3] for t in triples_l]
    if not scores:
        return 0
    n = len(scores)
    sorted_scores = sorted(scores) 
    total_sum = sum(sorted_scores)
    gini_numerator = sum((2 * (j + 1) - n - 1) * sorted_scores[j] for j in range(n))
    gini = gini_numerator / (n * total_sum)
    return gini

def entropy_method(triples, triple_num=100):
    triples_l = list(OrderedDict.fromkeys((h, r, t, s) for h, r, t, s in triples))
    triples_l = triples_l[:triple_num]
    scores = [t[3] for t in triples_l]
    if not scores:
        return 0
    scores = np.array(scores)
    total_sum = sum(scores)
    probabilities = [score / total_sum for score in scores]
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy

def avg_method(triples, triple_num=100):
    triples_l = list(OrderedDict.fromkeys((h, r, t, s) for h, r, t, s in triples))
    triples_l = triples_l[:triple_num]
    scores = [t[3] for t in triples_l]
    scores = np.array(scores)
    normalized_scores = scores / np.sum(scores)
    mean_score = np.mean(normalized_scores)
    above_mean_count = np.sum(normalized_scores >= mean_score)
    return above_mean_count

def generate_sampled_keys(values, method_name, num_points=10):
    min_val = min(values)
    max_val = max(values)
    percentiles = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    sampled_keys = [np.percentile(values, p) for p in percentiles]
    return sampled_keys