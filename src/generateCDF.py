#!/usr/bin/env python3

import argparse
from collections import deque
import numpy as np
import sys
import os


x_t = np.uint64


def cdf_init(totallength, range_bits,occurences):

    # Renormalize so that the sum is 1 << range_bits
    symbols_present = np.nonzero(occurences)[0]
    occurences = occurences[symbols_present]

    # Reserve some codes for unlikely symbols and stop
    mul = (x_t(1) << range_bits) - len(occurences) - 1
    if mul < 0:
        return None
    normalized, remainder = np.divmod(occurences * mul, totallength)

    # Make sure smallest probabilities don't get rounded away
    normalized += 1

    # Round up the ranges with highest remainders to reach target sum
    round_up = (x_t(1) << range_bits) - normalized.sum() - 1
    rem_indices = np.argsort(remainder)
    normalized[rem_indices[int(len(rem_indices) - round_up):]] += 1

    norm_indices = np.argsort(normalized)[::-1]
    normalized = normalized[norm_indices]
    symbols_present = symbols_present[norm_indices]

    return symbols_present, normalized.astype(x_t)


def main():
    range_bits = x_t(32)

    # Input symbols
    rootpath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inputfolder = rootpath+"\\obrazy_testowe"

    cdf = np.array([])
    occurences = np.zeros((256,), np.uint64)
    totallength = 0

    for file in os.listdir(inputfolder):
        data_in = np.fromfile(inputfolder+'\\'+file, 'u1')
        for s in data_in:
            occurences[s] += 1
        totallength += len(data_in)
    cdf = cdf_init(totallength, range_bits,occurences)

    outputfile = open("cdf.txt", "w")
    for line in cdf:
        outputfile.write(" ".join(line.astype(str))+'\n')
    outputfile.close()


if __name__ == '__main__':
    main()
