#!/usr/bin/env python3

import argparse
from collections import deque
import numpy as np
import sys
import os
from PIL import Image

def bits_to_num_bytes(bitsize: int) -> int:
    return x_t(1) << x_t(max(0, int(bitsize - 1).bit_length() - 3))


x_t = np.uint64
x_size = np.dtype(x_t).itemsize * 8
x_bytes = bits_to_num_bytes(x_size)


def cdf_read(cdffile):
    f = open(cdffile)
    symbols_present = np.array(f.readline().split())
    normalized = np.array(f.readline().split())
    return symbols_present.astype(x_t), normalized.astype(x_t)


# Could be optimized with a better cdf data structure
def cdf_lookup_code(code, cdf):
    # Special code that signifies end of stream
    if code == 0:
        return None
    cumulative = 1
    code -= 1

    for sym, prob in zip(*cdf):
        if code < prob:
            return sym, prob, cumulative
        else:
            code -= prob
            cumulative += prob
    print('Unexpected code', code, file=sys.stderr)
    return None


# Could be optimized with a better cdf data structure
def cdf_lookup_symbol(symbol, cdf):
    cumulative = 1
    for sym, prob in zip(*cdf):
        if sym == symbol:
            return cumulative, prob
        else:
            cumulative += prob
    return None


def decode(code, cdf, range_bits, bits_renorm):
    range_mask = (x_t(1) << range_bits) - 1
    lower_bound = x_t(1) << x_t(x_size - range_bits)

    code_stream = iter(code)
    symbols = []
    x = x_t(next(code_stream))

    while True:
        try:
            while x < lower_bound:
                c = next(code_stream)
                x = (x_t(x) << bits_renorm) | x_t(c)
        except StopIteration:
            print('Unexpected end of stream', file=sys.stderr)
            break

        k = cdf_lookup_code(x_t(x) & x_t(range_mask), cdf)
        if k is None:
            break
        s, Fs, Bs = k
        x = Fs * (x_t(x) >> range_bits) + (x_t(x) & x_t(range_mask)) - Bs
        symbols.append(s)

    try:
        next(code_stream)
        print('Encoded stream not fully consumed', file=sys.stderr)
    except StopIteration:
        pass

    return np.array(symbols)


def main():
    range_bits = x_t(32)
    bits_renorm = x_t(16)

    # Input symbols
    rootpath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    obrazyfolder = rootpath+"\\obrazy_testowe"
    inputfolder = rootpath+"\\output"
    outputfolder = rootpath+"\\output-decoded"
    check = 0
    cdf = cdf_read("cdf.txt")

    for file in os.listdir(inputfolder):
        data_in = np.fromfile(inputfolder+'\\'+file, 'H')

        original = np.fromfile(obrazyfolder + '\\' + file, 'u1')
        # encoded = encode(data_in, cdf, range_bits, bits_renorm)
        decoded = decode(data_in, cdf, range_bits, bits_renorm)
        decoded = decoded.astype(np.uint8)

        if outputfolder == "":
            sys.stdout.buffer.write(decoded.tobytes())
        else:
            decoded.tofile(outputfolder + '\\' + file)

        if check:
            decoded2 = np.fromfile(outputfolder + '\\' + file, 'u1')
            if not np.array_equal(decoded2, original):
                print('Output check failed', file=sys.stderr)
                exit(1)
        print("Obraz "+file+" odkodowany")


if (__name__ == '__main__'):
    main()
