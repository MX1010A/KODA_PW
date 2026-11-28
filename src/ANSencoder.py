#!/usr/bin/env python3

import argparse
from collections import deque
import numpy as np
import sys
import os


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


def encode(symbols, cdf, range_bits, bits_renorm):
    output_mask = (x_t(1) << bits_renorm) - 1
    lower_bound = x_t(1) << x_t(x_size - range_bits)

    # A container that supports pushing to the front
    # is needed to reverse the stream
    result = deque([])
    # Iterate symbols in reverse so that
    # the decoder has an easier job
    symbol_stream = iter(symbols[::-1])
    x = x_t(lower_bound)

    s = next(symbol_stream)
    while True:
        Bs, Fs = cdf_lookup_symbol(s, cdf)
        div, rem = divmod(x, Fs)
        next_x = (x_t(div) << range_bits) + rem + Bs

        if (x_t(next_x) >> bits_renorm) >= lower_bound:
            result.appendleft(x_t(x) & x_t(output_mask))
            x = x_t(x) >> bits_renorm
        else:
            x = next_x
            try:
                s = next(symbol_stream)
            except StopIteration:
                break

    while x != 0:
        result.appendleft(x_t(x) & x_t(output_mask))
        x = x_t(x) >> bits_renorm

    return np.array(result, f'<u{bits_to_num_bytes(bits_renorm)}')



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
    inputfolder = rootpath+"\\obrazy_testowe"
    outputfolder = rootpath+"\\output"
    info = 1
    check = 0
    cdf = cdf_read("cdf.txt")

    for file in os.listdir(inputfolder):
        data_in = np.fromfile(inputfolder+'\\'+file, 'u1')

        encoded = encode(data_in, cdf, range_bits, bits_renorm)

        if outputfolder == "":
            sys.stdout.buffer.write(encoded.tobytes())
        else:
            encoded.tofile(outputfolder+'\\'+file)

        # saved = np.fromfile(outputfolder+'\\'+file, 'H')
        # if not np.array_equal(saved, encoded):
        #     print('Output check failed', file=sys.stderr)
        #     exit(1)

        if check:
            print('Checking file '+file)
            decoded = decode(encoded, cdf, range_bits, bits_renorm)
            if not np.array_equal(decoded, data_in):
                print('decoded(code) != data_in')
                exit(1)
            else:
                encoded2 = np.fromfile(outputfolder+'\\'+file, 'H')
                decoded2 = decode(encoded2, cdf, range_bits, bits_renorm)
                if not np.array_equal(encoded, encoded2):
                    print('encoded != encoded(file)')
                    exit(1)
                elif not np.array_equal(decoded, decoded2):
                    print('decoded(code) != decoded(file)')
                    exit(1)
                elif not np.array_equal(data_in, decoded2):
                    print('data_in != decoded(file)')
                    exit(1)



        if info:
            print(f'compression ratio {data_in.nbytes / encoded.nbytes} ({data_in.nbytes} -> {encoded.nbytes})',
                  file=sys.stderr)


if (__name__ == '__main__'):
    main()
