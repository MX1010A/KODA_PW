#!/usr/bin/env python3

import argparse
from collections import deque
import numpy as np
import sys


def bits_to_num_bytes(bitsize: int) -> int:
    return 1 << (max(0, (bitsize - 1).bit_length() - 3))


x_t = np.uint64
x_size = np.dtype(x_t).itemsize * 8
x_bytes = bits_to_num_bytes(x_size)


def cdf_init(symbols, range_bits):
    # Calculate ranges based on symbol occurences
    occurences = np.zeros((256,), np.uint64)

    for s in symbols:
        occurences[s] += 1

    # Renormalize so that the sum is 1 << range_bits
    symbols_present = np.nonzero(occurences)[0]
    occurences = occurences[symbols_present]

    # Reserve some codes for unlikely symbols and stop
    mul = (1 << range_bits) - len(occurences) - 1
    if mul < 0:
        return None
    normalized, remainder = np.divmod(occurences * mul, len(symbols))

    # Make sure smallest probabilities don't get rounded away
    normalized += 1

    # Round up the ranges with highest remainders to reach target sum
    round_up = (1 << range_bits) - normalized.sum() - 1
    rem_indices = np.argsort(remainder)
    normalized[rem_indices[(len(rem_indices) - round_up):]] += 1

    norm_indices = np.argsort(normalized)[::-1]
    normalized = normalized[norm_indices]
    symbols_present = symbols_present[norm_indices]
    
    return symbols_present, normalized.astype(x_t)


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
    output_mask = (1 << bits_renorm) - 1
    lower_bound = 1 << (x_size - range_bits)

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
        next_x = (div << range_bits) + rem + Bs

        if (next_x >> bits_renorm) >= lower_bound:
            result.appendleft(x & output_mask)
            x = x >> bits_renorm
        else:
            x = next_x
            try:
                s = next(symbol_stream)
            except StopIteration:
                break

    while x != 0:
        result.appendleft(x & output_mask)
        x = x >> bits_renorm

    return np.array(result, f'<u{bits_to_num_bytes(bits_renorm)}')


def decode(code, cdf, range_bits, bits_renorm):
    range_mask = (1 << range_bits) - 1
    lower_bound = 1 << (x_size - range_bits)

    code_stream = iter(code)
    symbols = []
    x = x_t(next(code_stream))

    while True:
        try:
            while x < lower_bound:
                c = next(code_stream)
                x = (x << bits_renorm) | x_t(c)
        except StopIteration:
            print('Unexpected end of stream', file=sys.stderr)
            break

        k = cdf_lookup_code(x & range_mask, cdf)
        if k is None:
            break
        s, Fs, Bs = k
        x = Fs * (x >> range_bits) + (x & range_mask) - Bs
        symbols.append(s)
    
    try:
        next(code_stream)
        print('Encoded stream not fully consumed', file=sys.stderr)
    except StopIteration:
        pass
    
    return symbols


def main():
    parser = argparse.ArgumentParser(
        prog='AnsCoder',
        description='Encodes specified file using rANS.')
    parser.add_argument('input', help='input file')
    parser.add_argument('-o', '--output', help='output to file instead if stdout')
    parser.add_argument('-r', '--range_bits', default='32', help='use this many bits for CDF indexing')
    parser.add_argument('-b', '--bits_renorm', default='16', help='output this many bits at once')
    parser.add_argument('-c', '--check', action='store_true', help='check that decoded data matches input')
    parser.add_argument('-i', '--info', action='store_true', help='compression ratio information')
    args = parser.parse_args()
    range_bits = int(args.range_bits)
    bits_renorm = int(args.bits_renorm)

    # Input symbols
    data_in = np.fromfile(args.input, 'u1')

    cdf = cdf_init(data_in, range_bits)

    encoded = encode(data_in, cdf, range_bits, bits_renorm)

    if args.output is None:
        sys.stdout.buffer.write(encoded.tobytes())
    else:
        encoded.tofile(args.output)

    if args.info:
        print(f'compression ratio {data_in.nbytes / encoded.nbytes} ({data_in.nbytes} -> {encoded.nbytes})', file=sys.stderr)

    if args.check:
        decoded = decode(encoded, cdf, range_bits, bits_renorm)
        if not np.array_equal(decoded, data_in):
            print('Output check failed', file=sys.stderr)
            exit(1)


if (__name__ == '__main__'):
    main()
