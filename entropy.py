import heapq
import struct
from collections import Counter
import numpy as np


class BitWriter:
    """Pakker vilkårlige bitsekvenser til bytes."""

    def __init__(self):
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bits(self, value: int, length: int) -> None:
        if length == 0:
            return
        self._acc = (self._acc << length) | (value & ((1 << length) - 1))
        self._nbits += length
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1

    def get_bytes(self) -> bytes:
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class BitReader:
    """Leser enkeltbiter og heltall fra en bytestrøm."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._acc = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            self._acc = self._data[self._pos]
            self._pos += 1
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def read_bits(self, length: int) -> int:
        if length == 0:
            return 0
        while self._nbits < length:
            self._acc = (self._acc << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= length
        val = (self._acc >> self._nbits) & ((1 << length) - 1)
        self._acc &= (1 << self._nbits) - 1
        return val


def build_canonical_huffman(freqs: Counter) -> dict[int, tuple[int, int]]:
    """Bygg kanonisk Huffman-kodebok: symbol -> (kode, bitlengde)."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        sym = next(iter(freqs))
        return {sym: (0, 1)}

    heap = []
    uid = 0
    for sym, freq in freqs.items():
        heapq.heappush(heap, (freq, uid, sym))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    lengths: dict[int, int] = {}

    def _walk(node, depth: int):
        if isinstance(node, int):
            lengths[node] = depth
        else:
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)

    _walk(heap[0][2], 0)

    sorted_syms = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in sorted_syms:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    return codebook


def build_decode_tree(codebook: dict[int, tuple[int, int]]) -> dict:
    root: dict = {}
    for sym, (code, length) in codebook.items():
        node = root
        for shift in range(length - 1, -1, -1):
            bit = (code >> shift) & 1
            if shift == 0:
                node[bit] = sym
            else:
                node = node.setdefault(bit, {})
    return root


def _serialize_codebook(codebook: dict[int, tuple[int, int]]) -> bytes:
    """Lagre kanonisk kodebok kompakt (symbol, bitlengde) som tilsvarer DHT."""
    out = bytearray(struct.pack("<H", len(codebook)))
    for sym, (_, length) in codebook.items():
        out.extend(struct.pack("<BB", sym, length))
    return bytes(out)


def _deserialize_codebook(data: bytes, offset: int) -> tuple[dict, int]:
    (count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    entries = []
    for _ in range(count):
        sym, length = struct.unpack_from("<BB", data, offset)
        offset += 2
        entries.append((sym, length))

    entries.sort(key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in entries:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    return build_decode_tree(codebook), offset


def _decode_symbol(reader: BitReader, tree: dict) -> int:
    node = tree
    while isinstance(node, dict):
        node = node[reader.read_bit()]
    return node


def vli_encode(val: int) -> tuple[int, int]:
    """JPEG Variable Length Integer (kategori, tilleggsbit)."""
    if val == 0:
        return 0, 0
    mag = abs(val)
    cat = mag.bit_length()
    bits = val if val > 0 else val + (1 << cat) - 1
    return cat, bits


def vli_decode(cat: int, bits: int) -> int:
    if cat == 0:
        return 0
    if bits < (1 << (cat - 1)):
        return bits - ((1 << cat) - 1)
    return bits


def estimate_block_bits(q_zz: np.ndarray, dc_ref: int = 0) -> float:
    """Rask bit-estimator for RDO-blokkstørrelsesvalg (DC-DPCM + AC RLE + VLI)."""
    block_len = q_zz.shape[0]
    dc_diff = int(q_zz[0]) - dc_ref
    bits = 3.0 + (dc_diff if dc_diff >= 0 else -dc_diff).bit_length()
    ac = q_zz[1:]
    nz_pos = np.flatnonzero(ac)
    if nz_pos.size == 0:
        return bits + 2.0  # Kun EOB

    prev = -1
    for p in nz_pos.tolist():
        run = p - prev - 1
        prev = p
        if run >= 16:
            zrl = run // 16
            bits += 10.5 * zrl
            run -= 16 * zrl
        val = int(ac[p])
        cat = (val if val >= 0 else -val).bit_length()
        bits += 2.6 + 0.45 * run + 1.65 * cat

    if int(nz_pos[-1]) < block_len - 2:
        bits += 2.0  # EOB-symbol
    return bits


def encode_channel_blocks(zigzag_blocks: np.ndarray, use_dc_dpcm: bool = True) -> bytes:
    """
    Koder (N, L) kvantiserte zigzag-blokker (L = block_size^2) til komplett
    bytestrøm med kanonisk Huffman (DC + AC), ZRL (0xF0) og EOB (0x00).
    """
    if len(zigzag_blocks) == 0:
        return b""
    block_len = int(zigzag_blocks.shape[1])
    dc_tokens: list[tuple[int, int]] = []
    ac_tokens: list[tuple[int, int, int]] = []
    dc_freqs = Counter()
    ac_freqs = Counter()

    prev_dc = 0
    for block in zigzag_blocks:
        raw_dc = int(block[0])
        dc_val = (raw_dc - prev_dc) if use_dc_dpcm else raw_dc
        dc_val = max(-32767, min(32767, dc_val))
        prev_dc = (prev_dc + dc_val) if use_dc_dpcm else raw_dc
        cat, extra = vli_encode(dc_val)
        dc_tokens.append((cat, extra))
        dc_freqs[cat] += 1

        ac = block[1:]
        nz_pos = np.flatnonzero(ac)
        prev = -1
        for p in nz_pos.tolist():
            run = p - prev - 1
            prev = p
            val = int(ac[p])
            val = max(-16383, min(16383, val))
            while run >= 16:
                ac_tokens.append((0xF0, 0, 0))
                ac_freqs[0xF0] += 1
                run -= 16
            c_ac, e_ac = vli_encode(val)
            sym = (run << 4) | c_ac
            ac_tokens.append((sym, c_ac, e_ac))
            ac_freqs[sym] += 1

        if nz_pos.size == 0 or int(nz_pos[-1]) < block_len - 2:
            ac_tokens.append((0x00, 0, 0))
            ac_freqs[0x00] += 1

    dc_book = build_canonical_huffman(dc_freqs)
    ac_book = build_canonical_huffman(ac_freqs)

    writer = BitWriter()
    ac_idx = 0
    n_blocks = len(zigzag_blocks)
    for b in range(n_blocks):
        dc_cat, dc_extra = dc_tokens[b]
        code, clen = dc_book[dc_cat]
        writer.write_bits(code, clen)
        writer.write_bits(dc_extra, dc_cat)

        coeff_pos = 1
        while coeff_pos < block_len:
            sym, c_ac, e_ac = ac_tokens[ac_idx]
            ac_idx += 1
            code, clen = ac_book[sym]
            writer.write_bits(code, clen)
            if sym == 0x00:
                break
            elif sym == 0xF0:
                coeff_pos += 16
            else:
                writer.write_bits(e_ac, c_ac)
                coeff_pos += (sym >> 4) + 1

    header = _serialize_codebook(dc_book) + _serialize_codebook(ac_book)
    return header + writer.get_bytes()


def decode_channel_blocks(
    data: bytes,
    num_blocks: int,
    block_len: int = 64,
    use_dc_dpcm: bool = True,
) -> np.ndarray:
    """Dekoder bytestrømmen tilbake til eksakte (N, L) kvantiserte zigzag-blokker."""
    if num_blocks == 0:
        return np.zeros((0, block_len), dtype=np.int32)
    dc_tree, offset = _deserialize_codebook(data, 0)
    ac_tree, offset = _deserialize_codebook(data, offset)

    reader = BitReader(data, offset)
    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        dc_cat = _decode_symbol(reader, dc_tree)
        dc_extra = reader.read_bits(dc_cat)
        dc_val = vli_decode(dc_cat, dc_extra)
        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        while pos < block_len:
            sym = _decode_symbol(reader, ac_tree)
            if sym == 0x00:
                break
            elif sym == 0xF0:
                pos += 16
            else:
                run = sym >> 4
                cat = sym & 0x0F
                extra = reader.read_bits(cat)
                pos += run
                blocks[b, pos] = vli_decode(cat, extra)
                pos += 1

    return blocks


def encode_split_flags(flags: list[int]) -> bytes:
    """Pakker kvadtre-splittflagg (0=behold blokk, 1=splitt i 4) kompakt som 1 bit per node."""
    if not flags:
        return b""
    writer = BitWriter()
    for f in flags:
        writer.write_bits(1 if f else 0, 1)
    return writer.get_bytes()
