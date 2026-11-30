import struct
from dataclasses import dataclass
import numpy as np

from constants import (
    ALL_BLOCK_SIZES,
    CHROMINANCE_QTABLE,
    LUMINANCE_QTABLE,
    chroma_size_bounds,
    get_zigzag_indices,
    scale_qtable,
)
from color_and_dct import (
    dct2,
    downsample_420,
    idct2,
    pad_to_multiple,
    rgb_to_ycbcr,
    upsample_420,
    ycbcr_to_rgb,
)
from entropy import (
    BitReader,
    decode_channel_blocks,
    encode_channel_blocks,
    encode_split_flags,
    estimate_block_bits,
)

MAGIC = b"JPQT"


@dataclass
class CompressionResult:
    name: str
    quality: int
    min_block_size: int
    max_block_size: int
    is_adaptive: bool
    original_shape: tuple[int, int, int]
    payload: bytes
    reconstructed: np.ndarray
    total_bytes: int
    total_bits: int
    bpp: float
    compression_ratio: float
    psnr_db: float
    mse: float
    y_block_size_map: np.ndarray              # (H, W) uint8 med valgt blokkstørrelse per piksel
    y_block_list: list[tuple[int, int, int]]  # Liste av (r, c, size) løvblokker i Y
    y_size_area_pct: dict[int, float]         # Prosentvis areal per blokkstørrelse (4, 8, 16, 32)
    roundtrip_verified: bool


def _prepare_size_tables(base_q8: np.ndarray, quality: int, sizes: tuple[int, ...]):
    """Forhåndsberegner kvantiseringstabeller, zigzag-indekser og felles RDO-lambda per blokkstørrelse."""
    tables = {}
    q8 = scale_qtable(base_q8, quality, block_size=8)
    q_eff = float(np.mean(q8[:4, :4]))
    base_lambda = 0.134 * (q_eff ** 2)

    for n in sizes:
        qn = scale_qtable(base_q8, quality, block_size=n)
        qn_inv = 1.0 / qn
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        tables[n] = (qn, qn_inv, zz_idx, inv_zz_idx, base_lambda)
    return tables


def _encode_leaf_candidate(
    block: np.ndarray,
    n: int,
    tables: dict,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Koder én N x N kandidatblokk med 2D DCT-II og standard kvantisering
    og returnerer (RDO-kostnad, kvantisert zigzag-vektor, rekonstruert blokk).
    """
    qn, qn_inv, zz_idx, inv_zz_idx, rdo_lambda = tables[n]

    shifted = block - 128.0
    coeffs = dct2(shifted)
    q_block = np.rint(coeffs * qn_inv).astype(np.int32)
    q_flat = q_block.ravel()[zz_idx]
    q_flat[0] = np.clip(q_flat[0], -32767, 32767)
    q_flat[1:] = np.clip(q_flat[1:], -16383, 16383)

    deq = q_flat[inv_zz_idx].reshape(n, n) * qn
    diff = coeffs - deq
    # Parsevals teorem: DCT-domene SSE == pikseldomene SSE
    distortion = float(np.sum(diff * diff))
    est_bits = estimate_block_bits(q_flat)
    cost = distortion + rdo_lambda * est_bits

    recon_blk = np.clip(idct2(deq) + 128.0, 0.0, 255.0)
    return cost, q_flat, recon_blk


def _encode_channel_quadtree(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
) -> tuple[bytes, np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """
    Koder én kanal med adaptiv RDO-kvadtrepartisjonering mellom min_bs og max_bs
    (blanding av 4x4, 8x8, 16x16 og 32x32 i ulike deler av bildet).
    Ved min_bs == max_bs kjøres fast blokkstørrelse (0 splittflagg).
    """
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    tables = _prepare_size_tables(base_q8, quality, allowed_sizes)
    base_lambda = tables[min_bs][4]

    recon = np.zeros((h, w), dtype=np.float64)
    size_map = np.zeros((h, w), dtype=np.uint8)
    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    leaf_coords: list[tuple[int, int, int]] = []
    split_flags: list[int] = []

    def _solve_node(r: int, c: int, n: int):
        """Nedenfra-og-opp dynamisk programmering for eksakt RDO-optimalt kvadtre."""
        blk = channel[r : r + n, c : c + n]
        single_cost, q_flat, recon_blk = _encode_leaf_candidate(blk, n, tables)
        if n == min_bs:
            return single_cost, [], [(r, c, n, q_flat, recon_blk)]

        keep_cost = single_cost + base_lambda * 1.0

        half = n // 2
        c00, f00, l00 = _solve_node(r, c, half)
        c01, f01, l01 = _solve_node(r, c + half, half)
        c10, f10, l10 = _solve_node(r + half, c, half)
        c11, f11, l11 = _solve_node(r + half, c + half, half)
        split_cost = c00 + c01 + c10 + c11 + base_lambda * 1.0

        if keep_cost <= split_cost:
            return keep_cost, [0], [(r, c, n, q_flat, recon_blk)]
        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    for r in range(0, h, max_bs):
        for c in range(0, w, max_bs):
            _, node_flags, node_leaves = _solve_node(r, c, max_bs)
            split_flags.extend(node_flags)
            for lr, lc, lsz, q_flat, recon_blk in node_leaves:
                recon[lr : lr + lsz, lc : lc + lsz] = recon_blk
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(q_flat)
                leaf_coords.append((lr, lc, lsz))

    flag_bytes = encode_split_flags(split_flags)
    parts = [struct.pack("<I", len(flag_bytes)), flag_bytes]
    for s in allowed_sizes:
        blk_list = leaves_by_size[s]
        count = len(blk_list)
        if count > 0:
            arr = np.stack(blk_list, axis=0)
            c_bytes = encode_channel_blocks(arr, use_dc_dpcm=True)
        else:
            c_bytes = b""
        parts.append(struct.pack("<II", count, len(c_bytes)))
        parts.append(c_bytes)

    return b"".join(parts), recon, size_map, leaf_coords


def _decode_channel_quadtree(
    data: bytes,
    shape: tuple[int, int],
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
) -> np.ndarray:
    """Dekoder én kanal fra kvadtre-bytestrømmen tilbake til eksakt rekonstruksjon."""
    h, w = shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    tables = _prepare_size_tables(base_q8, quality, allowed_sizes)

    (flag_len,) = struct.unpack_from("<I", data, 0)
    offset = 4
    flag_bytes = data[offset : offset + flag_len]
    offset += flag_len

    leaf_layout: list[tuple[int, int, int]] = []
    reader = BitReader(flag_bytes, 0) if flag_len > 0 else None

    def _walk_tree(r: int, c: int, n: int):
        if n == min_bs:
            leaf_layout.append((r, c, n))
            return
        split = reader.read_bit()
        if split == 0:
            leaf_layout.append((r, c, n))
        else:
            half = n // 2
            _walk_tree(r, c, half)
            _walk_tree(r, c + half, half)
            _walk_tree(r + half, c, half)
            _walk_tree(r + half, c + half, half)

    for r in range(0, h, max_bs):
        for c in range(0, w, max_bs):
            _walk_tree(r, c, max_bs)

    decoded_by_size: dict[int, np.ndarray] = {}
    cursors: dict[int, int] = {}
    for s in allowed_sizes:
        count, c_len = struct.unpack_from("<II", data, offset)
        offset += 8
        c_bytes = data[offset : offset + c_len]
        offset += c_len
        decoded_by_size[s] = decode_channel_blocks(c_bytes, count, block_len=s * s, use_dc_dpcm=True)
        cursors[s] = 0

    recon = np.zeros((h, w), dtype=np.float64)
    for lr, lc, lsz in leaf_layout:
        qn, _, _, inv_zz_idx, _ = tables[lsz]
        zz_vec = decoded_by_size[lsz][cursors[lsz]]
        cursors[lsz] += 1
        deq = zz_vec[inv_zz_idx].reshape(lsz, lsz) * qn
        recon[lr : lr + lsz, lc : lc + lsz] = np.clip(idct2(deq) + 128.0, 0.0, 255.0)

    return recon


def decode_payload(payload: bytes) -> np.ndarray:
    """Full dekoding fra binærformat (JPQT) tilbake til RGB uint8."""
    hdr_fmt = "<4sHHHHBBBBB"
    magic, orig_h, orig_w, pad_h, pad_w, quality, y_min, y_max, c_min, c_max = struct.unpack_from(
        hdr_fmt, payload, 0
    )
    if magic != MAGIC:
        raise ValueError("Ugyldig filheader for JPQT-strøm.")
    offset = struct.calcsize(hdr_fmt)

    specs = [
        ((pad_h, pad_w), LUMINANCE_QTABLE, y_min, y_max),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max),
    ]
    channels = []
    for shp, base_q, mn, mx in specs:
        (ch_len,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        ch_bytes = payload[offset : offset + ch_len]
        offset += ch_len
        channels.append(_decode_channel_quadtree(ch_bytes, shp, base_q, quality, mn, mx))

    y_rec = channels[0]
    cb_rec = upsample_420(channels[1])
    cr_rec = upsample_420(channels[2])
    rgb_pad = ycbcr_to_rgb(y_rec, cb_rec, cr_rec)
    return rgb_pad[:orig_h, :orig_w]


def compute_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def format_config_name(min_bs: int, max_bs: int) -> str:
    if min_bs == max_bs:
        if min_bs == 8:
            return "Baseline JPEG (Fast 8×8)"
        return f"Fast {min_bs}×{min_bs}"
    return f"Adaptiv ({min_bs}×{min_bs}–{max_bs}×{max_bs})"


def compress_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 8,
    max_block_size: int = 32,
) -> CompressionResult:
    """
    Komprimerer bilde med fast eller adaptiv blandet blokkstørrelse (kvadtre),
    dekoder og verifiserer bit-eksakt likhet.
    """
    y_min = int(min_block_size)
    y_max = int(max_block_size)
    if y_min not in ALL_BLOCK_SIZES or y_max not in ALL_BLOCK_SIZES or y_min > y_max:
        raise ValueError(f"Ugyldig blokkstørrelsesintervall: {y_min}..{y_max}")

    c_min, c_max = chroma_size_bounds(y_min, y_max)
    pad_mult = max(y_max, 2 * c_max)

    orig_h, orig_w = rgb.shape[:2]
    padded = pad_to_multiple(rgb, pad_mult)
    pad_h, pad_w = padded.shape[:2]

    y, cb, cr = rgb_to_ycbcr(padded)
    cb_sub = downsample_420(cb)
    cr_sub = downsample_420(cr)

    y_bytes, y_rec_enc, y_size_map, y_leaves = _encode_channel_quadtree(
        y, LUMINANCE_QTABLE, quality, y_min, y_max
    )
    cb_bytes, cb_rec_enc, _, _ = _encode_channel_quadtree(
        cb_sub, CHROMINANCE_QTABLE, quality, c_min, c_max
    )
    cr_bytes, cr_rec_enc, _, _ = _encode_channel_quadtree(
        cr_sub, CHROMINANCE_QTABLE, quality, c_min, c_max
    )

    header = struct.pack(
        "<4sHHHHBBBBB",
        MAGIC,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        quality,
        y_min,
        y_max,
        c_min,
        c_max,
    )
    parts = [header]
    for ch_bytes in (y_bytes, cb_bytes, cr_bytes):
        parts.append(struct.pack("<I", len(ch_bytes)))
        parts.append(ch_bytes)
    payload = b"".join(parts)

    rgb_enc = ycbcr_to_rgb(y_rec_enc, upsample_420(cb_rec_enc), upsample_420(cr_rec_enc))[:orig_h, :orig_w]
    rgb_dec = decode_payload(payload)
    verified = bool(np.array_equal(rgb_enc, rgb_dec))

    mse, psnr = compute_metrics(rgb, rgb_dec)
    total_bytes = len(payload)
    total_bits = total_bytes * 8
    raw_bytes = orig_h * orig_w * 3

    cropped_size_map = y_size_map[:orig_h, :orig_w]
    total_px = float(orig_h * orig_w)
    area_pct = {
        s: float(np.sum(cropped_size_map == s) * 100.0 / total_px) for s in ALL_BLOCK_SIZES
    }

    return CompressionResult(
        name=format_config_name(y_min, y_max),
        quality=quality,
        min_block_size=y_min,
        max_block_size=y_max,
        is_adaptive=(y_min < y_max),
        original_shape=rgb.shape,
        payload=payload,
        reconstructed=rgb_dec,
        total_bytes=total_bytes,
        total_bits=total_bits,
        bpp=total_bits / total_px,
        compression_ratio=raw_bytes / total_bytes,
        psnr_db=psnr,
        mse=mse,
        y_block_size_map=cropped_size_map,
        y_block_list=y_leaves,
        y_size_area_pct=area_pct,
        roundtrip_verified=verified,
    )
