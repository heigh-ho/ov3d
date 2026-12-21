from __future__ import annotations

import contextlib
import copy
import ctypes
import fcntl
import functools
import itertools
import math
import os
import sys
import tempfile
import threading
import time
import types
import warnings
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from .. import _core
from ..config import cpu_yoloe_params, device_cache_root
from ..data.labels import get_vocabulary
from ..data.prompts import class_prompts
from ..runtime.cache import atomic_write, canonical_json, checkpoint_sha256, sha256_bytes, sha256_file
from ..runtime.workers import cpu_streams, physical_cores
from ..types import PackedPredictions
from ._common import checkpoint_path, device_scope


try:
    import triton
    import triton.language as tl

    warnings.filterwarnings("ignore", message="TRITON_DEFAULT_FP_FUSION is unset",
                            category=UserWarning, module="triton\\.knobs")

    @triton.jit(do_not_specialize=(
        "stride_cm", "stride_pb", "stride_py", "stride_px", "stride_bm", "stride_pm",
        "grid_h", "grid_w", "row_bytes", "mask_logit",
        "scale_y", "bias_y", "lo_y", "hi_y", "x_off", "clamp_lo_x", "clamp_hi_x",
    ))
    def _decode_crop_pack_4x_kernel(
        coeff_ptr, protos_ptr, image_ptr, boxes_ptr, packed_ptr, nonempty_ptr,
        stride_cm, stride_pb, stride_py, stride_px, stride_bm, stride_pm,
        grid_h, grid_w, row_bytes,
        mask_logit,
        scale_y, bias_y, lo_y, hi_y,
        x_off, clamp_lo_x, clamp_hi_x,
        K: tl.constexpr,
        TILE_H: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Fused prototype matmul + exact 4x bilinear upsample + logit threshold + box crop + MSB bit-pack."""
        m = tl.program_id(0)
        ty = tl.program_id(1)
        bx1 = tl.load(boxes_ptr + m * stride_bm + 0)
        by1 = tl.load(boxes_ptr + m * stride_bm + 1)
        bx2 = tl.load(boxes_ptr + m * stride_bm + 2)
        by2 = tl.load(boxes_ptr + m * stride_bm + 3)

        # Integer pixels satisfy p >= lo and p < hi  <=>  ceil(lo) <= p < ceil(hi).
        y_lo = tl.maximum(ty * TILE_H, tl.extra.cuda.libdevice.ceil(by1).to(tl.int32))
        y_hi = tl.minimum((ty + 1) * TILE_H, tl.minimum(grid_h, tl.extra.cuda.libdevice.ceil(by2).to(tl.int32)))
        x_lo = tl.maximum(0, tl.extra.cuda.libdevice.ceil(bx1).to(tl.int32))
        x_hi = tl.minimum(grid_w, tl.extra.cuda.libdevice.ceil(bx2).to(tl.int32))
        if y_lo >= y_hi or x_lo >= x_hi:
            return

        b_idx = tl.load(image_ptr + m).to(tl.int64)
        k_offs = tl.arange(0, K)
        coeff = tl.load(coeff_ptr + m * stride_cm + k_offs).to(tl.float32)
        proto_base = protos_ptr + b_idx * stride_pb

        b_start = x_lo // 8
        b_end = (x_hi + 7) // 8
        b_ar = tl.arange(0, BLOCK_B)
        any_nz = 0

        for b0 in range(b_start, b_end, BLOCK_B):
            bi = b0 + b_ar
            b_mask = bi < b_end
            x_base = bi * 8

            px0 = tl.minimum(tl.maximum(2 * bi - 1 + x_off, clamp_lo_x), clamp_hi_x)
            px1 = tl.minimum(tl.maximum(2 * bi + 0 + x_off, clamp_lo_x), clamp_hi_x)
            px2 = tl.minimum(tl.maximum(2 * bi + 1 + x_off, clamp_lo_x), clamp_hi_x)
            px3 = tl.minimum(tl.maximum(2 * bi + 2 + x_off, clamp_lo_x), clamp_hi_x)

            v0 = (x_base + 0 >= x_lo) & (x_base + 0 < x_hi)
            v1 = (x_base + 1 >= x_lo) & (x_base + 1 < x_hi)
            v2 = (x_base + 2 >= x_lo) & (x_base + 2 < x_hi)
            v3 = (x_base + 3 >= x_lo) & (x_base + 3 < x_hi)
            v4 = (x_base + 4 >= x_lo) & (x_base + 4 < x_hi)
            v5 = (x_base + 5 >= x_lo) & (x_base + 5 < x_hi)
            v6 = (x_base + 6 >= x_lo) & (x_base + 6 < x_hi)
            v7 = (x_base + 7 >= x_lo) & (x_base + 7 < x_hi)

            prev_y0 = -1
            prev_y1 = -1
            r0_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r0_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r0_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r0_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r1_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r1_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r1_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            r1_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)

            hi_yi = hi_y.to(tl.int32)
            for y in range(y_lo, y_hi):
                sy = tl.minimum(tl.maximum(y.to(tl.float32) * scale_y + bias_y, lo_y), hi_y)
                y0 = tl.extra.cuda.libdevice.floor(sy).to(tl.int32)
                y1 = tl.minimum(y0 + 1, hi_yi)
                wy = sy - y0.to(tl.float32)
                wy0 = 1.0 - wy

                if y0 != prev_y0:
                    if y0 == prev_y1:
                        r0_0 = r1_0
                        r0_1 = r1_1
                        r0_2 = r1_2
                        r0_3 = r1_3
                    else:
                        row_p = proto_base + y0.to(tl.int64) * stride_py
                        r0_0 = tl.sum(
                            tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r0_1 = tl.sum(
                            tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r0_2 = tl.sum(
                            tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r0_3 = tl.sum(
                            tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                    prev_y0 = y0
                if y1 != prev_y1:
                    if y1 == prev_y0:
                        r1_0 = r0_0
                        r1_1 = r0_1
                        r1_2 = r0_2
                        r1_3 = r0_3
                    else:
                        row_p = proto_base + y1.to(tl.int64) * stride_py
                        r1_0 = tl.sum(
                            tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r1_1 = tl.sum(
                            tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r1_2 = tl.sum(
                            tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                        r1_3 = tl.sum(
                            tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                    mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                    prev_y1 = y1

                c0 = wy0 * r0_0 + wy * r1_0
                c1 = wy0 * r0_1 + wy * r1_1
                c2 = wy0 * r0_2 + wy * r1_2
                c3 = wy0 * r0_3 + wy * r1_3

                p0 = (0.375 * c0 + 0.625 * c1) > mask_logit
                p1 = (0.125 * c0 + 0.875 * c1) > mask_logit
                p2 = (0.875 * c1 + 0.125 * c2) > mask_logit
                p3 = (0.625 * c1 + 0.375 * c2) > mask_logit
                p4 = (0.375 * c1 + 0.625 * c2) > mask_logit
                p5 = (0.125 * c1 + 0.875 * c2) > mask_logit
                p6 = (0.875 * c2 + 0.125 * c3) > mask_logit
                p7 = (0.625 * c2 + 0.375 * c3) > mask_logit

                byte_val = (
                    ((p0 & v0).to(tl.uint8) << 7) |
                    ((p1 & v1).to(tl.uint8) << 6) |
                    ((p2 & v2).to(tl.uint8) << 5) |
                    ((p3 & v3).to(tl.uint8) << 4) |
                    ((p4 & v4).to(tl.uint8) << 3) |
                    ((p5 & v5).to(tl.uint8) << 2) |
                    ((p6 & v6).to(tl.uint8) << 1) |
                    ((p7 & v7).to(tl.uint8))
                )
                tl.store(packed_ptr + m * stride_pm + y.to(tl.int64) * row_bytes + bi, byte_val, mask=b_mask)
                if tl.max(tl.where(b_mask, byte_val, 0), axis=0) != 0:
                    any_nz = 1

        if any_nz != 0:
            tl.store(nonempty_ptr + m, tl.full((), 1, dtype=tl.uint8))

    @triton.jit(do_not_specialize=(
        "stride_cm", "stride_pb", "stride_py", "stride_px", "stride_bm", "stride_pm",
        "grid_h", "grid_w", "row_bytes", "mask_logit",
        "mh", "mw", "top_2x", "content_h", "content_w", "x_off", "scale_y", "bias_y",
    ))
    def _decode_crop_pack_2x2_kernel(
        coeff_ptr, protos_ptr, image_ptr, boxes_ptr, packed_ptr, nonempty_ptr,
        stride_cm, stride_pb, stride_py, stride_px, stride_bm, stride_pm,
        grid_h, grid_w, row_bytes,
        mask_logit,
        mh, mw, top_2x, content_h, content_w, x_off,
        scale_y, bias_y,
        K: tl.constexpr,
        TILE_H: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Fused prototype matmul + exact 2x bilinear + crop + 2x bilinear + logit threshold + box crop + bit-pack."""
        m = tl.program_id(0)
        ty = tl.program_id(1)
        bx1 = tl.load(boxes_ptr + m * stride_bm + 0)
        by1 = tl.load(boxes_ptr + m * stride_bm + 1)
        bx2 = tl.load(boxes_ptr + m * stride_bm + 2)
        by2 = tl.load(boxes_ptr + m * stride_bm + 3)

        y_lo = tl.maximum(ty * TILE_H, tl.extra.cuda.libdevice.ceil(by1).to(tl.int32))
        y_hi = tl.minimum((ty + 1) * TILE_H, tl.minimum(grid_h, tl.extra.cuda.libdevice.ceil(by2).to(tl.int32)))
        x_lo = tl.maximum(0, tl.extra.cuda.libdevice.ceil(bx1).to(tl.int32))
        x_hi = tl.minimum(grid_w, tl.extra.cuda.libdevice.ceil(bx2).to(tl.int32))
        if y_lo >= y_hi or x_lo >= x_hi:
            return

        b_idx = tl.load(image_ptr + m).to(tl.int64)
        k_offs = tl.arange(0, K)
        coeff = tl.load(coeff_ptr + m * stride_cm + k_offs).to(tl.float32)
        proto_base = protos_ptr + b_idx * stride_pb

        b_start = x_lo // 8
        b_end = (x_hi + 7) // 8
        b_ar = tl.arange(0, BLOCK_B)
        any_nz = 0
        lo_u = top_2x.to(tl.float32)
        hi_ui = top_2x + content_h - 1
        hi_u = hi_ui.to(tl.float32)
        mh_last = mh - 1
        mw_last = mw - 1

        for b0 in range(b_start, b_end, BLOCK_B):
            bi = b0 + b_ar
            b_mask = bi < b_end
            x_base = bi * 8

            px0 = tl.minimum(tl.maximum(2 * bi - 1 + x_off, 0), mw_last)
            px1 = tl.minimum(tl.maximum(2 * bi + 0 + x_off, 0), mw_last)
            px2 = tl.minimum(tl.maximum(2 * bi + 1 + x_off, 0), mw_last)
            px3 = tl.minimum(tl.maximum(2 * bi + 2 + x_off, 0), mw_last)
            not_left = bi > 0
            not_right = (4 * bi + 4) < content_w

            v0 = (x_base + 0 >= x_lo) & (x_base + 0 < x_hi)
            v1 = (x_base + 1 >= x_lo) & (x_base + 1 < x_hi)
            v2 = (x_base + 2 >= x_lo) & (x_base + 2 < x_hi)
            v3 = (x_base + 3 >= x_lo) & (x_base + 3 < x_hi)
            v4 = (x_base + 4 >= x_lo) & (x_base + 4 < x_hi)
            v5 = (x_base + 5 >= x_lo) & (x_base + 5 < x_hi)
            v6 = (x_base + 6 >= x_lo) & (x_base + 6 < x_hi)
            v7 = (x_base + 7 >= x_lo) & (x_base + 7 < x_hi)

            # Two-row cache of raw prototype dot products (pa <= pb <= pa + 1) and two-row cache of 2x rows (u0, u1).
            prev_pa = -1
            prev_pb = -1
            pa_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pa_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pa_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pa_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pb_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pb_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pb_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            pb_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)

            prev_u0 = -1
            prev_u1 = -1
            u0_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u0_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u0_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u0_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u1_0 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u1_1 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u1_2 = tl.zeros((BLOCK_B,), dtype=tl.float32)
            u1_3 = tl.zeros((BLOCK_B,), dtype=tl.float32)

            for y in range(y_lo, y_hi):
                sy = tl.minimum(tl.maximum(y.to(tl.float32) * scale_y + bias_y, lo_u), hi_u)
                u0 = tl.extra.cuda.libdevice.floor(sy).to(tl.int32)
                u1 = tl.minimum(u0 + 1, hi_ui)
                wy = sy - u0.to(tl.float32)
                wy0 = 1.0 - wy

                if u0 != prev_u0:
                    if u0 == prev_u1:
                        u0_0 = u1_0
                        u0_1 = u1_1
                        u0_2 = u1_2
                        u0_3 = u1_3
                    else:
                        ra = tl.maximum((u0 - 1) >> 1, 0)
                        rb = tl.minimum((u0 + 1) >> 1, mh_last)
                        if ra != prev_pa:
                            if ra == prev_pb:
                                pa_0, pa_1, pa_2, pa_3 = pb_0, pb_1, pb_2, pb_3
                            else:
                                row_p = proto_base + ra.to(tl.int64) * stride_py
                                pa_0 = tl.sum(tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_1 = tl.sum(tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_2 = tl.sum(tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_3 = tl.sum(tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                            prev_pa = ra
                        if rb != prev_pb:
                            if rb == prev_pa:
                                pb_0, pb_1, pb_2, pb_3 = pa_0, pa_1, pa_2, pa_3
                            else:
                                row_p = proto_base + rb.to(tl.int64) * stride_py
                                pb_0 = tl.sum(tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_1 = tl.sum(tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_2 = tl.sum(tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_3 = tl.sum(tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                            prev_pb = rb
                        wa = tl.where((u0 & 1) != 0, 0.75, 0.25)
                        wb = 1.0 - wa
                        u0_0 = wa * pa_0 + wb * pb_0
                        u0_1 = wa * pa_1 + wb * pb_1
                        u0_2 = wa * pa_2 + wb * pb_2
                        u0_3 = wa * pa_3 + wb * pb_3
                    prev_u0 = u0

                if u1 != prev_u1:
                    if u1 == prev_u0:
                        u1_0 = u0_0
                        u1_1 = u0_1
                        u1_2 = u0_2
                        u1_3 = u0_3
                    else:
                        ra = tl.maximum((u1 - 1) >> 1, 0)
                        rb = tl.minimum((u1 + 1) >> 1, mh_last)
                        if ra != prev_pa:
                            if ra == prev_pb:
                                pa_0, pa_1, pa_2, pa_3 = pb_0, pb_1, pb_2, pb_3
                            else:
                                row_p = proto_base + ra.to(tl.int64) * stride_py
                                pa_0 = tl.sum(tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_1 = tl.sum(tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_2 = tl.sum(tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pa_3 = tl.sum(tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                            prev_pa = ra
                        if rb != prev_pb:
                            if rb == prev_pa:
                                pb_0, pb_1, pb_2, pb_3 = pa_0, pa_1, pa_2, pa_3
                            else:
                                row_p = proto_base + rb.to(tl.int64) * stride_py
                                pb_0 = tl.sum(tl.load(row_p + px0[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_1 = tl.sum(tl.load(row_p + px1[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_2 = tl.sum(tl.load(row_p + px2[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                                pb_3 = tl.sum(tl.load(row_p + px3[:, None].to(tl.int64) * stride_px + k_offs[None, :],
                                                      mask=b_mask[:, None], other=0.0).to(tl.float32) * coeff[None, :], axis=1)
                            prev_pb = rb
                        wa = tl.where((u1 & 1) != 0, 0.75, 0.25)
                        wb = 1.0 - wa
                        u1_0 = wa * pa_0 + wb * pb_0
                        u1_1 = wa * pa_1 + wb * pb_1
                        u1_2 = wa * pa_2 + wb * pb_2
                        u1_3 = wa * pa_3 + wb * pb_3
                    prev_u1 = u1

                c0 = wy0 * u0_0 + wy * u1_0
                c1 = wy0 * u0_1 + wy * u1_1
                c2 = wy0 * u0_2 + wy * u1_2
                c3 = wy0 * u0_3 + wy * u1_3

                h_0 = 0.25 * c0 + 0.75 * c1
                h_1 = 0.75 * c1 + 0.25 * c2
                h_2 = 0.25 * c1 + 0.75 * c2
                h_3 = 0.75 * c2 + 0.25 * c3
                h_m1 = tl.where(not_left, 0.75 * c0 + 0.25 * c1, h_0)
                h_4 = tl.where(not_right, 0.25 * c2 + 0.75 * c3, h_3)

                p0 = (0.25 * h_m1 + 0.75 * h_0) > mask_logit
                p1 = (0.75 * h_0 + 0.25 * h_1) > mask_logit
                p2 = (0.25 * h_0 + 0.75 * h_1) > mask_logit
                p3 = (0.75 * h_1 + 0.25 * h_2) > mask_logit
                p4 = (0.25 * h_1 + 0.75 * h_2) > mask_logit
                p5 = (0.75 * h_2 + 0.25 * h_3) > mask_logit
                p6 = (0.25 * h_2 + 0.75 * h_3) > mask_logit
                p7 = (0.75 * h_3 + 0.25 * h_4) > mask_logit

                byte_val = (
                    ((p0 & v0).to(tl.uint8) << 7) |
                    ((p1 & v1).to(tl.uint8) << 6) |
                    ((p2 & v2).to(tl.uint8) << 5) |
                    ((p3 & v3).to(tl.uint8) << 4) |
                    ((p4 & v4).to(tl.uint8) << 3) |
                    ((p5 & v5).to(tl.uint8) << 2) |
                    ((p6 & v6).to(tl.uint8) << 1) |
                    ((p7 & v7).to(tl.uint8))
                )
                tl.store(packed_ptr + m * stride_pm + y.to(tl.int64) * row_bytes + bi, byte_val, mask=b_mask)
                if tl.max(tl.where(b_mask, byte_val, 0), axis=0) != 0:
                    any_nz = 1

        if any_nz != 0:
            tl.store(nonempty_ptr + m, tl.full((), 1, dtype=tl.uint8))

    @triton.jit(do_not_specialize=(
        "n_classes", "stride_p0b", "stride_p0r", "stride_p1b", "stride_p1r", "stride_om",
    ))
    def _class_posteriors_kernel(
        p0_ptr, p1_ptr, image_ptr, row_ptr, offsets_ptr, out_ptr,
        n_classes,
        stride_p0b, stride_p0r, stride_p1b, stride_p1r, stride_om,
        HAS_P1: tl.constexpr,
        MAX_SYN: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused gather + head average + float64 mean-logit prompt aggregation + sigmoid."""
        m = tl.program_id(0)
        cb = tl.program_id(1)
        c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < n_classes

        b_idx = tl.load(image_ptr + m).to(tl.int64)
        r_idx = tl.load(row_ptr + m).to(tl.int64)
        base0 = p0_ptr + b_idx * stride_p0b + r_idx * stride_p0r
        base1 = p1_ptr + b_idx * stride_p1b + r_idx * stride_p1r

        o0 = tl.load(offsets_ptr + c_offs, mask=c_mask, other=0)
        o1 = tl.load(offsets_ptr + c_offs + 1, mask=c_mask, other=1)
        cnt = tl.maximum(o1 - o0, 1).to(tl.float64)

        acc = tl.zeros((BLOCK_C,), dtype=tl.float64)
        for k in range(MAX_SYN):
            idx = o0 + k
            valid = c_mask & (idx < o1)
            v = tl.load(base0 + idx, mask=valid, other=0.5).to(tl.float32)
            if HAS_P1:
                v1 = tl.load(base1 + idx, mask=valid, other=0.5).to(tl.float32)
                v = 0.5 * (v + v1)
            pd = tl.minimum(tl.maximum(v.to(tl.float64), 1e-7), 1.0 - 1e-7)
            logit = tl.extra.cuda.libdevice.log(pd) - tl.extra.cuda.libdevice.log1p(-pd)
            acc += tl.where(valid, logit, 0.0)

        mean = acc / cnt
        prob = (1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-mean))).to(tl.float32)
        tl.store(out_ptr + m * stride_om + c_offs, prob, mask=c_mask)

    @triton.jit(do_not_specialize=("n16",))
    def _conv_epilogue_kernel(y_ptr, bias_ptr, res_ptr, out_ptr, copy_ptr, mean_ptr, invstd_ptr, w_ptr, b_ptr, n16,
                              C: tl.constexpr, SILU: tl.constexpr, BN: tl.constexpr, RES_STRIDE: tl.constexpr,
                              OUT_STRIDE: tl.constexpr, COPY_FROM: tl.constexpr, BLOCK: tl.constexpr):
        """On a dense channels_last float16 convolution output y of 16 * n16 elements: + bias, SiLU, eval
        BatchNorm, + residual (pixels RES_STRIDE elements apart, 0: none), each rounded to float16 as PyTorch's separate
        kernels round them (silu: x / (1 + expf(-x)) with IEEE division; batch norm: w * (x - mean) * invstd + b with
        float32 statistics, the last product fused). The result goes to out (pixels OUT_STRIDE elements apart: a
        channel slice of a concatenation, or y itself) and its channels COPY_FROM.. (COPY_FROM = C: none) to the dense
        copy. The size is passed in units of 16 so that loads stay vectorized without a specialization per size."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n16 * 16
        c = offs % C
        p = offs // C
        v = tl.load(y_ptr + offs, mask=mask).to(tl.float32) + tl.load(bias_ptr + c, mask=mask).to(tl.float32)
        if SILU:
            v = v.to(tl.float16).to(tl.float32)
            v = tl.math.div_rn(v, 1.0 + tl.extra.cuda.libdevice.exp(-v))
        if BN:
            v = v.to(tl.float16).to(tl.float32) - tl.load(mean_ptr + c, mask=mask)
            v = tl.fma(tl.load(w_ptr + c, mask=mask).to(tl.float32) * v, tl.load(invstd_ptr + c, mask=mask),
                       tl.load(b_ptr + c, mask=mask).to(tl.float32))
        if RES_STRIDE != 0:
            r = tl.load(res_ptr + (offs if RES_STRIDE == C else p * RES_STRIDE + c), mask=mask)
            v = r.to(tl.float32) + v.to(tl.float16).to(tl.float32)
        v = v.to(tl.float16)
        tl.store(out_ptr + (offs if OUT_STRIDE == C else p * OUT_STRIDE + c), v, mask=mask)
        if COPY_FROM < C:
            tl.store(copy_ptr + p * (C - COPY_FROM) + (c - COPY_FROM), v, mask=mask & (c >= COPY_FROM))

    @triton.jit(do_not_specialize=("N", "A", "off", "N0", "N1", "NC"))
    def _class_scores_kernel(g_ptr, scale_ptr, bias_ptr, out_ptr, N, A, off,
                             NC, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
                             index_ptr=None, N0=0, N1=0):
        """sigmoid(g * scale + bias) of one level's (B, NC, N) float16 prompt x anchor similarities g, each step
        rounded to float16 as PyTorch's kernels round them (sigmoid: 1 / (1 + expf(-x)) with IEEE division), stored
        transposed: anchors off.. of the (B, A, NC) scores. For selected anchors (index_ptr), look up the
        scale and bias of each anchor's level."""
        b = tl.program_id(0).to(tl.int64)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (k[:, None] < NC) & (n[None, :] < N)
        g = tl.load(g_ptr + (b * NC + k[:, None]) * N + n[None, :], mask=mask)
        # mul_rn: a plain product would be fused with the bias add (rounding the product to float16 in between is
        # not enough to stop the contraction).
        if index_ptr is None:
            scale, bias = tl.load(scale_ptr), tl.load(bias_ptr)
        else:
            idx = tl.load(index_ptr + b * N + n, mask=n < N, other=0)
            level = (idx >= N0).to(tl.int32) + (idx >= N0 + N1).to(tl.int32)
            scale, bias = tl.load(scale_ptr + level), tl.load(bias_ptr + level)
        v = tl.extra.cuda.libdevice.mul_rn(g.to(tl.float32), scale.to(tl.float32)).to(tl.float16)
        v = (v.to(tl.float32) + bias.to(tl.float32)).to(tl.float16).to(tl.float32)
        v = tl.math.div_rn(1.0, 1.0 + tl.extra.cuda.libdevice.exp(-v))
        tl.store(out_ptr + (b * A + off + n[None, :]) * NC + k[:, None], v.to(tl.float16), mask=mask)

    @triton.jit(do_not_specialize=("H", "W"))
    def _max_pool_kernel(x_ptr, out_ptr, H, W, C: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr,
                         BLOCK: tl.constexpr):
        """MaxPool2d(K, stride 1, padding K // 2) of a float16 NHWC channel slice (pixels STRIDE elements apart)
        into another: PyTorch's window order and update rule (a greater or NaN value replaces the maximum). One
        program per (image row, block of the row)."""
        row = tl.program_id(0)
        bi, y = row // H, row % H
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < W * C
        c, px = offs % C, offs // C
        best = tl.full([BLOCK], float("-inf"), tl.float32)
        for dy in tl.static_range(K):
            iy = y + dy - K // 2
            for dx in tl.static_range(K):
                ix = px + dx - K // 2
                ok = mask & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
                v = tl.load(x_ptr + ((bi * H + iy) * W + ix).to(tl.int64) * STRIDE + c, mask=ok,
                            other=float("-inf")).to(tl.float32)
                best = tl.where((v > best) | (v != v), v, best)
        tl.store(out_ptr + (row.to(tl.int64) * W + px) * STRIDE + c, best.to(tl.float16), mask=mask)

    @triton.jit(do_not_specialize=("H", "W"))
    def _upsample_add_kernel(x_ptr, a_ptr, b_ptr, out_ptr, H, W,
                             C: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr, BLOCK: tl.constexpr):
        """(x + up_SA(a)) + up_SB(b) (SB = 0: no b) on dense NHWC float16, nearest upsampling by whole factors, each
        sum rounded to float16. One program per (image row, block of the row)."""
        row = tl.program_id(0)
        bi, y = row // H, row % H
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < W * C
        c, px = offs % C, offs // C
        base = row.to(tl.int64) * W * C
        v = tl.load(x_ptr + base + offs, mask=mask).to(tl.float32)
        ia = ((bi * (H // SA) + y // SA) * (W // SA) + px // SA).to(tl.int64) * C + c
        v = (v + tl.load(a_ptr + ia, mask=mask).to(tl.float32)).to(tl.float16)
        if SB != 0:
            ib = ((bi * (H // SB) + y // SB) * (W // SB) + px // SB).to(tl.int64) * C + c
            v = (v.to(tl.float32) + tl.load(b_ptr + ib, mask=mask).to(tl.float32)).to(tl.float16)
        tl.store(out_ptr + base + offs, v, mask=mask)

    @triton.jit(do_not_specialize=("W",))
    def _upsample_cat_kernel(a_ptr, b_ptr, out_ptr, W, CA: tl.constexpr, CB: tl.constexpr, S: tl.constexpr,
                             BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr):
        """Copy both NHWC channel spans of one output pixel. Each image has a whole number of source rows,
        so we can treat the batch as a single tall image for nearest upsampling."""
        i = tl.program_id(0)
        j = (i // (W * S)) * (W // S) + (i % W) // S
        a, b = tl.arange(0, BLOCK_A), tl.arange(0, BLOCK_B)
        x = tl.load(a_ptr + j * CA + a, mask=a < CA)
        y = tl.load(b_ptr + i * CB + b, mask=b < CB)
        tl.store(out_ptr + i * (CA + CB) + a, x, mask=a < CA)
        tl.store(out_ptr + i * (CA + CB) + CA + b, y, mask=b < CB)

    @triton.jit(do_not_specialize=("N0", "N1", "N2", "K"))
    def _gather_scales_kernel(a_ptr, b_ptr, c_ptr, index_ptr, out_ptr, N0, N1, N2, K, D: tl.constexpr):
        """Copy just the selected row from one of the three contiguous anchor scales."""
        i = tl.program_id(0)
        b = (i // K).to(tl.int64)
        j = tl.load(index_ptr + i).to(tl.int64)
        j = tl.maximum(0, tl.minimum(j, N0 + N1 + N2 - 1))
        if j < N0:
            src = a_ptr + (b * N0 + j) * D
        elif j < N0 + N1:
            src = b_ptr + (b * N1 + j - N0) * D
        else:
            src = c_ptr + (b * N2 + j - N0 - N1) * D
        d = tl.arange(0, D)
        tl.store(out_ptr + i.to(tl.int64) * D + d, tl.load(src + d))

    _HAS_TRITON = True
except Exception:  # noqa: BLE001 - optional CUDA fast path; PyTorch fallback handles all environments
    _HAS_TRITON = False


def _gather_scales(scales: list[torch.Tensor], index: torch.Tensor) -> torch.Tensor:
    """Gather (B, K, D) rows from per-scale (B, Ni, D) tensors without concatenating all anchors."""
    if (_HAS_TRITON and index.is_cuda and index.ndim == 2 and index.is_contiguous()
            and index.numel() and len(scales) == 3):
        d = scales[0].shape[2]
        if d in (32, 512) and all(t.is_contiguous() and t.shape[0] == index.shape[0]
                                  and t.shape[1] > 0 and t.shape[2] == d for t in scales):
            out = scales[0].new_empty((*index.shape, d))
            _gather_scales_kernel[(index.numel(),)](
                *scales, index, out, *(t.shape[1] for t in scales), index.shape[1], D=d, num_warps=1)
            return out
    bidx = torch.arange(index.shape[0], device=index.device).unsqueeze(1)
    off = 0
    out = None
    for si, t in enumerate(scales):
        ni = t.shape[1]
        loc = (index - off).clamp(0, ni - 1)
        gathered = t[bidx, loc]
        out = gathered if si == 0 else torch.where((index >= off).unsqueeze(-1), gathered, out)
        off += ni
    return out


def _topk_with_posteriors(head, scores, max_det):
    """The head's top-k selection, recording the selected anchors' class posteriors (one per prompt): those of the
    one-to-one branch that makes the detections and, when kept (_keep_one2many), of the one-to-many branch."""
    conf, labels, index = type(head).get_topk_index(head, scores, max_det)
    head.posteriors = head._gather(scores, index)
    logits = getattr(head, "one2many_logits", None)
    head.posteriors_one2many = None
    if logits is not None and logits.shape[-1] == scores.shape[1]:
        if logits.is_cuda:
            head.posteriors_one2many = head._gather(logits.permute(0, 2, 1), index).sigmoid()
        else:  # CPU sigmoid rounding can depend on the tensor layout.
            head.posteriors_one2many = head._gather(logits.sigmoid().permute(0, 2, 1), index)
    return conf, labels, index


def _one2many_class_logits(head, x, cls_head, contrastive_head) -> dict:
    """The one-to-many branch's class logits alone, computed as ``YOLOEDetect.forward_head`` computes them.

    At inference the detections come from the one-to-one branch: the one-to-many boxes and mask coefficients are
    never read, so their convolutions are omitted. (The head attributes
    ``forward_head`` sets, ``nc`` and ``no``, are left alone: the one-to-one branch sets them in the same forward.)
    """
    bs, nc = x[0].shape[0], int(x[-1].shape[1])
    scores = torch.cat([contrastive_head[i](cls_head[i](x[i]), x[-1]).reshape(bs, nc, -1) for i in range(head.nl)],
                       dim=-1)
    return {"scores": scores, "feats": x[:3]}


def _keep_one2many(head) -> None:
    """Record the one-to-many branch's class logits from the forward pass that produces the detections.

    End-to-end heads also evaluate their one-to-many branch, which was trained with many positive anchors per
    object, but only the one-to-one branch's scores reach the predictions, and fusing for inference deletes the
    other branch. Keeping it gives a second class posterior for the same selected anchor.
    Only that branch's class logits are computed; its boxes and mask coefficients are unused.
    """
    head.fuse = types.MethodType(lambda self, *args, **kwargs: None, head)
    forward_head = head.forward_head

    def record(x, box_head=None, cls_head=None, **kwargs):
        contrastive_head = kwargs.get("contrastive_head")
        if (cls_head is not None and cls_head is head.cv3
                and box_head is not None and contrastive_head is not None and len(x) == 4):
            out = _one2many_class_logits(head, x, cls_head, contrastive_head)
        else:
            out = forward_head(x, box_head=box_head, cls_head=cls_head, **kwargs)
        if cls_head is not None and cls_head is head.cv3 and isinstance(out, dict):
            head.one2many_logits = out.get("scores")
        return out

    head.forward_head = record


def _install_fast_head(model, head, *, include_one2many: bool) -> bool:
    """Defer one-to-many contrastive GEMMs to top-k anchors, cache normalized prompt embeddings, and
    avoid concatenating (dbox, scores, mask_coeff) before postprocess splitting.

    Leaves Conv/BN layers unfused and preserves the exact batched GEMM, scaling, and bias order of
    ``BNContrastiveHead`` so outputs are bitwise identical to the unfused head. Measured on CPU over the
    370 evaluation scenes: 368 identical, and 4 final scores in the other 2 differ in the last float32 bit.
    """
    import torch.nn.functional as F
    from ultralytics.nn.modules.head import YOLOEDetect

    if (not head.end2end or not isinstance(head, YOLOEDetect) or getattr(head, "is_fused", False)
            or hasattr(head, "lrpc") or head.nl != 3
            or not all(hasattr(head, a) for a in ("one2one_cv2", "one2one_cv3", "one2one_cv4", "one2one_cv5", "proto"))):
        return False
    if not all(hasattr(b, "norm") and hasattr(b, "logit_scale") and hasattr(b, "bias") for b in head.one2one_cv4):
        return False
    if include_one2many and not (
            hasattr(head, "cv3") and hasattr(head, "cv4")
            and all(hasattr(b, "norm") and hasattr(b, "logit_scale") and hasattr(b, "bias") for b in head.cv4)):
        return False

    param = next(head.parameters())
    dtype, device = param.dtype, param.device
    cls_pe = model.get_cls_pe(head.get_tpe(None), None).to(device=device, dtype=dtype)
    wn = F.normalize(cls_pe, dim=-1, p=2).contiguous()  # (1, nc, D)
    nc = int(wn.shape[1])

    o2o_scales = [b.logit_scale.exp() for b in head.one2one_cv4]
    o2o_biases = [b.bias for b in head.one2one_cv4]
    o2m_scale_t = torch.stack([b.logit_scale.exp().reshape(()) for b in head.cv4]) if include_one2many else None
    o2m_bias_t = torch.stack([b.bias.reshape(()) for b in head.cv4]) if include_one2many else None
    is_proto26 = hasattr(head.proto, "feat_refine")

    # Prompt embeddings are fixed for this predictor; cache cls_pe on the default (tpe=None, vpe=None) path.
    orig_get_cls_pe = model.get_cls_pe
    model.get_cls_pe = lambda tpe, vpe, _pe=cls_pe, _orig=orig_get_cls_pe: (
        _pe if tpe is None and vpe is None else _orig(tpe, vpe)
    )
    head_cls = type(head)
    nl = head.nl
    reg_max4 = 4 * head.reg_max
    nm = head.nm

    block_k = min(512, 1 << max(nc - 1, 1).bit_length())  # wide prompt blocks: the transposed stores coalesce
    block_n = max(32, 16384 // block_k)

    def _fast_forward(x):
        feats = x[:3]
        bs = feats[0].shape[0]
        head.nc = nc
        head.no = nc + reg_max4
        wn_b = wn.expand(bs, -1, -1)
        # On CUDA float16 one kernel per level scales, biases and squashes the similarities into anchor-major scores.
        fused_scores = (_HAS_TRITON and wn.is_cuda and wn.dtype == torch.float16
                        and all(s.dtype == torch.float16 and s.numel() == 1 for s in (*o2o_scales, *o2o_biases)))
        if fused_scores:
            anchors = sum(f.shape[2] * f.shape[3] for f in feats)
            scores_t, start = torch.empty((bs, anchors, nc), dtype=wn.dtype, device=wn.device), 0
        z_o2m = None
        if include_one2many:
            z_o2m = []
            for i in range(nl):
                z = head.cv4[i].norm(head.cv3[i](feats[i]))
                z_o2m.append(z.permute(0, 2, 3, 1).reshape(bs, -1, z.shape[1]))
        boxes_l, scores_l, mc_l = [], [], []
        for i in range(nl):
            boxes_l.append(head.one2one_cv2[i](feats[i]).reshape(bs, reg_max4, -1))
            mc_l.append(head.one2one_cv5[i](feats[i]).permute(0, 2, 3, 1).reshape(bs, -1, nm))
            z = head.one2one_cv4[i].norm(head.one2one_cv3[i](feats[i]))
            zh = z.permute(0, 2, 3, 1).reshape(bs, -1, z.shape[1])
            g = wn_b @ zh.transpose(1, 2)
            if fused_scores:
                _class_scores_kernel[(bs, triton.cdiv(g.shape[2], block_n), triton.cdiv(nc, block_k))](
                    g.contiguous(), o2o_scales[i], o2o_biases[i], scores_t, g.shape[2], anchors, start,
                    NC=nc, BLOCK_K=block_k, BLOCK_N=block_n, num_warps=8)
                start += g.shape[2]
            else:
                scores_l.append(g * o2o_scales[i] + o2o_biases[i])
        boxes_raw = torch.cat(boxes_l, dim=-1)
        if not fused_scores:
            scores_t = torch.cat(scores_l, dim=-1).sigmoid_().permute(0, 2, 1)
        dbox = head._get_decode_boxes({"boxes": boxes_raw, "feats": feats})
        conf, labels, idx = head_cls.get_topk_index(head, scores_t, head.max_det)
        head.posteriors = head._gather(scores_t, idx)
        if include_one2many:
            n0, n1 = z_o2m[0].shape[1], z_o2m[1].shape[1]
            z2_sel = _gather_scales(z_o2m, idx)
            g2 = wn_b @ z2_sel.transpose(1, 2)
            if fused_scores and o2m_scale_t.dtype == o2m_bias_t.dtype == torch.float16:
                # Keep both heads anchor-major so _class_posteriors_indexed can fuse their aggregation.
                k = idx.shape[1]
                head.posteriors_one2many = g2.new_empty((bs, k, nc))
                _class_scores_kernel[(bs, triton.cdiv(k, block_n), triton.cdiv(nc, block_k))](
                    g2.contiguous(), o2m_scale_t, o2m_bias_t, head.posteriors_one2many, k, k, 0,
                    nc, block_k, block_n, idx.contiguous(), n0, n1, num_warps=8)
            else:
                s_id = (idx >= n0).to(torch.int64) + (idx >= n0 + n1).to(torch.int64)
                head.posteriors_one2many = (
                    g2.transpose(1, 2) * o2m_scale_t[s_id].unsqueeze(-1) + o2m_bias_t[s_id].unsqueeze(-1)
                ).sigmoid_()
        else:
            head.posteriors_one2many = None
        head.one2many_logits = None
        mc_sel = _gather_scales(mc_l, idx)
        pred_out = torch.cat([head._gather(dbox.permute(0, 2, 1), idx), conf, labels, mc_sel], dim=-1)
        proto = head.proto(feats, return_semantic=False) if is_proto26 else head.proto(feats[0])
        return (pred_out, proto), {}

    head.forward = _fast_forward
    return True


def _conv_epilogue(y: torch.Tensor, bias: torch.Tensor, silu: bool, residual: torch.Tensor | None = None,
                   out: torch.Tensor | None = None, copy_from: int | None = None, norm=None) -> torch.Tensor:
    """``residual + norm(silu(y + bias))`` (each part optional) of a bias-free convolution output ``y``, as PyTorch
    computes a biased convolution (cuDNN adds the bias after the convolution, as a separate ``add_``), the SiLU, an
    eval BatchNorm2d ``norm`` (given with its float32 (mean, invstd) as ``(module, stats)``) and the sum.

    The result is stored in ``out`` (a channel slice of a concatenation) or else in place in ``y``; with
    ``copy_from``, its channels copy_from.. are also stored densely (in place in ``y`` for 0) and returned instead of
    the result. One Triton kernel on dense channels_last float16 ``y`` (bitwise identical: every step is rounded to
    float16 as there; checked against PyTorch on every float16 value and channel), PyTorch's own kernels otherwise.
    """
    n = y.numel()
    batch, channels, height, width = y.shape

    def pixel_stride(t):  # NHWC pixels this many elements apart (a dense tensor or a channel slice of one), or 0
        s = t.stride(3)
        ok = (t.dtype == y.dtype and t.shape == y.shape and s >= channels
              and t.stride() == (height * width * s, 1, width * s, s))
        return s if ok else 0

    res_stride = 0 if residual is None else pixel_stride(residual)
    out_stride = channels if out is None else pixel_stride(out)
    # The kernel addresses in int32: also the strided pixels of ``out`` and ``residual`` (concatenation slices, wider
    # than ``y``) must stay below 2**31 elements.
    if (_HAS_TRITON and y.is_cuda and y.dtype == bias.dtype == torch.float16 and n % 16 == 0
            and (n // channels) * max(channels, res_stride, out_stride) < 2 ** 31
            and y.is_contiguous(memory_format=torch.channels_last) and bias.is_contiguous()
            and (residual is None or res_stride) and out_stride):
        bn = (*norm[1], norm[0].weight, norm[0].bias) if norm is not None else (y, y, y, y)
        copy = None
        if copy_from:
            copy = torch.empty((batch, channels - copy_from, height, width), dtype=y.dtype, device=y.device,
                               memory_format=torch.channels_last)
        block = 2048
        _conv_epilogue_kernel[(triton.cdiv(n, block),)](
            y, bias, y if residual is None else residual, y if out is None else out, y if copy is None else copy,
            *bn, n // 16, C=channels, SILU=silu, BN=norm is not None, RES_STRIDE=res_stride, OUT_STRIDE=out_stride,
            COPY_FROM=channels if copy_from is None else copy_from, BLOCK=block)
        return (y if out is None else out) if copy_from is None else y if copy is None else copy
    return _finish(y.add_(bias.reshape(1, -1, 1, 1)), silu, residual, out, copy_from, norm)


def _finish(y: torch.Tensor, silu: bool, residual: torch.Tensor | None, out: torch.Tensor | None,
            copy_from: int | None, norm=None) -> torch.Tensor:
    """_conv_epilogue after the bias, with PyTorch's kernels."""
    y = torch.nn.functional.silu(y) if silu else y
    y = y if norm is None else torch.nn.BatchNorm2d.forward(norm[0], y)
    y = y if residual is None else residual + y
    if out is not None:
        out.copy_(y)
    if copy_from is not None:
        return y[:, copy_from:].contiguous(memory_format=torch.channels_last)
    return y if out is None else out


class _EpilogueConv:
    """A biased convolution (that of a fused Ultralytics Conv with SiLU or no activation, or a plain one) run without
    its bias and finished by _conv_epilogue; the module's own forward off CUDA float16."""

    def __init__(self, conv: torch.nn.Module, silu: bool):
        self.conv, self.silu, self.norm = conv, silu, None

    def fold(self, norm: torch.nn.BatchNorm2d) -> None:
        """Apply ``norm`` (eval) to the result: its float32 statistics as PyTorch's CUDA batch norm makes them."""
        stats = (norm.running_mean.float(), torch.rsqrt(norm.running_var.float() + norm.eps))
        self.norm = (norm, stats)

    def __call__(self, x: torch.Tensor, residual: torch.Tensor | None = None, out: torch.Tensor | None = None,
                 copy_from: int | None = None) -> torch.Tensor:
        import torch.nn.functional as F

        c = self.conv
        if not (x.is_cuda and x.dtype == torch.float16):
            return _finish(type(c).forward(c, x), self.silu, residual, out, copy_from, self.norm)
        if isinstance(c, torch.nn.ConvTranspose2d):
            y = F.conv_transpose2d(x, c.weight, None, c.stride, c.padding, c.output_padding, c.groups, c.dilation)
        else:
            y = F.conv2d(x, c.weight, None, c.stride, c.padding, c.dilation, c.groups)
        return _conv_epilogue(y, c.bias, self.silu, residual, out, copy_from, self.norm)


def _install_conv_epilogues(model) -> int:
    """Run each biased convolution of a CUDA float16 model without its bias and add the bias, the activation (fused
    Conv: SiLU or none) and a Bottleneck's shortcut in one kernel after it (_EpilogueConv), which in C2f/C3k2 and C3k
    blocks also stores its result straight into the block's concatenation (the next convolution's input), so that
    neither the concatenation nor the copy of the half that a C2f's first bottleneck reads is made separately. SPPF
    pools into its concatenation, and the eval BatchNorm of each YOLOE class branch's BNContrastiveHead is applied by
    the branch's last convolution's epilogue. Bitwise identical outputs with fewer memory-bound passes over the
    activations. Eager (uncaptured) forwards of small batches, CPU-bound, cost more: a Triton launch costs the CPU more
    than PyTorch's. Returns the number of convolutions changed."""
    from ultralytics.nn.modules.block import C2f, C3, SPPF, BNContrastiveHead, Bottleneck
    from ultralytics.nn.modules.conv import Conv

    def eligible(conv, kind):
        return (type(conv) is kind and conv.bias is not None and conv.padding_mode == "zeros"
                and not isinstance(conv.padding, str)
                and (kind is torch.nn.Conv2d or conv.output_padding == (0, 0)))

    fused, owned = {}, set()
    for m in model.modules():
        # A fused Conv (BatchNorm folded into its convolution) with SiLU or no activation.
        if (isinstance(m, Conv) and not hasattr(m, "bn") and type(m.act) in (torch.nn.SiLU, torch.nn.Identity)
                and eligible(m.conv, torch.nn.Conv2d)):
            fused[m] = _EpilogueConv(m.conv, type(m.act) is torch.nn.SiLU)
            owned.add(m.conv)
    for m in model.modules():
        if m not in owned and (eligible(m, torch.nn.Conv2d) or eligible(m, torch.nn.ConvTranspose2d)):
            fused[m] = _EpilogueConv(m, False)
    # A YOLOE class branch ends in a convolution whose output only its BNContrastiveHead reads, through an eval
    # BatchNorm2d first: the convolution's epilogue applies it.
    for m in model.modules():
        for cv3, cv4 in ((getattr(m, "cv3", None), getattr(m, "cv4", None)),
                         (getattr(m, "one2one_cv3", None), getattr(m, "one2one_cv4", None))):
            if not (isinstance(cv3, torch.nn.ModuleList) and isinstance(cv4, torch.nn.ModuleList)):
                continue
            for branch, contrastive in zip(cv3, cv4):
                norm = getattr(contrastive, "norm", None)
                last = branch[-1] if isinstance(branch, torch.nn.Sequential) and len(branch) else None
                if (type(contrastive) is BNContrastiveHead and type(norm) is torch.nn.BatchNorm2d and not norm.training
                        and norm.track_running_stats and norm.affine and last in fused and fused[last].norm is None
                        and not fused[last].silu and isinstance(fused[last].conv, torch.nn.Conv2d)):
                    fused[last].fold(norm)
                    norm.forward = lambda x: x
    for m, forward in fused.items():
        m.forward = forward

    def bottleneck(m, x, out=None, copy_from=None):
        return fused[m.cv2](m.cv1(x), x if m.add else None, out, copy_from)

    def c3(m, x, out=None, copy_from=None):  # cv3(cat(m(cv1(x)), cv2(x)))
        c_ = m.cv1.conv.out_channels
        cat = torch.empty((x.shape[0], 2 * c_, *x.shape[2:]), dtype=x.dtype, device=x.device,
                          memory_format=torch.channels_last)
        t = m.cv1(x)
        for i, b in enumerate(m.m):
            t = b(t, out=cat[:, :c_] if i == len(m.m) - 1 else None)
        fused[m.cv2](x, out=cat[:, c_:])
        return fused[m.cv3](cat, out=out, copy_from=copy_from)

    def c2f(m, x):  # cv2(cat(chunk(cv1(x), 2) + [m_1(..), m_2(m_1(..)), ...]))
        c, n = m.c, len(m.m)
        cat = torch.empty((x.shape[0], (2 + n) * c, *x.shape[2:]), dtype=x.dtype, device=x.device,
                          memory_format=torch.channels_last)
        t = fused[m.cv1](x, out=cat[:, :2 * c], copy_from=c)
        for i, b in enumerate(m.m):
            t = b(t, out=cat[:, (2 + i) * c:(3 + i) * c], copy_from=0 if i < n - 1 else None)
        return m.cv2(cat)

    def sppf(m, x):  # cv2(cat(y0 = cv1(x), pool(y0), pool(pool(y0)), ...)) (+ x)
        c_, n, k = m.cv1.conv.out_channels, getattr(m, "n", 3), m.m.kernel_size
        batch, _, height, width = x.shape
        cat = torch.empty((batch, (n + 1) * c_, height, width), dtype=x.dtype, device=x.device,
                          memory_format=torch.channels_last)
        fused[m.cv1](x, out=cat[:, :c_])
        for i in range(n):
            src, dst = cat[:, i * c_:(i + 1) * c_], cat[:, (i + 1) * c_:(i + 2) * c_]
            if _dense_nhwc(cat):
                _max_pool_kernel[(batch * height, triton.cdiv(width * c_, 1024))](
                    src, dst, height, width, C=c_, STRIDE=cat.shape[1], K=k, BLOCK=1024)
            else:
                dst.copy_(m.m(src))
        return fused[m.cv2](cat, x if getattr(m, "add", False) else None)

    def same_size(conv):  # a stride-1 convolution that keeps the spatial size
        k, p = conv.kernel_size, conv.padding
        return (conv.stride == (1, 1) and conv.dilation == (1, 1)
                and 2 * p[0] == k[0] - 1 and 2 * p[1] == k[1] - 1)

    blocks = {}  # block -> (rewritten forward, output channels)
    for m in model.modules():
        if type(m) is Bottleneck and m.cv2 in fused and same_size(m.cv1.conv) and same_size(m.cv2.conv):
            blocks[m] = (types.MethodType(bottleneck, m), m.cv2.conv.out_channels)
    for m in model.modules():  # a C3k only if its bottlenecks are rewritten
        c_ = m.cv1.conv.out_channels if isinstance(m, C3) else 0
        if (isinstance(m, C3) and type(m).forward is C3.forward and len(m.m) and all(b in blocks for b in m.m)
                and all(cv in fused and same_size(cv.conv) for cv in (m.cv1, m.cv2)) and m.cv3 in fused
                and m.cv2.conv.out_channels == c_ and blocks[m.m[-1]][1] == c_):
            blocks[m] = (types.MethodType(c3, m), m.cv3.conv.out_channels)
    for m in model.modules():
        if (isinstance(m, C2f) and type(m).forward is C2f.forward and len(m.m) and m.cv1 in fused
                and same_size(m.cv1.conv) and m.cv1.conv.out_channels == 2 * m.c
                and all(b in blocks and blocks[b][1] == m.c for b in m.m)):
            m.forward = types.MethodType(c2f, m)
    for m in model.modules():
        p = getattr(m, "m", None)
        if (type(m) is SPPF and m.cv1 in fused and m.cv2 in fused and same_size(m.cv1.conv)
                and type(p) is torch.nn.MaxPool2d and p.kernel_size in (3, 5, 7) and p.stride in (1, (1, 1))
                and p.padding == p.kernel_size // 2 and p.dilation == 1 and not p.ceil_mode
                and not p.return_indices):
            m.forward = types.MethodType(sppf, m)
    for m, (forward, _) in blocks.items():
        m.forward = forward
    return len(fused)


def _dense_nhwc(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype == torch.float16 and t.dim() == 4 and t.numel() < 2 ** 31
               and t.is_contiguous(memory_format=torch.channels_last) for t in tensors)


def _install_upsample_merges(model) -> int:
    """Merge each nearest upsampling of a CUDA float16 model into its consumer, so that the upsampled tensor is never
    written: a Concat right after an Upsample layer (only it reads the layer's output) concatenates while upsampling
    (the Upsample layer passes its input on), and Proto26 adds its upsampled P4/P5 refinements to P3 in one pass. The
    same copies and float16 sums: bitwise identical. Returns the number of merges."""
    import torch.nn.functional as F
    from ultralytics.nn.modules.block import Proto, Proto26
    from ultralytics.nn.modules.conv import Concat

    block = 1024

    def upsample_cat(m, up, scale, x):  # Concat.forward of [Upsample input, b]
        a, b = x
        batch, ca, h, w = a.shape
        height, width = h * scale, w * scale
        if not (_dense_nhwc(a, b) and b.shape[0] == batch and b.shape[2:] == (height, width)
                and batch * height * width * (ca + b.shape[1]) < 2 ** 31):
            return torch.cat([type(up).forward(up, a), b], m.d)
        out = torch.empty((batch, ca + b.shape[1], height, width), dtype=a.dtype, device=a.device,
                          memory_format=torch.channels_last)
        _upsample_cat_kernel[(batch * height * width,)](
            a, b, out, width, CA=ca, CB=b.shape[1], S=scale, BLOCK_A=triton.next_power_of_2(ca),
            BLOCK_B=triton.next_power_of_2(b.shape[1]), num_warps=1)
        return out

    def proto26(m, x, return_semantic=True):
        if m.training or len(m.feat_refine) not in (1, 2) or len(x) != len(m.feat_refine) + 1:
            return Proto26.forward(m, x, return_semantic)
        feat, ups = x[0], [f(x[i + 1]) for i, f in enumerate(m.feat_refine)]
        batch, channels, height, width = feat.shape
        if (_dense_nhwc(feat, *ups) and all(
                u.shape == (batch, channels, height >> (i + 1), width >> (i + 1))
                and u.shape[2] << (i + 1) == height and u.shape[3] << (i + 1) == width for i, u in enumerate(ups))):
            out = torch.empty_like(feat)
            _upsample_add_kernel[(batch * height, triton.cdiv(width * channels, block))](
                feat, ups[0], ups[-1], out, height, width,
                C=channels, SA=2, SB=4 if len(ups) == 2 else 0, BLOCK=block)
            feat = out
        else:
            for i, u in enumerate(ups):  # Proto26.forward
                feat = feat + F.interpolate(u, scale_factor=2 ** (i + 1), mode="nearest")
        return Proto.forward(m, m.feat_fuse(feat))

    count = 0
    layers = list(model.model)
    for i, m in enumerate(layers[1:], 1):
        up = layers[i - 1]
        if (type(m) is Concat and m.d == 1 and isinstance(m.f, list) and len(m.f) == 2 and m.f[0] == -1
                and type(up) is torch.nn.Upsample and up.mode == "nearest" and up.size is None
                and up.scale_factor in (2.0, 4.0) and not up.recompute_scale_factor and up.i not in model.save):
            up.forward = lambda x: x  # upsampled by the Concat
            m.forward = (lambda x, m=m, up=up, scale=int(up.scale_factor): upsample_cat(m, up, scale, x))
            count += 1
    for m in model.modules():
        if type(m) is Proto26:
            m.forward = types.MethodType(proto26, m)
            count += 1
    return count


def _letterbox_layout(predictor, shape: tuple[int, int]):
    """(output shape, content rows, content columns) of the predictor's pre_transform (Ultralytics LetterBox) of an
    image of ``shape`` (h, w), or None where _letterbox_into does not reproduce it: an image of the model size is
    passed through, and the layout is only used if it reproduces pre_transform byte for byte on a patterned image."""
    from ultralytics.data.augment import LetterBox

    if shape == tuple(predictor.imgsz):
        return None
    model = predictor.model
    params = LetterBox(predictor.imgsz, auto=bool(predictor.args.rect) and not predictor.scale_fill
                       and (model.format == "pt" or getattr(model, "dynamic", False)),
                       scale_fill=predictor.scale_fill, stride=model.stride).get_params(
        {"img": np.broadcast_to(np.uint8(0), (*shape, 3))})
    (w, h), top, left = params["new_unpad"], params["top"], params["left"]
    layout = ((top + h + params["bottom"], left + w + params["right"], 3), slice(top, top + h), slice(left, left + w))
    probe = np.resize(np.arange(251, dtype=np.uint8), (*shape, 3))  # a prime period: every neighbourhood differs
    expected = predictor.pre_transform([probe])[0]
    return layout if np.array_equal(_letterbox_into(probe, layout, np.empty(layout[0], np.uint8)), expected) else None


def _letterbox_into(image: np.ndarray, layout, out: np.ndarray) -> np.ndarray:
    """LetterBox of ``image`` written into ``out`` (_letterbox_layout): the resize writes into the content region
    directly (OpenCV releases the GIL for it), then the borders get the padding value."""
    import cv2

    _, rows, cols = layout
    content = out[rows, cols]
    if content.shape[:2] == image.shape[:2]:  # LetterBox does not resize an image of the content size
        content[...] = image
    else:
        cv2.resize(image, content.shape[1::-1], dst=content, interpolation=cv2.INTER_LINEAR)
    out[:rows.start] = 114
    out[rows.stop:] = 114
    out[rows, :cols.start] = 114
    out[rows, cols.stop:] = 114
    return out


def native_mask_shape(height: int, width: int, imgsz: int) -> tuple[int, int]:
    """The mask grid: the image content inside the letterbox (4x the prototype grid), round(h * g) x round(w * g)
    with g = min(imgsz / h, imgsz / w, 1)."""
    gain = min(imgsz / height, imgsz / width, 1.0)
    return max(round(height * gain), 1), max(round(width * gain), 1)


_BIT_WEIGHTS: dict[torch.device, torch.Tensor] = {}
_PACK_MAGIC = 0x8040201008040201 - (1 << 64)  # 0x8040201008040201 as a signed int64


def _pack_masks_device(masks: torch.Tensor) -> torch.Tensor:
    """Pack boolean (n, h, w) masks on their device as (n, ceil(h * w / 8)) uint8, most significant bit first.

    Overwrites ``masks``. For 0/1 bytes b0..b7 read as one little-endian int64 x, bits 56..63 of
    x * 0x8040201008040201 are b0 b1 ... b7 (the partial products below bit 56 occupy distinct bits, so no carry
    reaches them): the byte np.packbits makes.
    """
    n, h, w = masks.shape
    masks = masks.view(torch.uint8)
    if (h * w) % 8 == 0 and masks.is_contiguous() and sys.byteorder == "little":
        try:
            words = masks.view(n, h * w).view(torch.int64)
        except RuntimeError:  # storage offset not aligned to 8 bytes
            pass
        else:
            return words.mul_(_PACK_MAGIC).bitwise_right_shift_(56).to(torch.uint8)
    flat = masks.reshape(n, h * w)
    pad = (-flat.shape[1]) % 8
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    weights = _BIT_WEIGHTS.get(flat.device)
    if weights is None:
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=flat.device)
        _BIT_WEIGHTS[flat.device] = weights
    bits = flat.reshape(n, flat.shape[1] // 8, 8).ne(0).to(torch.uint8)
    return bits.mul_(weights).sum(dim=2, dtype=torch.uint8)


def _dense_single_image_qkv(module, inputs, output: torch.Tensor) -> torch.Tensor:
    """Keep each attention head's keys and values contiguous for single-image CUDA inference."""
    # With channels_last QKV, flattening batch and heads for matmul interleaves the heads when B=1.
    # This can fault in cuBLAS FP16 strided batched GEMM on rectangular inputs (COCO calibration).
    # For B>1 PyTorch already repacks the operands when flattening them.
    return output.contiguous() if output.shape[0] == 1 else output


class _GraphedInference:
    """Replay ``predictor.inference`` (the model forward) from CUDA graphs.

    One graph per input shape (batch size): a shape is captured the second time it occurs, so one-off batch sizes
    (a scene's last partial batch, partially cached batches) run eagerly; at most ``MAX_GRAPHS`` are kept. A replay
    runs the captured kernels on a static copy of the input; the head's recorded posteriors are restored to the
    graph's outputs. Tensors the graph reads but did not allocate (anchors cached by the head per input shape, the
    prompt embeddings) are kept alive with the graph. Any capture failure turns graphs off for this predictor.
    """
    MAX_GRAPHS = 4
    MIN_USES = 2
    WARMUP = 3

    def __init__(self, predictor):
        self.predictor = predictor
        self.eager = predictor.inference
        self.graphs: dict[tuple, tuple] = {}
        self.uses: dict[tuple, int] = {}
        self.failed = False
        predictor.inference = self

    def __call__(self, im, *args, **kwargs):
        p = self.predictor
        if (self.failed or args or kwargs or not isinstance(im, torch.Tensor)
                or im.device.type != "cuda" or p.args.augment or p.args.embed or p.args.visualize
                or torch.cuda.is_current_stream_capturing()):
            return self.eager(im, *args, **kwargs)
        model = p.model.model
        head = model.model[-1]
        pe = getattr(model, "pe", None)
        key = (tuple(im.shape), im.dtype, im.device, id(head), id(pe), getattr(head, "max_det", None),
               getattr(head, "agnostic_nms", None))
        entry = self.graphs.get(key)
        if entry is None:
            uses = self.uses[key] = self.uses.get(key, 0) + 1
            if uses < self.MIN_USES or len(self.graphs) >= self.MAX_GRAPHS:
                return self.eager(im)
            try:
                entry = self.graphs[key] = self._capture(im, head, model, pe)
            except Exception as exc:  # noqa: BLE001 - any capture problem: run eagerly from now on
                self.failed = True
                self.graphs.clear()
                warnings.warn(f"YOLOE CUDA graph capture failed ({exc!r}); running the model eagerly",
                              RuntimeWarning, stacklevel=2)
                return self.eager(im)
        graph, static_in, static_out, posteriors, _alive = entry
        static_in.copy_(im)
        graph.replay()
        head.posteriors, head.posteriors_one2many, head.one2many_logits = posteriors
        return static_out

    def _capture(self, im, head, model, pe):
        device = im.device
        static_in = im.clone()
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):  # warm up off the capture (cuDNN/cuBLAS setup, per-shape anchors)
            for _ in range(self.WARMUP):
                self.eager(static_in)
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_out = self.eager(static_in)
        posteriors = (head.posteriors, getattr(head, "posteriors_one2many", None),
                      getattr(head, "one2many_logits", None))
        if posteriors[0] is None:
            raise RuntimeError("the captured forward did not record class posteriors")
        # Detect caches anchors/strides per input shape and replaces them when another shape runs eagerly: keep
        # the captured ones (and the prompt embeddings) alive, or a replay would read freed memory.
        alive = (head, model, pe, getattr(head, "anchors", None), getattr(head, "strides", None))
        return graph, static_in, static_out, posteriors, alive


def _install_bfloat16_head(head) -> None:
    """models.cpu_precision bfloat16: the model runs under CPU autocast (bfloat16 convolutions), except for what the
    predictions are read from, made in float32 from the bfloat16 features: the head's output convolutions (boxes, mask
    coefficients and class embeddings of each branch, the prototypes), the prompt similarities, the anchors and the
    box decoding. The head runs with autocast off; its other convolutions turn it on for themselves."""
    from ultralytics.nn.modules.conv import Conv

    finals = set()
    for name in ("one2one_cv2", "one2one_cv3", "one2one_cv5", "cv2", "cv3", "cv5"):
        branches = getattr(head, name, None)
        if isinstance(branches, torch.nn.ModuleList):
            finals.update(b[-1] for b in branches if isinstance(b, torch.nn.Sequential) and len(b))
    proto_out = getattr(getattr(head, "proto", None), "cv3", None)
    if isinstance(proto_out, Conv):
        finals.add(proto_out.conv)

    def autocast(module, enabled):
        forward = module.forward

        def run(x, *args, **kwargs):
            if not enabled:
                return forward(x.float(), *args, **kwargs)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return forward(x, *args, **kwargs)

        module.forward = run

    for m in head.modules():
        if type(m) in (torch.nn.Conv2d, torch.nn.ConvTranspose2d):
            autocast(m, m not in finals)
    forward = head.forward

    def head_forward(x, *args, **kwargs):
        with torch.autocast("cpu", enabled=False):
            return forward([t.float() if t.is_floating_point() else t for t in x], *args, **kwargs)

    head.forward = head_forward


_OPENMP_REGION = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


@functools.lru_cache(maxsize=1)
def _libgomp():
    """PyTorch's OpenMP runtime where it is libgomp (Linux wheels), the only one this process has loaded (with two, it
    is unknown which one PyTorch uses); None otherwise."""
    try:
        with open("/proc/self/maps") as fh:
            paths = {line.split()[-1] for line in fh if "/libgomp" in line}
        if len(paths) != 1:
            return None
        runtime = ctypes.CDLL(paths.pop())
        for name in ("GOMP_parallel", "omp_get_thread_num", "omp_get_num_threads", "omp_get_max_threads"):
            getattr(runtime, name)
    except (OSError, AttributeError):
        return None
    runtime.GOMP_parallel.argtypes = (_OPENMP_REGION, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)
    runtime.GOMP_parallel.restype = None
    return runtime


def _nhwc(x: torch.Tensor) -> np.ndarray:
    """A float32 NHWC (channels_last) tensor or a channel slice of one as an array [B, H, W, C] (no copy)."""
    if x.stride(1) != 1:
        x = x.contiguous(memory_format=torch.channels_last)
    return x.permute(0, 2, 3, 1).numpy()


class _CpuKernels:
    """models.cpu_kernels native: the C++ core's float32 kernels (cpu_kernels.hpp) in place of PyTorch's, for a fused
    NHWC model on the CPU. They run on the calling thread's OpenMP team, PyTorch's. Copies of one model may share them
    (their weights are immutable).

    * In float32, the 3x3 convolutions at stride 1 with SiLU by Winograd: 2.2-3 times as fast as oneDNN's
      (8 streams of 4 cores, EPYC 9355), which were 37% of the float32 forward pass. Their rounding error is about
      twice that of the direct sum, 1000 times below that of bfloat16.
    * The highest one-to-one class score of each anchor, folding the class embedding into the prompt matrix.
    * Full class posteriors of both branches only for detections (16-23 per image of 3234 anchors).
      In float32, boxes and mask coefficients are also evaluated just at those anchors."""

    @staticmethod
    def available() -> bool:
        """Whether this build has the kernels and the libgomp found is the runtime PyTorch uses: its team size on this
        thread is then PyTorch's (with another OpenMP runtime, the kernels would run on a second, unpinned team)."""
        if not _core.cpu_kernels_available() or _libgomp() is None:
            return False
        threads = torch.get_num_threads()  # first: ATen sets a thread's team size on its first use
        return _libgomp().omp_get_max_threads() == threads

    def __init__(self, confidence: float):
        runtime = _libgomp()
        self.runtime = _core.OpenMPRuntime(*(
            ctypes.cast(getattr(runtime, name), ctypes.c_void_p).value
            for name in ("GOMP_parallel", "omp_get_thread_num", "omp_get_num_threads")))
        self.confidence = confidence
        self.convolutions: dict[str, object] = {}  # WinogradConv by module name
        self.branches: dict[str, list] = {}  # PixelBranch per level by head module
        self.projections: list = []  # one-to-one PromptScores per level
        self.prompts = None  # one-to-many PromptScores shared by all levels

    def install(self, model, head, *, include_one2many: bool, bfloat16: bool = False) -> None:
        """Run the model's forward pass with the kernels; the weights they hold are dropped from its modules."""
        from ultralytics.nn.modules.conv import Conv

        self._install_head(model, head, include_one2many, bfloat16)
        if bfloat16:
            # Keep autocast and the original rounding in the box, mask and one-to-many branches.
            _install_bfloat16_head(head)
            return
        for name, m in model.named_modules():
            if not (isinstance(m, Conv) and not hasattr(m, "bn")
                    and type(m.act) in (torch.nn.SiLU, torch.nn.Identity)):
                continue  # (a fused Conv has its BatchNorm folded into its convolution)
            c = m.conv
            if not (type(c) is torch.nn.Conv2d and c.kernel_size == (3, 3) and c.stride == c.padding == c.dilation
                    == (1, 1) and c.groups == 1 and c.padding_mode == "zeros" and c.bias is not None
                    and _core.WinogradConv.supports(c.in_channels, c.out_channels)):
                continue
            if name not in self.convolutions:
                self.convolutions[name] = _core.WinogradConv(
                    c.weight.detach().contiguous().numpy(), c.bias.detach().numpy(), type(m.act) is torch.nn.SiLU)
            m.forward = functools.partial(self._convolve, self.convolutions[name], c.out_channels)
            c.weight = None

    def _convolve(self, kernel, channels: int, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty((x.shape[0], channels, *x.shape[2:]), memory_format=torch.channels_last)
        kernel.run(_nhwc(x), _nhwc(y), torch.get_num_threads(), self.runtime)
        return y

    @staticmethod
    def _project_prompts(prompts, conv, norm):
        """Compose a class branch's final 1x1 convolution, eval BatchNorm and fixed prompt similarities.

        For every pixel, P @ BN(W @ x + b) = (P * scale) @ W @ x + P @ shift. Compute the two constant
        terms once in double precision so the hot path needs only one float32 matrix product per level.
        """
        if (type(conv) is not torch.nn.Conv2d or conv.kernel_size != (1, 1) or conv.stride != (1, 1)
                or conv.padding != (0, 0) or conv.groups != 1 or conv.bias is None
                or type(norm) is not torch.nn.BatchNorm2d or norm.training or not norm.track_running_stats
                or not norm.affine):
            raise RuntimeError("unexpected YOLOE class projection")
        scale = norm.weight.double() / (norm.running_var.double() + norm.eps).sqrt()
        shift = norm.bias.double() + scale * (conv.bias.double() - norm.running_mean.double())
        p = prompts.double()
        weight = (p * scale) @ conv.weight.double().flatten(1)
        return _core.PromptScores(weight.float().contiguous().numpy(), (p @ shift).float().numpy())

    def _install_head(self, model, head, include_one2many: bool, bfloat16: bool) -> None:
        """_install_fast_head's forward pass with native prompt scoring. Rows below the confidence
        threshold are discarded by _InferencePipeline._forward and do not need posteriors."""
        prompts = torch.nn.functional.normalize(model.get_cls_pe(head.get_tpe(None), None), dim=-1, p=2)[0]
        if include_one2many and self.prompts is None:
            self.prompts = _core.PromptScores(prompts.detach().contiguous().numpy())
        if not self.projections:
            self.projections = [self._project_prompts(prompts, branch[-1], contrastive.norm)
                                for branch, contrastive in zip(head.one2one_cv3, head.one2one_cv4)]
        for branch in head.one2one_cv3:
            branch[-1] = torch.nn.Identity()
        if not bfloat16:
            for name in ("one2one_cv2", "one2one_cv5", *(("cv3",) if include_one2many else ())):
                if name not in self.branches:
                    self.branches[name] = [self._pixel_branch(branch) for branch in getattr(head, name)]
            for name in (*self.branches, "cv2", "cv3", "cv5"):  # (the one-to-many boxes and coefficients are never read)
                setattr(head, name, torch.nn.ModuleList())  # not None: the head's ``end2end`` checks them
        classes, coordinates = int(prompts.shape[0]), 4 * head.reg_max

        def similarity(contrastive):  # a BNContrastiveHead's scale and bias
            return float(contrastive.logit_scale.exp()), float(contrastive.bias)

        one2one = [similarity(c) for c in head.one2one_cv4]
        one2many = [similarity(c) for c in head.cv4] if include_one2many else None

        def forward(x):
            feats, threads = x[:3], torch.get_num_threads()
            images, levels = feats[0].shape[0], [f.shape[2] * f.shape[3] for f in feats]
            head.nc, head.no = classes, classes + coordinates
            embeddings = [_nhwc(head.one2one_cv3[i](f).float()) for i, f in enumerate(feats)]
            scores, labels = torch.empty((images, sum(levels))), torch.empty((images, sum(levels)), dtype=torch.int64)
            for i, (z, score, label) in enumerate(zip(embeddings, scores.split(levels, 1), labels.split(levels, 1))):
                self.projections[i].best(z, *one2one[i], score.numpy(), label.numpy(), threads, self.runtime)
            # The head's get_topk_index with agnostic_nms: the anchors of the highest scores, one label each.
            confidence, index = scores.topk(min(head.max_det, sum(levels)), dim=1)
            image, row = (confidence > self.confidence).nonzero(as_tuple=True)
            anchor = index[image, row]
            boxes = torch.zeros((images, coordinates, sum(levels)))
            coefficients = torch.zeros((*index.shape, head.nm))
            posteriors = torch.zeros((1 + include_one2many, *index.shape, classes))
            for i, start in enumerate(itertools.accumulate(levels[:-1], initial=0)):
                at = ((anchor >= start) & (anchor < start + levels[i])).nonzero().squeeze(1)
                if not len(at):
                    continue
                b, r, a = image[at], row[at], anchor[at]
                pixel = (a - start).numpy()

                def branch(name):
                    if bfloat16:
                        # PixelBranch is float32. Preserve the BF16 convolutions and select their outputs.
                        z = getattr(head, name)[i](feats[i])
                        return z.flatten(2).transpose(1, 2)[b, a - start]
                    return torch.from_numpy(self.branches[name][i].run(
                        _nhwc(feats[i]), b.numpy(), pixel, threads, self.runtime))

                def class_posteriors(projection, z, parameters):
                    return torch.from_numpy(projection.all(z[None, None], *parameters, threads, self.runtime))

                boxes[b, :, a] = branch("one2one_cv2")
                coefficients[b, r] = branch("one2one_cv5")
                z = embeddings[i]
                posteriors[0, b, r] = class_posteriors(
                    self.projections[i], z.reshape(images, -1, z.shape[3])[b.numpy(), pixel], one2one[i])
                if include_one2many:
                    z = head.cv4[i].norm(branch("cv3")[:, :, None, None])
                    posteriors[1, b, r] = class_posteriors(self.prompts, z.flatten(1).numpy(), one2many[i])
            head.posteriors, head.one2many_logits = posteriors[0], None
            head.posteriors_one2many = posteriors[1] if include_one2many else None
            decoded = head._get_decode_boxes({"boxes": boxes, "feats": feats}).permute(0, 2, 1)
            predictions = torch.cat([head._gather(decoded, index), confidence[..., None],
                                     labels.gather(1, index)[..., None].float(), coefficients], dim=-1)
            return (predictions, head.proto(feats, return_semantic=False)), {}

        head.forward = forward

    @staticmethod
    def _pixel_branch(branch):
        """The PixelBranch of a head's branch: fused Convs, depthwise or dense, and plain convolutions in sequence."""
        from ultralytics.nn.modules.conv import Conv

        kernel, owned = _core.PixelBranch(), set()
        for m in branch.modules():
            if isinstance(m, Conv):
                owned.add(m.conv)
            if isinstance(m, Conv) or (type(m) is torch.nn.Conv2d and m not in owned):
                c, act = (m.conv, type(m.act)) if isinstance(m, Conv) else (m, torch.nn.Identity)
                depthwise = c.groups > 1
                if (hasattr(m, "bn") or act not in (torch.nn.SiLU, torch.nn.Identity) or c.stride != (1, 1)
                        or c.dilation != (1, 1) or c.padding != tuple(k // 2 for k in c.kernel_size)
                        or c.padding_mode != "zeros" or c.groups not in (1, c.out_channels) or c.bias is None):
                    raise RuntimeError(f"unexpected convolution in a branch of the YOLOE head: {m}")
                kernel.add(c.weight.detach().contiguous().numpy(), c.bias.detach().numpy(), depthwise,
                           act is torch.nn.SiLU)
        return kernel


class _OpenMPTeam:
    """The OpenMP team of the calling thread's parallel regions of ``len(cpus)`` threads, pinned one thread per CPU:
    thread i (the calling thread is thread 0) to ``cpus[i]``. libgomp keeps a thread's team and reuses its threads in
    the same order for its later parallel regions of that size (PyTorch's, oneDNN's and MKL's), so they stay pinned.
    A smaller region in between would end the team's extra threads, and those libgomp makes again later inherit the
    calling thread's CPU: ``check`` (before each forward pass, on the calling thread) pins the team again where one
    of its threads has ended (the scene runs of the three datasets kept their teams: it costs a few system calls).
    Only for PyTorch's OpenMP runtime where it is known (_libgomp), whose team size the caller has just set on this
    thread (torch.set_num_threads(len(cpus))); ``pinned`` is False where the team is not pinned."""

    def __init__(self, cpus: tuple[int, ...]):
        self.cpus, self.threads, self.pinned = cpus, [], False
        # Another team size: not the runtime PyTorch set it of (it uses another one), and pinning this thread to one
        # CPU would confine the team PyTorch's runtime makes from it later to that CPU.
        if _libgomp() is not None and _libgomp().omp_get_max_threads() == len(cpus):
            self.pinned = self._pin()

    def _pin(self) -> bool:
        threads = [0] * len(self.cpus)

        def pin(_):
            i = _libgomp().omp_get_thread_num()
            os.sched_setaffinity(0, {self.cpus[i]})
            threads[i] = threading.get_native_id()

        _libgomp().GOMP_parallel(_OPENMP_REGION(pin), None, len(self.cpus), 0)
        self.threads = threads
        return all(threads)

    def check(self) -> None:
        """Pin the team again if libgomp has ended one of its threads (they would be remade on the first CPU)."""
        if self.pinned and not all(os.path.exists(f"/proc/self/task/{tid}") for tid in self.threads[1:]):
            self.pinned = self._pin()


class _CpuStreams:
    """Concurrent CPU inference streams: a thread per group of physical cores (runtime.workers.cpu_stream_groups),
    restricted to them, with its own copy of the predictor's modules (the weights: one copy per CPU package) and an
    OpenMP team of one thread per core, each pinned to its core (_OpenMPTeam). The forward passes of a stream's team
    (oneDNN, MKL, ATen and _CpuKernels) stay on its cores and in their memory, instead of every pass spreading over
    every core: forward passes of 64 ScanNet frames on 32 physical cores of two sockets took 1.27 s with one team of
    48 unpinned threads, 0.67 s in 8 streams of 4 pinned threads (passes of 8 frames, models.cpu_kernels torch).

    Every stream has the same number of threads (the cores' groups are of one size), so that a frame's prediction does
    not depend on the stream that makes it."""

    def __init__(self, yoloe: YoloE, backend, groups: tuple[tuple[int, ...], ...]):
        self.y = yoloe
        self.groups = groups
        self.pool = [ThreadPoolExecutor(1, thread_name_prefix=f"ov3d-yoloe{i}") for i in range(len(groups))]
        self.teams: dict[int, _OpenMPTeam] = {}  # by stream thread
        threads = torch.get_num_threads()
        # One set of weights per CPU package, in its memory: its first stream copies them, on its own thread, and the
        # others share them. Before the predictor's model is prepared (YoloE._setup_predictor): each stream prepares
        # its own copy of the modules.
        package = {cpu: package for package, cpu in physical_cores({g[0] for g in groups}) or ()}
        packages: dict[int, list[int]] = {}
        for i, cpus in enumerate(groups):
            packages.setdefault(package.get(cpus[0], 0), []).append(i)
        shared = {streams[0]: ({}, yoloe._make_kernels()) for streams in packages.values()}
        self.models = [None] * len(groups)
        for first in (True, False):
            started = {i: self.pool[i].submit(self._start, groups[i], backend, *shared[streams[0]])
                       for streams in packages.values() for i in (streams[:1] if first else streams[1:])}
            for i, future in started.items():
                self.models[i] = future.result()
        # torch.set_num_threads on a stream's thread also sets the count that threads using ATen for the first time
        # later start with: back to this thread's.
        torch.set_num_threads(threads)
        self.turn = 0

    def _start(self, cpus: tuple[int, ...], backend, weights: dict[int, torch.Tensor], kernels: _CpuKernels | None):
        """On the stream's thread: restrict it to its cores, size and pin its OpenMP team, copy and prepare the model.
        ``weights``: the package's copies of the model's tensors, by the id of the original (filled by its first
        stream)."""
        torch.get_num_threads()  # ATen sets a thread's OpenMP team size on its first use: before it is set here
        os.sched_setaffinity(0, cpus)
        torch.set_num_threads(len(cpus))
        self.teams[threading.get_ident()] = _OpenMPTeam(cpus)  # (after setting the team size, which it checks)
        with torch.inference_mode():
            # Without the head's modules for visual prompts and for text prompts other than the vocabulary's
            # (_install_fast_head caches its prompt embeddings) and the prototypes' semantic branch (training only):
            # none of them runs in a forward pass.
            head = backend.model.model[-1]
            unused = (getattr(head, "savpe", None), getattr(head, "reprta", None),
                      getattr(getattr(head, "proto", None), "semseg", None))
            copies = {**weights, **{id(m): None for m in unused if isinstance(m, torch.nn.Module)}}
            model = copy.deepcopy(backend, copies)
            head = model.model.model[-1]
            if self.y.posterior_heads == "mean":
                _keep_one2many(head)
            head.get_topk_index = types.MethodType(_topk_with_posteriors, head)
            head.posteriors = None
            if not weights:
                model.model.to(memory_format=torch.channels_last)
                weights.update((id(t), copies[id(t)]) for t in (*backend.model.parameters(), *backend.model.buffers())
                               if id(t) in copies)  # (not the unused modules')
            self.y._prepare(model.model, head, kernels)
        return model

    def split(self, start: int, stop: int) -> list[tuple[int, int]]:
        """The forward passes of frames [start, stop) (a batch): as many as there are streams to run them, of about
        two frames per core of a stream, of equal sizes (a batch of 16 on 8 streams of 4 cores: 2 passes of 8, run
        concurrently; on 4 streams of 8 cores: one pass)."""
        n = stop - start
        passes = max(1, min(len(self.pool), -(-n // (2 * len(self.groups[0])))))
        bounds = [start + n * i // passes for i in range(passes + 1)]
        return list(zip(bounds[:-1], bounds[1:]))

    def submit(self, fn, *args):
        """Run ``fn(model, *args)`` on the next stream in turn; returns its future."""
        i, self.turn = self.turn, (self.turn + 1) % len(self.pool)
        return self.pool[i].submit(self._run, fn, self.models[i], *args)

    def _run(self, fn, model, *args):
        self.teams[threading.get_ident()].check()
        return fn(model, *args)


class _InferencePipeline:
    """Batch inference with device-side mask packing and CUDA-specific transfer and aggregation optimizations."""

    def __init__(self, yoloe: YoloE):
        self.y = yoloe
        self.lock = threading.Lock()
        # class_prompts emits each class's synonyms consecutively, in vocabulary order.
        counts = np.bincount(yoloe.prompt_owner, minlength=len(yoloe.class_names))
        if (counts < 1).any():
            raise ValueError("every class needs at least one prompt")
        offsets = np.r_[0, counts.cumsum()]
        self.prompt_offsets = torch.from_numpy(offsets).to(yoloe.device)
        self.prompt_max_syn = int(counts.max())
        # The postprocessing has a stream of its own: it overlaps the forward passes submitted after its batch, and
        # waiting for its results does not wait for them.
        self.stream = torch.cuda.Stream(yoloe.device) if yoloe.device.type == "cuda" else None
        # So does the input's upload and conversion: they overlap the previous batch's forward pass.
        self.input_stream = torch.cuda.Stream(yoloe.device) if yoloe.device.type == "cuda" else None
        self.cpu_streams: _CpuStreams | None = None  # on CPU, made with the predictor (YoloE._setup_predictor)

    def _class_posteriors(self, posteriors: list[torch.Tensor]) -> torch.Tensor:
        p = posteriors[0].float()
        if len(posteriors) == 2:
            p = 0.5 * (p + posteriors[1].float())
        if self.y.prompt_mode == "names":
            return p
        if not len(p):
            return p.new_empty((0, len(self.y.class_names)))
        # Average prompt logits in float64, preserving the clipping and prompt order of the model.
        p = p.double().clamp_(1e-7, 1 - 1e-7)
        logits = p.log() - (-p).log1p()
        offsets = self.prompt_offsets.expand(len(p), -1)
        means = torch.segment_reduce(logits, "mean", offsets=offsets, axis=1)
        return means.sigmoid().float()

    def _class_posteriors_indexed(self, posteriors: list[torch.Tensor],
                                  image: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        """Gather selected anchor posteriors and aggregate per-class prompts (fused Triton path on CUDA)."""
        n_masks = int(image.shape[0])
        n_classes = len(self.y.class_names)
        if not n_masks:
            return posteriors[0].new_empty((0, n_classes), dtype=torch.float32)
        p0 = posteriors[0]
        has_p1 = len(posteriors) == 2
        p1 = posteriors[1] if has_p1 else p0
        if (_HAS_TRITON and p0.is_cuda and self.y.prompt_mode != "names"
                and p0.stride(-1) == 1 and p1.stride(-1) == 1 and self.prompt_max_syn <= 16):
            out = torch.empty((n_masks, n_classes), dtype=torch.float32, device=p0.device)
            block_c = 32
            grid = (n_masks, triton.cdiv(n_classes, block_c))
            _class_posteriors_kernel[grid](
                p0, p1, image, row, self.prompt_offsets, out,
                n_classes,
                p0.stride(0), p0.stride(1), p1.stride(0), p1.stride(1), out.stride(0),
                HAS_P1=has_p1, MAX_SYN=self.prompt_max_syn, BLOCK_C=block_c, num_warps=1,
            )
            return out
        return self._class_posteriors([q[image, row] for q in posteriors])

    def submit(self, sizes: list[tuple[int, int]], frames: list[torch.Tensor], frame_ids: list[int]) -> list:
        """Enqueue the forward passes of letterboxed frames, one per run of at most ``batch`` frames of one image
        size (a scene's frames share theirs): per run (image size, frame ids, _forward's outputs); with CPU streams,
        the futures of the predictions of each run's passes (_CpuStreams.split; _predict on a stream)."""
        y = self.y
        with self.lock, device_scope(y.device), torch.inference_mode():
            runs = []
            for start in range(0, len(frames), y.batch):
                stop = min(start + y.batch, len(frames))
                first = start
                for last in range(start + 1, stop + 1):
                    if last < stop and sizes[last] == sizes[first]:
                        continue
                    if self.cpu_streams is not None:
                        for a, b in self.cpu_streams.split(first, last):
                            runs.append(self.cpu_streams.submit(self._predict, sizes[first], frames[a:b],
                                                                frame_ids[a:b]))
                    else:
                        runs.append((sizes[first], frame_ids[first:last], self._forward(frames[first:last])))
                    first = last
            return runs

    def _predict(self, model, size: tuple[int, int], frames: list[torch.Tensor], frame_ids: list[int]):
        """On a CPU stream: the predictions of a pass over frames of one size, made with the stream's ``model``."""
        with torch.inference_mode():
            return self._to_host(size, frame_ids, *self._detect(size, *self._forward(frames, model)))

    def cancel(self, runs: list) -> None:
        """Discard submitted runs whose predictions will not be collected (their scene failed). With CPU streams, the
        passes that have not started are cancelled and the running ones waited for: none of them runs on into the
        passes submitted next (a pass of 8 frames takes 0.3-0.6 s), and none still holds the scene's frames. Their
        exceptions are dropped, and ``runs`` is emptied: a failed pass's future holds the exception, whose traceback
        holds the caller's frames and through them ``runs`` and the failed scene, which such a cycle would keep alive
        until the garbage collector runs. (On CUDA the forward passes are queued on the device already: nothing to
        do.)"""
        if self.cpu_streams is not None:
            for run in runs:
                run.cancel()
            wait(runs)
            runs.clear()

    def collect(self, runs: list) -> list[PackedPredictions]:
        """The predictions of submitted runs (their postprocessing, on its own stream)."""
        if self.cpu_streams is not None:
            # (No frame of a failed pass's traceback may hold its future: see cancel.)
            return list(itertools.chain.from_iterable(map(Future.result, runs)))
        with device_scope(self.y.device), torch.inference_mode(), torch.cuda.stream(self.stream):
            predictions = []
            for size, frame_ids, outputs in runs:
                predictions.extend(self._to_host(size, frame_ids, *self._detect(size, *outputs)))
            return predictions

    def _preprocess(self, frames: list[torch.Tensor], fp16: bool) -> torch.Tensor:
        """Ultralytics' BasePredictor.preprocess of letterboxed frames: uint8 BGR (H, W, 3) frames to one RGB
        (B, 3, H, W) batch in [0, 1], channels_last like the model. The permuted uint8 batch is a channels_last view
        already, which the flip and the conversion keep (Ultralytics flips a dense NCHW copy: the same values).
        On CUDA on the input stream, which the current stream (the forward pass's) then waits for."""
        stream = self.input_stream
        if stream is None:
            return self._convert(frames, fp16)
        with torch.cuda.stream(stream):
            im = self._convert(frames, fp16)
        current = torch.cuda.current_stream(self.y.device)
        current.wait_stream(stream)
        im.record_stream(current)
        return im

    def _convert(self, frames: list[torch.Tensor], fp16: bool) -> torch.Tensor:
        batch = torch.empty((len(frames), *frames[0].shape), dtype=torch.uint8, device=self.y.device)
        # From pinned memory (YoloE.letterbox): no host synchronisation; consecutive images of one staging buffer in
        # one copy (each copy releases and retakes the GIL, which the I/O threads contend for).
        first, step = frames[0], frames[0].numel()
        storage = first.untyped_storage().data_ptr()
        if all(f.untyped_storage().data_ptr() == storage and f.data_ptr() == first.data_ptr() + i * step
               and f.is_contiguous() for i, f in enumerate(frames)):
            batch.copy_(first.as_strided(batch.shape, (step, *first.stride())), non_blocking=True)
        else:
            for i, frame in enumerate(frames):
                batch[i].copy_(frame, non_blocking=True)
        im = batch.permute(0, 3, 1, 2).flip(1)  # BGR to RGB
        return (im.half() if fp16 else im.float()).div_(255)

    def _forward(self, frames: list[torch.Tensor], model=None):
        """Enqueue one batch of letterboxed frames through the predictor's forward pass: (model input size,
        predictions, prototypes and the class posteriors of each recorded head (copies: the next CUDA graph replay
        overwrites the graph's outputs), which predictions pass the confidence threshold, their number per image (on
        its way to the host) and an event recorded behind that transfer). The end-to-end head selects its top
        max(models.max_det, 300) anchors per image; all of them are candidates. ``model``: a CPU stream's copy of the
        predictor's model (_CpuStreams), run as the predictor runs its own."""
        y = self.y
        predictor, head = y.model.predictor, y._head
        inference = predictor.inference
        if model is not None:
            head = model.model.model[-1]
            inference = functools.partial(model, augment=predictor.args.augment, embed=predictor.args.embed)
        head.posteriors = None
        im = self._preprocess(frames, predictor.model.fp16)
        # models.cpu_precision bfloat16: the float32 model under CPU autocast, its predictions made in float32
        # (_install_bfloat16_head).
        with (torch.autocast("cpu", dtype=torch.bfloat16) if y.precision == "bfloat16" else contextlib.nullcontext()):
            (pred, protos), _ = inference(im)  # pred: (B, 300, 6 + coefficients)
        if head.posteriors is None:
            raise RuntimeError("YOLOE head did not record class posteriors")
        posteriors = [head.posteriors]
        if y.posterior_heads == "mean":
            if head.posteriors_one2many is None:
                raise RuntimeError("YOLOE head did not record one-to-many class posteriors")
            posteriors.append(head.posteriors_one2many)
        cuda = y.device.type == "cuda"
        if cuda:  # (an eager CPU forward pass returns new tensors)
            pred, protos, *posteriors = (t.clone() for t in (pred, protos, *posteriors))
        keep = pred[:, :, 4] > predictor.args.conf
        counts = keep.sum(1)
        counts = torch.empty(counts.shape, dtype=counts.dtype, pin_memory=cuda).copy_(counts, non_blocking=cuda)
        done = None
        if cuda:
            done = torch.cuda.Event()
            done.record()
        return tuple(im.shape[2:]), pred, protos, posteriors, keep, counts, done

    def _detect(self, size: tuple[int, int], input_size: tuple[int, int], pred: torch.Tensor, protos: torch.Tensor,
                posteriors: list[torch.Tensor], keep: torch.Tensor, counts: torch.Tensor, done):
        """The postprocessing of one forward pass (_forward) of images of one size, for the whole batch at once:
        (masks per image, the tensors _to_host transfers: bit-packed masks of all images on the mask grid, whether
        each is nonempty, their confidences and class posteriors).

        The detections are those of the predictor's postprocessing with ``retina_masks`` (confidence filter, boxes
        scaled to the image, prototype masks upsampled to the letterbox and cropped to its content and to the boxes,
        masks without a pixel dropped), from the same operations: every image contributes its mask logits on the
        prototype grid, and the upsampling, thresholding, cropping and packing run once over the masks of the batch.
        Masks are binarised at ``models.mask_logit`` instead of 0 (a constant prototype with coefficient ``-logit``
        shifts every mask logit before the linear upsampling) and made on the mask grid (YoloE.mask_shape) with the
        boxes scaled to it.
        """
        from ultralytics.utils import ops

        y = self.y
        height, width = size
        grid_h, grid_w = y.mask_shape(height, width)
        if done is not None:
            done.synchronize()  # the counts are on the host
            stream = torch.cuda.current_stream(y.device)
            stream.wait_event(done)
            for tensor in (pred, protos, keep, *posteriors):  # made on the forward pass's stream
                tensor.record_stream(stream)
        counts = counts.tolist()
        total = sum(counts)
        if not total:
            return counts, None
        # The kept rows by image, then by top-k row (the order of keep.nonzero(), without synchronising).
        index = torch.nonzero_static(keep.flatten(), size=total).squeeze(1)
        image, row = index // keep.shape[1], index % keep.shape[1]
        p = pred[image, row].float()
        boxes = ops.scale_boxes(input_size, p[:, :4], (height, width))
        if (grid_h, grid_w) != (height, width):
            boxes = boxes * boxes.new_tensor([grid_w / width, grid_h / height, grid_w / width, grid_h / height])
        coefficients = p[:, 6:]
        mh, mw = protos.shape[2:]
        # The letterbox content at the smallest upsampling (1, 2 or 4) that crops the padding on whole pixels,
        # resized to the mask grid (ops.process_mask_native), in chunks bounded by a pixel budget. Where the content
        # has the grid's size already (ScanNet), the resize (ops.scale_masks) would only copy it: it is skipped.
        gain = min(4 * mh / grid_h, 4 * mw / grid_w)
        pad = (4 * mh - max(round(grid_h * gain), 1)) | (4 * mw - max(round(grid_w * gain), 1))
        factor = 4 // math.gcd(4, pad | pad // 2)
        top, left, content_h, content_w = ops.letterbox_span((factor * mh, factor * mw), (grid_h, grid_w))
        resize = (content_h, content_w) != (grid_h, grid_w)
        can_triton_base = (
            _HAS_TRITON and pred.is_cuda and protos.stride(1) == 1 and protos.shape[1] == 32
            and grid_w % 8 == 0
        )
        can_triton_4x = can_triton_base and (
            (not resize and factor == 4 and left % 4 == 0)
            or (resize and factor == 1 and content_w * 4 == grid_w)
        )
        can_triton_2x2 = (
            can_triton_base and resize and factor == 2 and left % 2 == 0 and content_w * 2 == grid_w
        )
        if can_triton_4x or can_triton_2x2:
            coeff_c = coefficients.contiguous()
            row_bytes = grid_w // 8
            packed = torch.zeros((total, grid_h * row_bytes), dtype=torch.uint8, device=pred.device)
            nonempty_u8 = torch.zeros((total,), dtype=torch.uint8, device=pred.device)
            tile_h = 16
            grid = (total, triton.cdiv(grid_h, tile_h))
            if can_triton_4x:
                if not resize:
                    scale_y, bias_y, lo_y, hi_y = 0.25, (top + 0.5) * 0.25 - 0.5, 0.0, float(mh - 1)
                    x_off, clamp_lo_x, clamp_hi_x = left // 4, 0, mw - 1
                else:
                    scale_y = content_h / grid_h
                    bias_y = 0.5 * scale_y - 0.5 + top
                    lo_y, hi_y = float(top), float(top + content_h - 1)
                    x_off, clamp_lo_x, clamp_hi_x = left, left, left + content_w - 1
                _decode_crop_pack_4x_kernel[grid](
                    coeff_c, protos, image, boxes, packed, nonempty_u8,
                    coeff_c.stride(0), protos.stride(0), protos.stride(2), protos.stride(3),
                    boxes.stride(0), packed.stride(0),
                    grid_h, grid_w, row_bytes,
                    float(y.mask_logit),
                    scale_y, bias_y, lo_y, hi_y,
                    x_off, clamp_lo_x, clamp_hi_x,
                    K=32, TILE_H=tile_h, BLOCK_B=16,
                )
            else:
                scale_y = content_h / grid_h
                bias_y = 0.5 * scale_y - 0.5 + top
                _decode_crop_pack_2x2_kernel[grid](
                    coeff_c, protos, image, boxes, packed, nonempty_u8,
                    coeff_c.stride(0), protos.stride(0), protos.stride(2), protos.stride(3),
                    boxes.stride(0), packed.stride(0),
                    grid_h, grid_w, row_bytes,
                    float(y.mask_logit),
                    mh, mw, top, content_h, content_w, left // 2,
                    scale_y, bias_y,
                    K=32, TILE_H=tile_h, BLOCK_B=16,
                )
            nonempty = nonempty_u8.bool()
        elif pred.device.type == "cpu":
            # On the CPU, the C++ decoder (_core.decode_masks): the same operations per mask, inside its box only
            # and on the prototype pixels the box reads (most masks cover a small part of the grid), on the
            # calling thread (a CPU stream's). Its mask logits are summed in another order than the matrix product
            # below: a pixel at the threshold may differ (the provenance records "mask_decode").
            packed, nonempty = map(torch.from_numpy, _core.decode_masks(
                coefficients.numpy(), protos.float().permute(0, 2, 3, 1).numpy(), image.numpy(), boxes.numpy(),
                (grid_h, grid_w), factor, (top, left), (content_h, content_w), float(y.mask_logit)))
        else:
            protos_f = protos.float().flatten(2)
            logits, offset = [], 0
            for b, count in enumerate(counts):
                if count:
                    logits.append(coefficients[offset:offset + count] @ protos_f[b])
                    offset += count
            logits = torch.cat(logits).view(1, -1, mh, mw)
            masks = torch.empty((logits.shape[1], grid_h, grid_w), dtype=torch.bool, device=logits.device)
            step = max(1, 256_000_000 // (grid_h * grid_w + factor * factor * mh * mw))
            for i in range(0, len(masks), step):
                chunk = logits[:, i:i + step]
                if factor > 1:
                    chunk = torch.nn.functional.interpolate(chunk, scale_factor=factor, mode="bilinear")
                chunk = ops.scale_masks(chunk, (grid_h, grid_w)) if resize else \
                    chunk[..., top:top + grid_h, left:left + grid_w]
                torch.gt(chunk[0], y.mask_logit, out=masks[i:i + step])
            x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # ops.crop_mask
            columns = torch.arange(grid_w, device=masks.device, dtype=x1.dtype)[None, None, :]
            lines = torch.arange(grid_h, device=masks.device, dtype=x1.dtype)[None, :, None]
            masks &= (columns >= x1) & (columns < x2)
            masks &= (lines >= y1) & (lines < y2)
            packed = _pack_masks_device(masks)
            nonempty = packed.any(1)
        out_transfers = {"nonempty": nonempty, "packed": packed, "scores": p[:, 4],
                         "class_scores": self._class_posteriors_indexed(posteriors, image, row)}
        # Masks left without a pixel are dropped on the host (_to_host), which knows them from ``nonempty``.
        return counts, out_transfers

    def _to_host(self, size, frame_ids, counts, transfers) -> list[PackedPredictions]:
        """The detections of _detect as one PackedPredictions per image (class posteriors per vocabulary class)."""
        y = self.y
        cuda = y.device.type == "cuda"
        num_classes = len(y.class_ids)
        height, width = y.mask_shape(*size)  # the predictions' grid is the mask grid
        if transfers is not None:
            host: dict[str, np.ndarray] = {}
            for name, tensor in transfers.items():
                pinned = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=cuda)
                host[name] = pinned.copy_(tensor, non_blocking=cuda).numpy()
            if cuda:
                torch.cuda.current_stream(y.device).synchronize()
            nonempty = host.pop("nonempty").astype(bool)  # any() of uint8 rows is 0/1 uint8
            if not nonempty.all():
                counts = np.bincount(np.repeat(np.arange(len(counts)), counts)[nonempty],
                                     minlength=len(counts)).tolist()
                host = {name: rows[nonempty] for name, rows in host.items()}
            packed_rows, batch_scores, batch_classes = host["packed"], host["scores"], host["class_scores"]
            if not (batch_scores.min(initial=1) >= 0 and batch_scores.max(initial=0) <= 1):
                raise ValueError("scores must be finite and in [0, 1]")
            if (batch_classes.shape != (sum(counts), num_classes)
                    or not (batch_classes.min(initial=1) >= 0 and batch_classes.max(initial=0) <= 1)):
                raise ValueError("class_scores must be finite (N, C) values in [0, 1]")
        predictions, row = [], 0
        for frame_id, count in zip(frame_ids, counts):
            frame_id = int(frame_id)
            if frame_id < 0:
                raise ValueError("frame_id must be >= 0")
            if count == 0:
                row_bytes = (height * width + 7) // 8
                masks_packed = np.zeros((0, row_bytes), np.uint8)
                frame_scores = np.zeros(0, np.float32)
                class_scores = np.zeros((0, num_classes), np.float32)
            else:
                masks_packed = packed_rows[row:row + count]
                frame_scores = batch_scores[row:row + count]
                class_scores = batch_classes[row:row + count]
                row += count
            predictions.append(PackedPredictions(frame_id, height, width, masks_packed, frame_scores, class_scores))
        return predictions


class YoloE:
    """YOLOE-26l-seg with text prompts, run in float16 on CUDA (elsewhere float32, or bfloat16 autocast with
    models.cpu_precision) with an NHWC (channels_last) model on rectangular letterboxed input (padded to the model
    stride only), making masks on the native grid (native_mask_shape): the prediction cache key records all four, and
    the kernels of the CPU forward passes (models.cpu_kernels, _CpuKernels).

    ``lazy``: the model is loaded by the first ``letterbox`` instead (a cached-replay run whose frames are all cached
    never needs it). The provenance does not depend on it, except that making the prompt embeddings (on their first
    use) needs the model.
    """

    def __init__(self, cfg: dict, device: torch.device | str, *, lazy: bool = False):
        self.device = torch.device(device)
        m = cfg["models"]
        self.batch = int(m["batch"])
        if self.batch < 1 or int(m["imgsz"]) < 1 or int(m["max_det"]) < 1:
            raise ValueError("models.batch, imgsz and max_det must be positive")
        if not 0 <= float(m["confidence"]) <= 1:
            raise ValueError("models.confidence must be in [0, 1]")
        precision = "float16" if self.device.type == "cuda" else m.get("cpu_precision", "float32")
        if precision not in ("float16", "float32", "bfloat16"):
            raise ValueError("models.cpu_precision must be float32 or bfloat16")
        self.precision = precision
        # models.cpu_kernels native, where this build and PyTorch's OpenMP runtime allow it (_CpuKernels).
        self.cpu_kernels = (self.device.type == "cpu" and precision in ("float32", "bfloat16")
                            and m.get("cpu_kernels", "torch") == "native" and _CpuKernels.available())
        self._cfg = cfg
        self._checkpoint = ckpt = checkpoint_path(cfg, m["checkpoint"])
        self.checkpoint_sha = checkpoint_sha256(ckpt)
        self.class_ids, self.class_names = get_vocabulary(cfg["data"]["vocabulary"], cfg["data"]["custom_classes"])
        self.prompt_mode = m["prompts"]
        self.prompts, owner = class_prompts(self.class_names, self.prompt_mode)
        self.posterior_heads = m["posterior_heads"]
        if self.posterior_heads not in ("one2one", "mean"):
            raise ValueError("models.posterior_heads must be one2one or mean")
        self.mask_logit = float(m["mask_logit"])
        # The CPUs of each CPU inference stream (runtime.workers.configure_worker; none: the caller's thread runs YOLOE).
        self.cpu_stream_groups = cpu_streams() if self.device.type == "cpu" else ()
        self.prompt_owner = np.asarray(owner, np.int64)
        self._lock = threading.Lock()  # held while the first letterbox loads the model and makes the predictor
        self._predictor = None  # made by the first letterbox (_setup_predictor)
        self._layouts: dict[tuple[int, int], tuple | None] = {}  # the predictor's letterbox per image size

        import ultralytics

        self.inference_kwargs = {
            "device": str(self.device), "imgsz": int(m["imgsz"]), "batch": self.batch,
            "conf": float(m["confidence"]), "max_det": int(m["max_det"]),
            "quantize": 16 if precision == "float16" else 32,
            "retina_masks": True, "rect": True, "nms": False, "agnostic_nms": True,
            "save": False, "verbose": False,
        }
        self._head = None
        profile = {
            "format": 1, "checkpoint_sha256": self.checkpoint_sha,
            "model": ckpt.stem,
            "ultralytics_version": ultralytics.__version__,
            "class_ids": self.class_ids.tolist(), "class_names": self.class_names,
        }
        if self.prompt_mode != "names":
            profile["prompts"] = self.prompts
        digest = sha256_bytes(canonical_json(profile).encode())
        self.prompt_path = device_cache_root(cfg, self.device.type) / "yoloe_prompts" / f"{digest}.npz"
        self.prompt_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = self._inference = None
        self.text_times: dict[str, float] = {}
        if not lazy or not self.prompt_path.is_file():
            self._load_model()
        self.provenance = {
            "model": ckpt.stem, "checkpoint_sha256": self.checkpoint_sha,
            "ultralytics_version": ultralytics.__version__, "torch_version": str(torch.__version__),
            "class_ids": self.class_ids.tolist(), "class_names": self.class_names,
            "prompt_embeddings_sha256": sha256_file(self.prompt_path),
            "precision": precision, "input": "uint8_RGB->BGR", "mask_priority": "confidence_desc_stable",
            "class_posteriors": "one2one_anchor_sigmoid",
            **({"prompts": self.prompts, "prompt_aggregation": "mean_logit"} if self.prompt_mode != "names" else {}),
            "posterior_heads": self.posterior_heads,
            **({"mask_logit": self.mask_logit, "mask_logit_shift": "constant_prototype"} if self.mask_logit else {}),
            "memory_format": "channels_last", "mask_grid": "native_letterbox_content",
            **({k: v for k, v in cpu_yoloe_params(self.cpu_kernels, precision).items() if v is not None}
               if self.device.type == "cpu" else {}),
            **{k: v for k, v in self.inference_kwargs.items() if k not in ("device", "save", "verbose")},
        }

    def _load_model(self) -> None:
        """Load the model with the vocabulary's prompt embeddings (made and cached on their first use) and record
        the class posteriors of its head."""
        from ultralytics import YOLOE

        with device_scope(self.device), torch.inference_mode():
            self.model = YOLOE(str(self._checkpoint), task="segment", verbose=False).to(self.device)
            if self.model.task != "segment" or self.model.model.text_model != "mobileclip2:b":
                raise ValueError("YOLOE-26l with MobileCLIP2 text embeddings is required")
            self.model.model.eval()
            prompt_started = time.perf_counter()

            with self.prompt_path.with_suffix(".lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.prompt_path.is_file():
                    self.model.load_prompt_embeddings(self.prompt_path)
                else:
                    self._set_classes(self._cfg)
                    fd, name = tempfile.mkstemp(suffix=".npz", prefix=".prompts.", dir=self.prompt_path.parent)
                    os.close(fd)
                    temp = Path(name)
                    try:
                        self.model.save_prompt_embeddings(temp)
                        atomic_write(self.prompt_path, lambda f: f.write(temp.read_bytes()))
                    finally:
                        with contextlib.suppress(FileNotFoundError):
                            temp.unlink()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        head = self.model.model.model[-1]
        if self.posterior_heads == "mean":
            _keep_one2many(head)
        if head.end2end:
            head.get_topk_index = types.MethodType(_topk_with_posteriors, head)
            head.posteriors, self._head = None, head
        self.text_times[f"{self._cfg['data']['vocabulary']}|yoloe_prompts"] = time.perf_counter() - prompt_started
        with device_scope(self.device), torch.inference_mode():
            self._inference = _InferencePipeline(self)

    def _set_classes(self, cfg: dict) -> None:
        from ultralytics.nn.text_model import MobileCLIPTS

        text_weight = checkpoint_path(cfg, "mobileclip2_b.ts")
        previous = getattr(self.model.model, "clip_model", None)
        self.model.model.clip_model = MobileCLIPTS(self.device, weight=str(text_weight))
        try:
            embeddings = self.model.model.get_text_pe(self.prompts, cache_clip_model=True)
            self.model.set_classes(self.prompts, embeddings=embeddings)
        finally:
            del self.model.model.clip_model
            if previous is not None:
                self.model.model.clip_model = previous

    @property
    def in_flight(self) -> int:
        """How many submitted batches a caller keeps uncollected while it submits the next (pipeline._stream_scene):
        one, or with CPU inference streams, which run the passes of several batches concurrently, one fewer than the
        streams."""
        return max(1, len(self.cpu_stream_groups) - 1)

    def mask_shape(self, height: int, width: int) -> tuple[int, int]:
        """(h, w) of the masks of an image of ``height x width``: its native grid."""
        return native_mask_shape(height, width, int(self.inference_kwargs["imgsz"]))

    def _prepare(self, model, head, kernels: _CpuKernels | None) -> None:
        """Set up the forward pass of an NHWC model: the predictor's or a CPU stream's copy of it."""
        include_one2many = self.posterior_heads == "mean"
        if kernels is not None:
            kernels.install(model, head, include_one2many=include_one2many, bfloat16=self.precision == "bfloat16")
            return
        # On every device: without it the one-to-many branch scores all anchors against all prompts.
        _install_fast_head(model, head, include_one2many=include_one2many)
        if self.precision == "bfloat16":
            _install_bfloat16_head(head)

    def _make_kernels(self) -> _CpuKernels | None:
        return _CpuKernels(float(self.model.predictor.args.conf)) if self.cpu_kernels else None

    def _setup_predictor(self, source: list[np.ndarray]):
        """Make the Ultralytics predictor (a prediction builds it; its results are not used) and prepare it for
        _InferencePipeline._forward: record the class posteriors of its head, convert it to NHWC and replay its
        forward pass from CUDA graphs. Its per-image letterbox and forward pass are then called directly."""
        with device_scope(self.device), torch.inference_mode():
            threads = torch.get_num_threads()
            self.model.predict(source=source, **self.inference_kwargs)
            if self.device.type == "cpu":
                # Ultralytics has set its own count (at most 8), for this thread and as the one that threads using
                # ATen for the first time later start with: back to the worker's.
                torch.set_num_threads(threads)
            predictor = self.model.predictor
            head = predictor.model.model.model[-1]
            if not head.end2end:
                raise RuntimeError("the YOLOE-26l predictor must use its end-to-end head")
            if self.cpu_stream_groups and self._inference is not None:  # copies of the model, before it is prepared
                self._inference.cpu_streams = _CpuStreams(self, predictor.model, self.cpu_stream_groups)
                # The streams run their own copies: neither the predictor's model nor the one it was made from runs
                # again. Their weights (2 x 150 MB) are released (a forward pass with them would fail: meta tensors).
                for model in {id(m): m for m in (predictor.model.model, self.model.model)}.values():
                    model.to("meta")
                return predictor
            if head is not self._head:  # the predictor's own copy of the model
                if self.posterior_heads == "mean":
                    _keep_one2many(head)
                head.get_topk_index = types.MethodType(_topk_with_posteriors, head)
                head.posteriors, self._head = None, head
            predictor.model.model.to(memory_format=torch.channels_last)
            self._prepare(predictor.model.model, head, self._make_kernels())
            if self.device.type == "cuda":
                if predictor.model.fp16:
                    from ultralytics.nn.modules.block import Attention

                    for module in predictor.model.model.modules():
                        if isinstance(module, Attention):
                            module.qkv.register_forward_hook(_dense_single_image_qkv)
                if _HAS_TRITON and predictor.model.fp16:
                    # Their kernels (one per channel count and kind) are compiled or loaded by the first forward pass,
                    # e.g. the benchmark's warm-up: a separate warm-up forward at another shape would only add its own
                    # cuDNN and PyTorch setup to every process.
                    _install_conv_epilogues(predictor.model.model)
                    _install_upsample_merges(predictor.model.model)
                _GraphedInference(predictor)
                if _HAS_TRITON and self._inference is not None:
                    self._warmup_triton_kernels(predictor.model.fp16)
        return predictor

    def _warmup_triton_kernels(self, fp16: bool) -> None:
        """Pre-load/compile Triton postprocessing kernels during predictor setup (off timed scenes)."""
        dev = self.device
        p_dtype = torch.float16 if fp16 else torch.float32
        coeff = torch.zeros((1, 32), dtype=torch.float32, device=dev)
        protos = torch.zeros((1, 32, 4, 4), dtype=p_dtype, device=dev).to(memory_format=torch.channels_last)
        image = torch.zeros((1,), dtype=torch.int64, device=dev)
        boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]], dtype=torch.float32, device=dev)
        packed = torch.zeros((1, 16), dtype=torch.uint8, device=dev)
        nonempty = torch.zeros((1,), dtype=torch.uint8, device=dev)
        _decode_crop_pack_4x_kernel[(1, 1)](
            coeff, protos, image, boxes, packed, nonempty,
            coeff.stride(0), protos.stride(0), protos.stride(2), protos.stride(3),
            boxes.stride(0), packed.stride(0),
            16, 8, 1, float(self.mask_logit), 0.25, -0.375, 0.0, 3.0, 0, 0, 3,
            K=32, TILE_H=16, BLOCK_B=16,
        )
        _decode_crop_pack_2x2_kernel[(1, 1)](
            coeff, protos, image, boxes, packed, nonempty,
            coeff.stride(0), protos.stride(0), protos.stride(2), protos.stride(3),
            boxes.stride(0), packed.stride(0),
            16, 8, 1, float(self.mask_logit), 4, 4, 0, 8, 4, 0, 0.5, -0.25,
            K=32, TILE_H=16, BLOCK_B=16,
        )
        if self.prompt_mode != "names" and self._inference.prompt_max_syn <= 16:
            n_prompts = int(self._inference.prompt_offsets[-1].item())
            p0 = torch.full((1, 1, n_prompts), 0.5, dtype=p_dtype, device=dev)
            row = torch.zeros((1,), dtype=torch.int64, device=dev)
            post = [p0, p0] if self.posterior_heads == "mean" else [p0]
            self._inference._class_posteriors_indexed(post, image, row)
        torch.cuda.synchronize(dev)

    def _layout(self, predictor, shape: tuple[int, int]):
        """_letterbox_layout of an image size, made once per size."""
        layout = self._layouts.get(shape, False)
        if layout is False:
            with self._lock:
                if shape not in self._layouts:
                    self._layouts[shape] = _letterbox_layout(predictor, shape)
                layout = self._layouts[shape]
        return layout

    def staging(self, count: int, height: int, width: int) -> torch.Tensor | None:
        """Pinned memory for the letterboxes of ``count`` images of ``height x width`` (``letterbox(image,
        out=staging[i])``), so that ``submit`` copies a batch of them to the device at once; None where their
        letterbox is not known yet (before the first letterbox makes the predictor) or not on CUDA."""
        predictor = self._predictor
        layout = self._layout(predictor, (height, width)) if predictor is not None else None
        if layout is None or self.device.type != "cuda":
            return None
        with device_scope(self.device):
            return torch.empty((count, *layout[0]), dtype=torch.uint8, pin_memory=True)

    def letterbox(self, image: np.ndarray, out: torch.Tensor | None = None) -> torch.Tensor:
        """A BGR image as decoded by ``cv2.imread``, letterboxed for the model by the predictor's own pre-transform,
        as a uint8 (H, W, 3) tensor: in pinned memory on CUDA, so that ``submit`` copies it to the device without
        blocking; written into ``out`` (an image of ``staging``) where its shape is the letterbox's. Thread-safe: I/O
        threads letterbox frames ahead of ``submit``; the first call makes the predictor (and loads the model if it
        is lazy)."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
            raise ValueError("images must be nonempty uint8 BGR arrays with shape (H, W, 3)")
        predictor = self._predictor
        if predictor is None:
            with self._lock:
                if self._predictor is None:
                    if self._inference is None:
                        self._load_model()
                    self._predictor = self._setup_predictor([image])
                predictor = self._predictor
        layout = self._layout(predictor, image.shape[:2])
        letterboxed = predictor.pre_transform([image])[0] if layout is None else None
        shape = letterboxed.shape if layout is None else layout[0]
        if out is None or tuple(out.shape) != shape:
            if layout is None and self.device.type != "cuda":
                # pre_transform passes an image of the model size through: copy it, the I/O thread decodes its next
                # frame into that image (pipeline._decode_file).
                return torch.from_numpy(np.array(letterboxed) if np.may_share_memory(letterboxed, image)
                                        else np.ascontiguousarray(letterboxed))
            with device_scope(self.device):  # from the caching host allocator (Tensor.pin_memory() is far slower)
                out = torch.empty(shape, dtype=torch.uint8, pin_memory=self.device.type == "cuda")
        if layout is None:
            out.numpy()[...] = letterboxed
        else:
            _letterbox_into(image, layout, out.numpy())
        return out

    def submit(self, sizes: list[tuple[int, int]], frames: list[torch.Tensor], frame_ids: list[int]) -> list:
        """Start predicting letterboxed frames: ``frames[i]`` is ``letterbox(image)`` of an image of size
        ``sizes[i]`` (h, w). Returns the pending predictions for ``collect``; forward passes submitted before
        collecting earlier ones run while those are postprocessed."""
        if not len(sizes) == len(frames) == len(frame_ids):
            raise ValueError("one image size and frame_id is required per frame")
        return self._inference.submit(sizes, frames, frame_ids)

    def collect(self, pending: list) -> list[PackedPredictions]:
        """The predictions of ``submit``, one per frame; masks are bit-packed on the inference device."""
        return self._inference.collect(pending)

    def cancel(self, pending: list) -> None:
        """Discard predictions of ``submit`` that will not be collected, e.g. those in flight when a scene fails
        (_InferencePipeline.cancel); safe on predictions collected already, or collected in part."""
        self._inference.cancel(pending)

    def encode_bgr(self, images: list[np.ndarray], frame_ids: list[int]) -> list[PackedPredictions]:
        """Predict BGR images as decoded by ``cv2.imread`` (letterboxed here, one at a time)."""
        if len(images) != len(frame_ids):
            raise ValueError("one frame_id is required per image")
        return self.collect(self.submit([image.shape[:2] for image in images],
                                        [self.letterbox(image) for image in images], frame_ids))
