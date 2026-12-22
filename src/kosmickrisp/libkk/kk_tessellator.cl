/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "poly/cl/tessellator.h"

/* Playport (PLA-880): libkk_prefix_sum_tess found no room in the heap for the
 * draw's indices and points and left it a null index buffer: the pass that
 * writes them does nothing */
static inline bool
tess_skipped(constant struct poly_tess_params *p, enum poly_tess_mode tess_mode)
{
   return tess_mode == POLY_TESS_MODE_WITH_COUNTS && !p->index_buffer;
}

KERNEL(1)
libkk_tess_isoline(constant struct poly_tess_params *p,
                   enum poly_tess_mode tess_mode)
{
   uint patch = cl_global_id.x;
   if (tess_skipped(p, tess_mode))
      return;
   poly_tess_isoline_process(p, patch, tess_mode);
}

KERNEL(1)
libkk_tess_tri(constant struct poly_tess_params *p,
               enum poly_tess_mode tess_mode)
{
   uint patch = cl_global_id.x;
   if (tess_skipped(p, tess_mode))
      return;
   poly_tess_tri_process(p, patch, tess_mode);
}

KERNEL(1)
libkk_tess_quad(constant struct poly_tess_params *p,
                enum poly_tess_mode tess_mode)
{
   uint patch = cl_global_id.x;
   if (tess_skipped(p, tess_mode))
      return;
   poly_tess_quad_process(p, patch, tess_mode);
}
