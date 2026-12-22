/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

KERNEL(1024)
libkk_prefix_sum_tess(global struct poly_tess_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->counts, p->nr_patches, 1 /* words */,
                   0 /* word */, 1024);

   /* After prefix summing, we know the total # of indices, so allocate the
    * index buffer now. Elect a thread for the allocation.
    */
   barrier(CLK_LOCAL_MEM_FENCE);
   if (cl_local_id.x != 0)
      return;

   /* The last element of an inclusive prefix sum is the total sum */
   uint total = p->nr_patches > 0 ? p->counts[p->nr_patches - 1] : 0;
   global uint32_t *desc = p->out_draws;

   /* Playport (PLA-880): the index buffer and every patch's points fit, or
    * the draw draws nothing and its tessellation pass writes nothing (a null
    * index buffer, libkk_tess_*) */
   uint64_t want_B = poly_tess_heap_bytes(total, p->nr_patches);
   if (!poly_heap_fits(p->heap->bottom, p->heap->size, want_B)) {
      poly_heap_mark_overflow(p->heap, want_B);
      p->index_buffer = 0;
      for (uint i = 0; i < 5; i++)
         desc[i] = 0;
      return;
   }

   /* Allocate 4-byte indices */
   uint32_t elsize_B = sizeof(uint32_t);
   uint32_t size_B = total * elsize_B;
   uint alloc_B = poly_heap_alloc_offs(p->heap, size_B);
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* ...and now we can generate the API indexed draw */

   desc[0] = total;              /* count */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */
}

/* Indirect draw with a geometry shader: read the draw, size the vertex and
 * geometry shader grids (poly's "indirect local" layout, dispatched with
 * dispatchThreadsWithIndirectBuffer) and allocate the vertex output buffer and,
 * for a dynamic topology, the output index buffer from the heap.
 */
KERNEL(1)
libkk_gs_setup_indirect(uint64_t index_buffer, constant uint *draw,
                        global struct poly_vertex_params *vp,
                        global struct poly_geometry_params *p,
                        global struct poly_heap *heap,
                        uint64_t vs_outputs, uint32_t index_size_B,
                        uint32_t index_buffer_range_el, uint32_t prim,
                        uint32_t is_prefix_summing, uint32_t max_indices,
                        uint32_t shape)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, p, heap, vs_outputs,
                          index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices,
                          (enum poly_gs_shape)shape);
}

/* Prefix sum the geometry count buffer, one workgroup per count word. */
KERNEL(1024)
libkk_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->count_buffer, p->input_primitives,
                   p->count_buffer_stride / 4, cl_group_id.x, 1024);
}

/* vkCmdBeginTransformFeedbackEXT and vkCmdEndTransformFeedbackEXT: copy
 * transform feedback byte offsets between counter buffers and the command
 * buffer's offsets. A null source reads as zero. */
KERNEL(4)
libkk_copy_xfb_counters(global uint32_t *dest0, global uint32_t *dest1,
                        global uint32_t *dest2, global uint32_t *dest3,
                        global uint32_t *src0, global uint32_t *src1,
                        global uint32_t *src2, global uint32_t *src3)
{
   uint i = cl_local_id.x;
   global uint32_t *dest = i == 0 ? dest0 : i == 1 ? dest1 : i == 2 ? dest2 : dest3;
   global uint32_t *src = i == 0 ? src0 : i == 1 ? src1 : i == 2 ? src2 : src3;

   if (dest)
      *dest = src ? *src : 0;
}

/* vkCmdDrawIndirectByteCountEXT: the vertex count is the bytes the counter
 * says were captured past counter_offset, divided by the vertex stride. */
KERNEL(1)
libkk_draw_indirect_byte_count(global uint32_t *out_draw,
                               constant uint32_t *byte_count,
                               uint32_t counter_offset, uint32_t stride,
                               uint32_t instance_count,
                               uint32_t first_instance)
{
   int bytes = (int)(*byte_count) - (int)counter_offset;
   out_draw[0] = stride ? (uint)max(bytes, 0) / stride : 0; /* vertexCount */
   out_draw[1] = instance_count;
   out_draw[2] = 0;                                         /* firstVertex */
   out_draw[3] = first_instance;
}
