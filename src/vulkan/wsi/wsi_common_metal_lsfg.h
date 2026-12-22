/*
 * Copyright (C) 2026 BCD (thebcd69)
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

/* madeira-bcd: Lossless Scaling frame generation for a swapchain's presents
 * (the stand-ins and the worker of wsi_common_metal_vti.m). Nothing here runs
 * unless the app set MADEIRA_LSFG_HOST_CTL for the session. See
 * wsi_common_metal_lsfg.m. */

#ifndef WSI_COMMON_METAL_LSFG_H
#define WSI_COMMON_METAL_LSFG_H

#import <Metal/Metal.h>
#include <stdbool.h>

/* MADEIRA_LSFG_HOST_CTL is set (the app's control file for this session; read once). */
bool wsi_metal_lsfg_wanted(void);

/* On the worker, for one frame of the game in `picture` (done on the GPU): reads the control file (twice a second at most),
 * builds the passes when needed (on a background queue: a frame meanwhile gets none), and when the screen can show more
 * frames and no other frame is ready behind this one (`backlog`), runs the passes on `queue`. Returns how many frames were
 * made (0-3), in out[]; *reads (retained, or nil): the command buffer that reads `picture`, for the stand-in's release.
 * dt: the game's frame time; hz: the screen's top rate (0: not known), unless the control file says. */
unsigned wsi_metal_lsfg_run(id<MTLCommandQueue> queue, id<MTLTexture> picture, MTLPixelFormat drawable_format, double dt, int hz,
                            int backlog, __unsafe_unretained id<MTLTexture> out[3], id<MTLCommandBuffer> *reads);

/* A frame `src` the passes made, drawn into a drawable's texture in `cb` (after the passes, before the next frame's). */
void wsi_metal_lsfg_show(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst);

/* The game ended: the passes are given back. */
void wsi_metal_lsfg_session_ended(void);

#endif
