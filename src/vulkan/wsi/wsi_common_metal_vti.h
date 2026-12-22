/*
 * Copyright 2026 BCD (thebcd69)
 *
 * SPDX-License-Identifier: MIT
 */

/* madeira-bcd: Apple's VideoToolbox low-latency frame interpolation for the
 * presents of a swapchain (MADEIRA_VT_INTERP = 1 or 3). Nothing here runs
 * without that variable: wsi_metal_vti_wanted() is false and
 * wsi_metal_vti_present() returns false at once. See wsi_common_metal_vti.m. */

#ifndef WSI_COMMON_METAL_VTI_H
#define WSI_COMMON_METAL_VTI_H

#include <stdbool.h>
#include <stdint.h>

/* MADEIRA_VT_INTERP asks for pictures between frames and this system has the
 * processor. Read once per session. A swapchain made while it is true has
 * drawables that can be read back (framebufferOnly off). */
bool wsi_metal_vti_wanted(void);

/* With the key the game draws into stand-ins of the module's own, never into
 * the layer's drawables; only the module's worker takes those (a layer has
 * three, and a worker that competed with the game for them stalled it).
 *
 * wsi_metal_vti_acquire: the next stand-in for this layer (retained, like a
 * drawable from wsi_metal_layer_acquire_drawable), its `texture` the image the
 * swapchain's copy writes. *status: 1 a stand-in; 0 none for this layer (the
 * key is off, the layer is small or not the followed one, the stand-ins could
 * not be made): acquire a drawable as without the module; -1 all three are
 * still with the worker after a second: try again (as a nextDrawable timeout). */
void *wsi_metal_vti_acquire(void *mtl4_queue, const void *metal_layer, unsigned width, unsigned height, int *status);

/* Whether `drawable` is one of the module's stand-ins. */
bool wsi_metal_vti_is_stand_in(void *drawable);

/* The present of a stand-in whose picture the device's queue has already
 * committed (mtl4_queue: the device's MTL4CommandQueue, or NULL). The module
 * takes its own reference and presents the frame (after the pictures it makes)
 * from a drawable of the layer; the caller drops its own reference. handler
 * (may be NULL): the present-wait callback, called once the frame is shown or
 * dropped. */
void wsi_metal_vti_present(void *mtl4_queue, void *drawable, void (*handler)(void *, uint64_t), void *info, uint64_t present_id);

/* A stand-in given back without a present (images released, swapchain gone). */
void wsi_metal_vti_unpresented(void *drawable);

/* For the app (dlsym in the app's process), the same contract as winemetal's
 * madeira_vti_* functions. */
__attribute__((visibility("default"))) int madeira_kk_vti_set(int on);
__attribute__((visibility("default"))) int madeira_kk_vti_status(int *width, int *height, double *game_fps,
                                                                  double *generated_fps, double *pair_ms);
__attribute__((visibility("default"))) int madeira_kk_vti_why(char *out, int cap);
__attribute__((visibility("default"))) void madeira_kk_vti_session_ended(void);

#endif
