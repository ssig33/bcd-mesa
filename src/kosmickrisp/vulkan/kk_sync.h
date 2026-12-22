/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SYNC_TYPES_H
#define KK_SYNC_TYPES_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_sync.h"

struct kk_queue;

struct kk_sync_timeline {
   struct vk_sync base;
   mtl_shared_event *mtl_handle;
};

extern const struct vk_sync_type kk_sync_type;

/* madeira-bcd: opaque fd semaphores inside one process (kk_opaque_fd.h), set
 * on the physical device's copies of the types with MADEIRA_KK_OPAQUE_FD=1. */
VkResult kk_timeline_export_opaque_fd(struct vk_device *device,
                                      struct vk_sync *sync, int *fd);
VkResult kk_timeline_import_opaque_fd(struct vk_device *device,
                                      struct vk_sync *sync, int fd);
VkResult kk_binary_export_opaque_fd(struct vk_device *device,
                                    struct vk_sync *sync, int *fd);
VkResult kk_binary_import_opaque_fd(struct vk_device *device,
                                    struct vk_sync *sync, int fd);

#endif
