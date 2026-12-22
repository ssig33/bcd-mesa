/*
 * Copyright 2026 BCD contributors
 * SPDX-License-Identifier: MIT
 *
 * madeira-bcd: opaque fd handles for memory and semaphores inside one process.
 *
 * Metal objects cannot be turned into file descriptors, but every user of these
 * handles in BCD (Wine's VK_KHR_external_memory_win32 / _semaphore_win32 and
 * GL_EXT_memory_object / GL_EXT_semaphore through Zink) lives in the same
 * process and loads this same library. An exported handle is the fd of an
 * unlinked temporary file holding a key; the key names the MTLHeap or
 * MTLSharedEvent in a table here. Wine passes such an fd through wineserver and
 * back (the same open file), so the importer reads the key back with pread.
 * Off unless MADEIRA_KK_OPAQUE_FD=1 (X-Plane 12's Vulkan/OpenGL bridge).
 */
#ifndef KK_OPAQUE_FD_H
#define KK_OPAQUE_FD_H 1

#include <stdbool.h>
#include <stdint.h>

struct vk_sync_binary_shared;

enum kk_ofd_kind {
   KK_OFD_HEAP = 1,  /* a VkDeviceMemory's MTLHeap */
   KK_OFD_EVENT = 2, /* a semaphore's MTLSharedEvent */
};

/* MADEIRA_KK_OPAQUE_FD=1, read once. */
bool kk_opaque_fd_enabled(void);

/* A new fd naming `mtl` (retained by the table until kk_ofd_forget(owner));
 * `shared` (a binary semaphore's shared point, or NULL) gets one more
 * reference. -1 when no fd could be made. */
int kk_ofd_export(enum kk_ofd_kind kind, const void *owner, void *mtl,
                  uint64_t size, struct vk_sync_binary_shared *shared);

/* What an fd names: the object retained for the caller, its size, and the
 * shared point with one reference for the caller (NULL when none). False when
 * the fd is not one of ours or its exporter is gone. The fd stays open. */
bool kk_ofd_lookup(int fd, enum kk_ofd_kind kind, void **mtl, uint64_t *size,
                   struct vk_sync_binary_shared **shared);

/* The exporter `owner` is going away: drop its table entries. */
void kk_ofd_forget(const void *owner);

#endif
