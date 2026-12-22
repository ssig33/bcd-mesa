/*
 * Copyright (C) 2026 The Porthole authors
 * Copyright (C) 2026 BCD (thebcd69)
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The chain of passes (what each pass reads and writes, the sizes of the
 * pictures, the thread groups, the constant buffer, the shader ids) follows
 * BCD's DXMT port of Lossless Scaling's frame generation (BCD's
 * tools/patch-dxmt-lsfg.py, d3d11_lsfg.hpp: taken from Porthole, commit
 * 99ec315, patches 0189 and 0191, GPL-3.0-or-later), whose pass layout follows
 * lsfg-vk 1.0.0 (MIT, Copyright (c) 2025 lsfg-vk). BCD's: the Metal port
 * (descriptor tables, fences, barriers), the session around it, November 2026.
 * See BCD's THIRD-PARTY-NOTICES.md.
 */

/* madeira-bcd: Lossless Scaling frame generation in KosmicKrisp's present, for a
 * Vulkan game whose session the app set MADEIRA_LSFG_HOST_CTL for (its
 * `lossless-scaling` line). The game draws into the stand-ins of
 * wsi_common_metal_vti.m; on its worker, once a frame is done on the GPU, the
 * passes run as Metal compute on the module's output queue and the frames they
 * make are presented, each from a drawable of its own at its time, before the
 * game's frame. The shaders are the person's own, read out of their
 * Lossless.dll by the app and translated by it to Metal Shading Language
 * (vkd3d-shader's MSL target) into MADEIRA_LSFG_HOST_MSL; none of them is in
 * this library. The app's control file (enabled, generated, flow, performance,
 * force, measure, hz) and the status file next to it are DXMT's: the in-game
 * menu works the same. Built without ARC, as Mesa builds Objective-C. */

#include "wsi_common_metal_lsfg.h"

#import <Metal/Metal.h>
#import <QuartzCore/CABase.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- the passes ---- */

/* One shader: its Metal Shading Language source (vkd3d-shader's, entry `shader_entry`, the descriptor table at buffer 0)
 * and its thread group. */
struct kk_lsfg_shader {
   const char *msl;
   unsigned tg[3];
};
typedef int (*kk_lsfg_shader_fn)(void *ctx, unsigned id, struct kk_lsfg_shader *out);
struct kk_lsfg;
static void kk_lsfg_destroy(struct kk_lsfg *g);

#define KK_LSFG_TABLE 96          /* entries of a descriptor table */
#define KK_LSFG_SRV 16
#define KK_LSFG_UAV 48
#define KK_LSFG_SMP 80
#define KK_LSFG_MAX_RES 512

struct kk_lsfg_ids {
   unsigned mip, gen, alpha[4], beta[5], gamma[5], delta[10];
};
static const struct kk_lsfg_ids kk_lsfg_quality = { 255, 256, { 267, 268, 269, 270 }, { 275, 276, 277, 278, 279 },
                                                    { 257, 259, 260, 261, 262 }, { 257, 263, 264, 265, 266, 258, 271, 272, 273, 274 } };
static const struct kk_lsfg_ids kk_lsfg_performance = { 255, 256, { 290, 291, 292, 293 }, { 298, 299, 300, 301, 302 },
                                                        { 280, 282, 283, 284, 285 }, { 280, 286, 287, 288, 289, 281, 294, 295, 296, 297 } };

struct kk_lsfg_cb {   /* the shaders' own constant buffer, 48 bytes */
   uint32_t input_offset[2];
   uint32_t first_iter, first_iter_s, advanced_color_kind, hdr_support;
   float resolution_inv_scale, timestamp, ui_threshold;
   uint32_t pad[3];
};
_Static_assert(sizeof(struct kk_lsfg_cb) == 48, "the constant buffer is 48 bytes");

struct kk_lsfg_img {
   id<MTLTexture> t;
   unsigned w, h;
};
struct kk_lsfg_alpha {
   struct kk_lsfg_img t1[2], t2[2], t3[4], out[3][4];
   unsigned hw, hh, qw, qh;
};
struct kk_lsfg_beta {
   struct kk_lsfg_img t1[2], t2[2], out[6];
   unsigned w, h;
};
struct kk_lsfg_gamma {
   struct kk_lsfg_img t1[4], t2[4], out;
   unsigned w, h;
};
struct kk_lsfg_delta {
   struct kk_lsfg_img t1[4], t2[4], out1, out2;
   unsigned w, h;
};
struct kk_lsfg_rec {
   unsigned pso, gx, gy, table;
};

struct kk_lsfg {
   id<MTLDevice> dev;
   const struct kk_lsfg_ids *id;
   unsigned w, h, n, fw, fh;
   float flow;
   bool perf, hdr;
   MTLPixelFormat fmt, gen_fmt;
   unsigned a1, a3, n1, n2, nm;
   struct kk_lsfg_img in[2], gen[3], mip[7], dummy;
   struct kk_lsfg_alpha alpha[7];
   struct kk_lsfg_beta beta;
   struct kk_lsfg_gamma gamma[7];
   struct kk_lsfg_delta delta[3];
   id<MTLSamplerState> smp[3];
   id<MTLComputePipelineState> pso[32];
   unsigned pso_id[32], pso_tg[32][3], npso;
   id<MTLBuffer> cb[24];
   struct kk_lsfg_cb cb_v[24];
   unsigned ncb;
   id<MTLBuffer> zero_cb;
   uint64_t *tables_cpu;
   unsigned ntables, tables_cap;
   id<MTLBuffer> tables;
   struct kk_lsfg_rec *rec[6];
   unsigned nrec[6], nrec_base[6], rec_cap[6];
   id<MTLResource> res[KK_LSFG_MAX_RES];
   unsigned nres;
   id<MTLFence> fence;
   uint64_t frame;
   int history;
   char *why;
   int why_cap;
};

static void kk_lsfg_say(struct kk_lsfg *g, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void kk_lsfg_say(struct kk_lsfg *g, const char *fmt, ...) {
   va_list ap;
   if (!g->why || g->why_cap <= 0 || g->why[0]) return;   /* the first reason stays */
   va_start(ap, fmt);
   vsnprintf(g->why, (size_t)g->why_cap, fmt, ap);
   va_end(ap);
}

static unsigned kk_lsfg_half(unsigned v) { return v + 1 > 2 ? (v + 1) >> 1 : 1; }
static unsigned kk_lsfg_groups(unsigned v, int shift) { return (v + (1u << shift) - 1) >> shift; }
static unsigned kk_lsfg_max1(unsigned v) { return v ? v : 1; }

static bool kk_lsfg_img_make(struct kk_lsfg *g, struct kk_lsfg_img *i, unsigned w, unsigned h, MTLPixelFormat f, bool write) {
   MTLTextureDescriptor *d;
   w = kk_lsfg_max1(w); h = kk_lsfg_max1(h);
   d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
   d.usage = MTLTextureUsageShaderRead | (write ? MTLTextureUsageShaderWrite : 0);
   d.storageMode = MTLStorageModePrivate;
   d.hazardTrackingMode = MTLHazardTrackingModeUntracked;   /* the passes order themselves (barriers and a fence) */
   i->t = [g->dev newTextureWithDescriptor:d];
   i->w = w; i->h = h;
   if (!i->t) { kk_lsfg_say(g, "no %ux%u texture (format %lu)", w, h, (unsigned long)f); return false; }
   if (g->nres >= KK_LSFG_MAX_RES) { kk_lsfg_say(g, "too many textures"); return false; }
   g->res[g->nres++] = i->t;
   return true;
}
static bool kk_lsfg_work(struct kk_lsfg *g, struct kk_lsfg_img *v, unsigned n, unsigned w, unsigned h, MTLPixelFormat f) {
   unsigned i;
   for (i = 0; i < n; i++)
      if (!kk_lsfg_img_make(g, &v[i], w, h, f, true)) return false;
   return true;
}

static bool kk_lsfg_sampler(struct kk_lsfg *g, int kind, MTLSamplerAddressMode mode, MTLSamplerBorderColor border) {
   MTLSamplerDescriptor *d = [[MTLSamplerDescriptor alloc] init];
   d.minFilter = d.magFilter = MTLSamplerMinMagFilterLinear;
   d.mipFilter = MTLSamplerMipFilterLinear;
   d.sAddressMode = d.tAddressMode = d.rAddressMode = mode;
   d.borderColor = border;
   d.lodMaxClamp = FLT_MAX;
   d.supportArgumentBuffers = YES;
   g->smp[kind] = [g->dev newSamplerStateWithDescriptor:d];
   [d release];
   if (!g->smp[kind]) kk_lsfg_say(g, "no sampler %d", kind);
   return g->smp[kind] != nil;
}

/* The constant buffer for one timestamp and the two first-iteration flags (made once, kept). */
static id<MTLBuffer> kk_lsfg_cbuf(struct kk_lsfg *g, float ts, bool first, bool first_s) {
   struct kk_lsfg_cb v;
   unsigned i;
   memset(&v, 0, sizeof v);
   v.first_iter = first; v.first_iter_s = first_s;
   v.advanced_color_kind = g->hdr ? 2u : 0u; v.hdr_support = g->hdr ? 1u : 0u;
   v.resolution_inv_scale = g->flow; v.timestamp = ts; v.ui_threshold = 0.5f;
   for (i = 0; i < g->ncb; i++)
      if (!memcmp(&g->cb_v[i], &v, sizeof v)) return g->cb[i];
   if (g->ncb >= sizeof g->cb / sizeof g->cb[0] || g->nres >= KK_LSFG_MAX_RES) { kk_lsfg_say(g, "too many constant buffers"); return nil; }
   g->cb[g->ncb] = [g->dev newBufferWithBytes:&v length:sizeof v options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
   if (!g->cb[g->ncb]) { kk_lsfg_say(g, "no constant buffer"); return nil; }
   g->cb_v[g->ncb] = v;
   g->res[g->nres++] = g->cb[g->ncb];
   return g->cb[g->ncb++];
}

static int kk_lsfg_pso_index(struct kk_lsfg *g, unsigned id) {
   unsigned i;
   for (i = 0; i < g->npso; i++)
      if (g->pso_id[i] == id) return (int)i;
   return -1;
}
static bool kk_lsfg_shader(struct kk_lsfg *g, unsigned sid, kk_lsfg_shader_fn get, void *ctx) {
   struct kk_lsfg_shader sh;
   MTLCompileOptions *o;
   id<MTLLibrary> lib;
   id<MTLFunction> fn;
   NSError *err = nil;
   if (kk_lsfg_pso_index(g, sid) >= 0) return true;
   memset(&sh, 0, sizeof sh);
   if (!get(ctx, sid, &sh) || !sh.msl || !sh.tg[0] || !sh.tg[1] || !sh.tg[2]) { kk_lsfg_say(g, "shader %u is not there", sid); return false; }
   o = [[MTLCompileOptions alloc] init];
   o.languageVersion = MTLLanguageVersion3_2;   /* the barriers vkd3d-shader writes need 3.2 */
   lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:sh.msl] options:o error:&err];
   [o release];
   if (!lib) { kk_lsfg_say(g, "shader %u did not compile: %s", sid, err ? err.localizedDescription.UTF8String : "no reason given"); return false; }
   fn = [lib newFunctionWithName:@"shader_entry"];
   [lib release];
   if (!fn) { kk_lsfg_say(g, "shader %u has no entry", sid); return false; }
   err = nil;
   g->pso[g->npso] = [g->dev newComputePipelineStateWithFunction:fn error:&err];
   [fn release];
   if (!g->pso[g->npso]) { kk_lsfg_say(g, "shader %u: no pipeline (%s)", sid, err ? err.localizedDescription.UTF8String : "no reason given"); return false; }
   if ((NSUInteger)(sh.tg[0] * sh.tg[1] * sh.tg[2]) > g->pso[g->npso].maxTotalThreadsPerThreadgroup) {
      kk_lsfg_say(g, "shader %u: %ux%u threads a group, the pipeline takes %lu", sid, sh.tg[0], sh.tg[1],
                  (unsigned long)g->pso[g->npso].maxTotalThreadsPerThreadgroup);
      return false;
   }
   g->pso_id[g->npso] = sid;
   memcpy(g->pso_tg[g->npso], sh.tg, sizeof sh.tg);
   g->npso++;
   return true;
}

/* ---- the records: one dispatch, its shader, its groups and its table ---- */

struct kk_lsfg_list {
   const struct kk_lsfg_img *v[16];
   unsigned n;
};
static void kk_lsfg_add(struct kk_lsfg_list *l, const struct kk_lsfg_img *i) { if (l->n < 16) l->v[l->n++] = i; }   /* NULL: an empty slot */
static void kk_lsfg_addv(struct kk_lsfg_list *l, const struct kk_lsfg_img *v, unsigned n) { unsigned i; for (i = 0; i < n; i++) kk_lsfg_add(l, &v[i]); }

static bool kk_lsfg_emit(struct kk_lsfg *g, int phase, unsigned sid, id<MTLBuffer> cb, const int *smp, int nsmp,
                         const struct kk_lsfg_list *srv, const struct kk_lsfg_list *uav, unsigned gx, unsigned gy) {
   uint64_t *t;
   unsigned i;
   int p = kk_lsfg_pso_index(g, sid);
   if (p < 0) { kk_lsfg_say(g, "shader %u not built", sid); return false; }
   if (g->ntables == g->tables_cap) {
      unsigned cap = g->tables_cap ? g->tables_cap * 2 : 256;
      uint64_t *nt = realloc(g->tables_cpu, (size_t)cap * KK_LSFG_TABLE * sizeof(uint64_t));
      if (!nt) { kk_lsfg_say(g, "out of memory"); return false; }
      g->tables_cpu = nt; g->tables_cap = cap;
   }
   if (g->nrec[phase] == g->rec_cap[phase]) {
      unsigned cap = g->rec_cap[phase] ? g->rec_cap[phase] * 2 : 128;
      struct kk_lsfg_rec *nr = realloc(g->rec[phase], (size_t)cap * sizeof *nr);
      if (!nr) { kk_lsfg_say(g, "out of memory"); return false; }
      g->rec[phase] = nr; g->rec_cap[phase] = cap;
   }
   t = g->tables_cpu + (size_t)g->ntables * KK_LSFG_TABLE;
   memset(t, 0, KK_LSFG_TABLE * sizeof *t);
   t[0] = (cb ? cb : g->zero_cb).gpuAddress;
   for (i = 0; i < srv->n; i++) t[KK_LSFG_SRV + i] = (srv->v[i] ? srv->v[i]->t : g->dummy.t).gpuResourceID._impl;
   for (i = 0; i < uav->n; i++) t[KK_LSFG_UAV + i] = uav->v[i]->t.gpuResourceID._impl;
   for (i = 0; i < (unsigned)nsmp; i++) t[KK_LSFG_SMP + i] = g->smp[smp[i]].gpuResourceID._impl;
   g->rec[phase][g->nrec[phase]++] = (struct kk_lsfg_rec){ (unsigned)p, gx, gy, g->ntables++ };
   return true;
}

#define L(name) struct kk_lsfg_list name; memset(&name, 0, sizeof name)
#define SMP(...) (const int[]){ __VA_ARGS__ }, (int)(sizeof((const int[]){ __VA_ARGS__ }) / sizeof(int))

static bool kk_lsfg_mipmaps(struct kk_lsfg *g, int ph, uint64_t f) {
   unsigned i;
   L(s); L(u);
   kk_lsfg_add(&s, &g->in[f % 2]);
   for (i = 0; i < 7; i++) kk_lsfg_add(&u, &g->mip[i]);
   return kk_lsfg_emit(g, ph, g->id->mip, kk_lsfg_cbuf(g, 0.0f, false, false), SMP(0), &s, &u, kk_lsfg_groups(g->fw, 6), kk_lsfg_groups(g->fh, 6));
}

static bool kk_lsfg_alpha(struct kk_lsfg *g, int ph, int lvl, uint64_t f) {
   struct kk_lsfg_alpha *a = &g->alpha[lvl];
   unsigned hx = kk_lsfg_groups(a->hw, 3), hy = kk_lsfg_groups(a->hh, 3), qx = kk_lsfg_groups(a->qw, 3), qy = kk_lsfg_groups(a->qh, 3);
   bool ok = true;
   { L(s); L(u); kk_lsfg_add(&s, &g->mip[lvl]); kk_lsfg_addv(&u, a->t1, g->a1); ok = ok && kk_lsfg_emit(g, ph, g->id->alpha[0], nil, SMP(0), &s, &u, hx, hy); }
   { L(s); L(u); kk_lsfg_addv(&s, a->t1, g->a1); kk_lsfg_addv(&u, a->t2, g->a1); ok = ok && kk_lsfg_emit(g, ph, g->id->alpha[1], nil, SMP(0), &s, &u, hx, hy); }
   { L(s); L(u); kk_lsfg_addv(&s, a->t2, g->a1); kk_lsfg_addv(&u, a->t3, g->a3); ok = ok && kk_lsfg_emit(g, ph, g->id->alpha[2], nil, SMP(0), &s, &u, qx, qy); }
   { L(s); L(u); kk_lsfg_addv(&s, a->t3, g->a3); kk_lsfg_addv(&u, a->out[f % 3], g->a3); ok = ok && kk_lsfg_emit(g, ph, g->id->alpha[3], nil, SMP(0), &s, &u, qx, qy); }
   return ok;
}

static bool kk_lsfg_beta(struct kk_lsfg *g, int ph, uint64_t f) {
   struct kk_lsfg_beta *b = &g->beta;
   struct kk_lsfg_img (*hist)[4] = g->alpha[0].out;
   unsigned i = (unsigned)(f % 3), x = kk_lsfg_groups(b->w, 3), y = kk_lsfg_groups(b->h, 3);
   bool ok = true;
   { L(s); L(u); kk_lsfg_addv(&s, hist[(i + 1) % 3], g->a3); kk_lsfg_addv(&s, hist[(i + 2) % 3], g->a3); kk_lsfg_addv(&s, hist[i % 3], g->a3);
     kk_lsfg_addv(&u, b->t1, 2); ok = ok && kk_lsfg_emit(g, ph, g->id->beta[0], nil, SMP(1), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, b->t1, 2); kk_lsfg_addv(&u, b->t2, 2); ok = ok && kk_lsfg_emit(g, ph, g->id->beta[1], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, b->t2, 2); kk_lsfg_addv(&u, b->t1, 2); ok = ok && kk_lsfg_emit(g, ph, g->id->beta[2], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, b->t1, 2); kk_lsfg_addv(&u, b->t2, 2); ok = ok && kk_lsfg_emit(g, ph, g->id->beta[3], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, b->t2, 2); kk_lsfg_addv(&u, b->out, 6);
     ok = ok && kk_lsfg_emit(g, ph, g->id->beta[4], kk_lsfg_cbuf(g, 0.5f, false, false), SMP(0), &s, &u, kk_lsfg_groups(b->w, 5), kk_lsfg_groups(b->h, 5)); }
   return ok;
}

static float kk_lsfg_stamp(const struct kk_lsfg *g, unsigned p) { return (float)(p + 1) / (float)(g->n + 1); }

static bool kk_lsfg_gamma(struct kk_lsfg *g, int ph, int i, uint64_t f, unsigned p) {
   struct kk_lsfg_gamma *c = &g->gamma[i];
   struct kk_lsfg_img (*hist)[4] = g->alpha[6 - i].out;
   unsigned fi = (unsigned)(f % 3), x = kk_lsfg_groups(c->w, 3), y = kk_lsfg_groups(c->h, 3);
   const struct kk_lsfg_img *opt = i == 0 ? NULL : &g->gamma[i - 1].out, *in2 = &g->beta.out[6 - i < 5 ? 6 - i : 5];
   id<MTLBuffer> cb = kk_lsfg_cbuf(g, kk_lsfg_stamp(g, p), i == 0, false);
   bool ok = cb != nil;
   { L(s); L(u); kk_lsfg_addv(&s, hist[(fi + 2) % 3], g->a3); kk_lsfg_addv(&s, hist[fi], g->a3); if (opt) kk_lsfg_add(&s, opt);
     kk_lsfg_addv(&u, c->t1, 3); ok = ok && kk_lsfg_emit(g, ph, g->id->gamma[0], cb, SMP(1, 2), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, c->t1, 3); kk_lsfg_addv(&u, c->t2, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->gamma[1], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, c->t2, g->n2); kk_lsfg_addv(&u, c->t1, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->gamma[2], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, c->t1, g->n2); kk_lsfg_addv(&u, c->t2, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->gamma[3], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, c->t2, g->n2); kk_lsfg_add(&s, opt); kk_lsfg_add(&s, in2);
     kk_lsfg_add(&u, &c->out); ok = ok && kk_lsfg_emit(g, ph, g->id->gamma[4], cb, SMP(0, 2), &s, &u, x, y); }
   return ok;
}

static bool kk_lsfg_delta(struct kk_lsfg *g, int ph, int k, uint64_t f, unsigned p) {
   struct kk_lsfg_delta *d = &g->delta[k];
   int i = k + 4;
   struct kk_lsfg_img (*hist)[4] = g->alpha[6 - i].out;
   unsigned fi = (unsigned)(f % 3), x = kk_lsfg_groups(d->w, 3), y = kk_lsfg_groups(d->h, 3);
   const struct kk_lsfg_img *opt1 = k == 0 ? NULL : &g->gamma[i - 1].out, *opt2 = k == 0 ? NULL : &g->delta[k - 1].out1,
                            *opt3 = k == 0 ? NULL : &g->delta[k - 1].out2, *in2 = &g->beta.out[6 - i];
   id<MTLBuffer> cb = kk_lsfg_cbuf(g, kk_lsfg_stamp(g, p), false, k == 0);
   bool ok = cb != nil;
   { L(s); L(u); kk_lsfg_addv(&s, hist[(fi + 2) % 3], g->a3); kk_lsfg_addv(&s, hist[fi], g->a3); kk_lsfg_add(&s, opt1);
     kk_lsfg_addv(&u, d->t1, 3); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[0], cb, SMP(1, 2), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t1, 3); kk_lsfg_addv(&u, d->t2, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[1], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t2, g->n2); kk_lsfg_addv(&u, d->t1, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[2], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t1, g->n2); kk_lsfg_addv(&u, d->t2, g->n2); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[3], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t2, g->n2); kk_lsfg_add(&s, opt1); kk_lsfg_add(&s, in2);
     kk_lsfg_add(&u, &d->out1); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[4], cb, SMP(0, 2), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, hist[(fi + 2) % 3], g->a3); kk_lsfg_addv(&s, hist[fi], g->a3); kk_lsfg_add(&s, opt1); kk_lsfg_add(&s, opt2);
     kk_lsfg_addv(&u, d->t2, g->nm); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[5], cb, SMP(1, 2), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t2, g->nm); kk_lsfg_addv(&u, d->t1, g->nm); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[6], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t1, g->nm); kk_lsfg_addv(&u, d->t2, g->nm); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[7], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t2, g->nm); kk_lsfg_addv(&u, d->t1, g->nm); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[8], nil, SMP(0), &s, &u, x, y); }
   { L(s); L(u); kk_lsfg_addv(&s, d->t1, g->nm); kk_lsfg_add(&s, opt3);
     kk_lsfg_add(&u, &d->out2); ok = ok && kk_lsfg_emit(g, ph, g->id->delta[9], cb, SMP(0, 2), &s, &u, x, y); }
   return ok;
}

static bool kk_lsfg_generate(struct kk_lsfg *g, int ph, uint64_t f, unsigned p) {
   bool even = f % 2 == 0;
   L(s); L(u);
   kk_lsfg_add(&s, even ? &g->in[1] : &g->in[0]);
   kk_lsfg_add(&s, even ? &g->in[0] : &g->in[1]);
   kk_lsfg_add(&s, &g->gamma[6].out); kk_lsfg_add(&s, &g->delta[2].out1); kk_lsfg_add(&s, &g->delta[2].out2);
   kk_lsfg_add(&u, &g->gen[p]);
   return kk_lsfg_emit(g, ph, g->id->gen, kk_lsfg_cbuf(g, kk_lsfg_stamp(g, p), false, false), SMP(0, 2), &s, &u,
                       kk_lsfg_groups(g->w, 4), kk_lsfg_groups(g->h, 4));
}

static bool kk_lsfg_build(struct kk_lsfg *g, kk_lsfg_shader_fn get, void *ctx) {
   const unsigned *ids[6];
   unsigned counts[6] = { 1, 1, 4, 5, 5, 10 }, i, k, s;
   int ph;
   bool srgb = g->fmt == MTLPixelFormatBGRA8Unorm_sRGB || g->fmt == MTLPixelFormatRGBA8Unorm_sRGB;
   if (g->fmt != MTLPixelFormatBGRA8Unorm && g->fmt != MTLPixelFormatRGBA8Unorm && g->fmt != MTLPixelFormatRGBA16Float && !srgb) {
      kk_lsfg_say(g, "the frame's format (%lu) is not one the passes take", (unsigned long)g->fmt);
      return false;
   }
   g->hdr = g->fmt == MTLPixelFormatRGBA16Float;
   /* an sRGB frame is read through its sRGB format, which hands the passes linear light: the frames made are kept in 16-bit floats */
   g->gen_fmt = srgb || g->hdr ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
   g->a1 = g->perf ? 1 : 2; g->a3 = g->perf ? 2 : 4;
   g->n1 = g->perf ? 3 : 4; g->n2 = g->perf ? 2 : 4; g->nm = g->perf ? 1 : 2;
   if (!kk_lsfg_sampler(g, 0, MTLSamplerAddressModeClampToBorderColor, MTLSamplerBorderColorTransparentBlack)
       || !kk_lsfg_sampler(g, 1, MTLSamplerAddressModeClampToBorderColor, MTLSamplerBorderColorOpaqueWhite)
       || !kk_lsfg_sampler(g, 2, MTLSamplerAddressModeClampToEdge, MTLSamplerBorderColorTransparentBlack))
      return false;
   {
      static const uint8_t zero[256];
      g->zero_cb = [g->dev newBufferWithBytes:zero length:sizeof zero options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
      MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
      d.usage = MTLTextureUsageShaderRead;
      d.storageMode = MTLStorageModeShared;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      g->dummy.t = [g->dev newTextureWithDescriptor:d];
      g->dummy.w = g->dummy.h = 1;
      if (!g->zero_cb || !g->dummy.t) { kk_lsfg_say(g, "no empty buffer or texture"); return false; }
      [g->dummy.t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:zero bytesPerRow:4];
      g->res[g->nres++] = g->zero_cb;
      g->res[g->nres++] = g->dummy.t;
   }
   for (i = 0; i < 2; i++) if (!kk_lsfg_img_make(g, &g->in[i], g->w, g->h, g->fmt, false)) return false;
   for (i = 0; i < g->n; i++) if (!kk_lsfg_img_make(g, &g->gen[i], g->w, g->h, g->gen_fmt, true)) return false;
   g->fw = kk_lsfg_max1((unsigned)(g->w / g->flow)); g->fh = kk_lsfg_max1((unsigned)(g->h / g->flow));
   for (i = 0; i < 7; i++) if (!kk_lsfg_img_make(g, &g->mip[i], g->fw >> i, g->fh >> i, MTLPixelFormatR8Unorm, true)) return false;
   for (i = 0; i < 7; i++) {
      struct kk_lsfg_alpha *a = &g->alpha[i];
      unsigned ew = kk_lsfg_max1(g->fw >> i), eh = kk_lsfg_max1(g->fh >> i);
      a->hw = kk_lsfg_half(ew); a->hh = kk_lsfg_half(eh); a->qw = kk_lsfg_half(a->hw); a->qh = kk_lsfg_half(a->hh);
      if (!kk_lsfg_work(g, a->t1, g->a1, a->hw, a->hh, MTLPixelFormatRGBA8Unorm) || !kk_lsfg_work(g, a->t2, g->a1, a->hw, a->hh, MTLPixelFormatRGBA8Unorm)
          || !kk_lsfg_work(g, a->t3, g->a3, a->qw, a->qh, MTLPixelFormatRGBA8Unorm))
         return false;
      for (s = 0; s < 3; s++) if (!kk_lsfg_work(g, a->out[s], g->a3, a->qw, a->qh, MTLPixelFormatRGBA8Unorm)) return false;
   }
   g->beta.w = g->alpha[0].qw; g->beta.h = g->alpha[0].qh;
   if (!kk_lsfg_work(g, g->beta.t1, 2, g->beta.w, g->beta.h, MTLPixelFormatRGBA8Unorm) || !kk_lsfg_work(g, g->beta.t2, 2, g->beta.w, g->beta.h, MTLPixelFormatRGBA8Unorm))
      return false;
   for (k = 0; k < 6; k++) if (!kk_lsfg_img_make(g, &g->beta.out[k], g->beta.w >> k, g->beta.h >> k, MTLPixelFormatR8Unorm, true)) return false;
   for (i = 0; i < 7; i++) {
      struct kk_lsfg_gamma *c = &g->gamma[i];
      c->w = g->alpha[6 - i].qw; c->h = g->alpha[6 - i].qh;
      if (!kk_lsfg_work(g, c->t1, g->n1, c->w, c->h, MTLPixelFormatRGBA8Unorm) || !kk_lsfg_work(g, c->t2, g->n2, c->w, c->h, MTLPixelFormatRGBA8Unorm)
          || !kk_lsfg_img_make(g, &c->out, c->w, c->h, MTLPixelFormatRGBA16Float, true))
         return false;
   }
   for (k = 0; k < 3; k++) {
      struct kk_lsfg_delta *d = &g->delta[k];
      d->w = g->alpha[6 - (k + 4)].qw; d->h = g->alpha[6 - (k + 4)].qh;
      if (!kk_lsfg_work(g, d->t1, g->n1, d->w, d->h, MTLPixelFormatRGBA8Unorm) || !kk_lsfg_work(g, d->t2, g->n2, d->w, d->h, MTLPixelFormatRGBA8Unorm)
          || !kk_lsfg_img_make(g, &d->out1, d->w, d->h, MTLPixelFormatRGBA16Float, true) || !kk_lsfg_img_make(g, &d->out2, d->w, d->h, MTLPixelFormatRGBA16Float, true))
         return false;
   }
   /* every shader up front, so a missing or refused one is known before the first frame */
   ids[0] = &g->id->mip; ids[1] = &g->id->gen; ids[2] = g->id->alpha; ids[3] = g->id->beta; ids[4] = g->id->gamma; ids[5] = g->id->delta;
   for (i = 0; i < 6; i++)
      for (k = 0; k < counts[i]; k++)
         if (!kk_lsfg_shader(g, ids[i][k], get, ctx)) return false;
   /* the six frames of the history's cycle (the two frames of `in`, the three of alpha's output) */
   for (ph = 0; ph < 6; ph++) {
      uint64_t f = (uint64_t)ph;
      int lvl;
      unsigned p;
      if (!kk_lsfg_mipmaps(g, ph, f)) return false;
      for (lvl = 6; lvl >= 0; lvl--) if (!kk_lsfg_alpha(g, ph, lvl, f)) return false;
      if (!kk_lsfg_beta(g, ph, f)) return false;
      g->nrec_base[ph] = g->nrec[ph];
      for (p = 0; p < g->n; p++) {
         for (lvl = 0; lvl < 7; lvl++) {
            if (!kk_lsfg_gamma(g, ph, lvl, f, p)) return false;
            if (lvl >= 4 && !kk_lsfg_delta(g, ph, lvl - 4, f, p)) return false;
         }
         if (!kk_lsfg_generate(g, ph, f, p)) return false;
      }
   }
   g->tables = [g->dev newBufferWithBytes:g->tables_cpu length:(NSUInteger)g->ntables * KK_LSFG_TABLE * sizeof(uint64_t)
                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
   if (!g->tables) { kk_lsfg_say(g, "no buffer for the descriptor tables"); return false; }
   g->res[g->nres++] = g->tables;
   g->fence = [g->dev newFence];
   return g->fence != nil;
}

static struct kk_lsfg *kk_lsfg_create(id<MTLDevice> dev, unsigned w, unsigned h, MTLPixelFormat format, unsigned generated, float flow,
                               bool performance, kk_lsfg_shader_fn shaders, void *ctx, char *why, int cap) {
   struct kk_lsfg *g = calloc(1, sizeof *g);
   if (why && cap > 0) why[0] = 0;
   if (!g) return NULL;
   g->dev = [dev retain];
   g->w = w; g->h = h; g->fmt = format;
   g->n = generated < 1 ? 1 : generated > 3 ? 3 : generated;
   g->flow = flow < 1.0f ? 1.0f : flow > 4.0f ? 4.0f : flow;
   g->perf = performance;
   g->id = performance ? &kk_lsfg_performance : &kk_lsfg_quality;
   g->why = why; g->why_cap = cap;
   @autoreleasepool {
      if (!kk_lsfg_build(g, shaders, ctx)) {
         g->why = NULL;
         kk_lsfg_destroy(g);
         return NULL;
      }
   }
   g->why = NULL;
   return g;
}

static unsigned kk_lsfg_encode(struct kk_lsfg *g, id<MTLCommandBuffer> cb, id<MTLTexture> frame, bool generate, __unsafe_unretained id<MTLTexture> out[3]) {
   uint64_t f = g->frame;
   int ph = (int)(f % 6);
   bool made = generate && g->history >= 2;
   unsigned n = made ? g->nrec[ph] : g->nrec_base[ph], i;
   id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
   id<MTLComputeCommandEncoder> enc;
   [blit waitForFence:g->fence];   /* the last frame's passes read the picture this one replaces */
   [blit copyFromTexture:frame toTexture:g->in[f % 2].t];
   [blit updateFence:g->fence];
   [blit endEncoding];
   enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
   [enc waitForFence:g->fence];
   [enc useResources:g->res count:g->nres usage:MTLResourceUsageRead | MTLResourceUsageWrite];
   [enc setBuffer:g->tables offset:0 atIndex:0];
   for (i = 0; i < n; i++) {
      const struct kk_lsfg_rec *r = &g->rec[ph][i];
      const unsigned *tg = g->pso_tg[r->pso];
      if (i) [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
      [enc setBufferOffset:(NSUInteger)r->table * KK_LSFG_TABLE * sizeof(uint64_t) atIndex:0];
      [enc setComputePipelineState:g->pso[r->pso]];
      [enc dispatchThreadgroups:MTLSizeMake(r->gx, r->gy, 1) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
   }
   [enc updateFence:g->fence];
   [enc endEncoding];
   g->frame++;
   if (g->history < 3) g->history++;
   if (!made) return 0;
   for (i = 0; i < g->n; i++) out[i] = g->gen[i].t;
   return g->n;
}

static id<MTLFence> kk_lsfg_done_fence(struct kk_lsfg *g) { return g->fence; }
static void kk_lsfg_break_history(struct kk_lsfg *g) { g->history = 0; }

static void kk_lsfg_destroy(struct kk_lsfg *g) {
   unsigned i;
   if (!g) return;
   for (i = 0; i < g->nres; i++) [g->res[i] release];   /* every texture and buffer made is in res, once */
   for (i = 0; i < 3; i++) [g->smp[i] release];
   for (i = 0; i < g->npso; i++) [g->pso[i] release];
   [g->fence release];
   for (i = 0; i < 6; i++) free(g->rec[i]);
   free(g->tables_cpu);
   [g->dev release];
   free(g);
}

/* ---- the session: the app's control file, the shaders it wrote, the passes, the status for the menu ---- */

#define KK_LSFG_LOG(...) do { fprintf(stderr, "[lsfg] kosmickrisp " __VA_ARGS__); fflush(stderr); } while (0)

/* The shaders the app translated for this session (MADEIRA_LSFG_HOST_MSL): "LSFM", u32 version 1, u32 count, then for each
 * u32 id, u32 thread group x, y, z, u32 size and the Metal Shading Language source (size bytes, no terminator). */
struct kk_lsfg_msl {
   unsigned id, tg[3];
   char *text;
};
struct kk_lsfg_store {
   struct kk_lsfg_msl *v;
   unsigned n;
};
static int kk_lsfg_store_load(const char *path, struct kk_lsfg_store *st, char *why, int cap) {
   FILE *f = path && *path ? fopen(path, "rb") : NULL;
   unsigned char hdr[12];
   uint32_t count, i;
   memset(st, 0, sizeof *st);
   if (!f) { snprintf(why, (size_t)cap, "the translated shaders are not there (%s)", path && *path ? path : "MADEIRA_LSFG_HOST_MSL not set"); return 0; }
   if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "LSFM", 4) || hdr[4] != 1 || hdr[5] || hdr[6] || hdr[7]) {
      snprintf(why, (size_t)cap, "the translated shaders' file cannot be read");
      fclose(f);
      return 0;
   }
   memcpy(&count, hdr + 8, 4);
   if (count == 0 || count > 256) { snprintf(why, (size_t)cap, "the translated shaders' file has %u shaders", count); fclose(f); return 0; }
   st->v = calloc(count, sizeof *st->v);
   for (i = 0; st->v && i < count; i++) {
      uint32_t w[5];
      if (fread(w, 4, 5, f) != 5 || w[4] == 0 || w[4] > (8u << 20)) break;
      st->v[i].id = w[0]; st->v[i].tg[0] = w[1]; st->v[i].tg[1] = w[2]; st->v[i].tg[2] = w[3];
      st->v[i].text = malloc((size_t)w[4] + 1);
      if (!st->v[i].text || fread(st->v[i].text, 1, w[4], f) != w[4]) { free(st->v[i].text); st->v[i].text = NULL; break; }
      st->v[i].text[w[4]] = 0;
      st->n++;
   }
   fclose(f);
   if (st->n != count) { snprintf(why, (size_t)cap, "the translated shaders' file is cut short (%u of %u)", st->n, count); return 0; }
   return 1;
}
static void kk_lsfg_store_free(struct kk_lsfg_store *st) {
   unsigned i;
   for (i = 0; i < st->n; i++) free(st->v[i].text);
   free(st->v);
   memset(st, 0, sizeof *st);
}
static int kk_lsfg_store_get(void *ctx, unsigned id, struct kk_lsfg_shader *out) {
   const struct kk_lsfg_store *st = ctx;
   unsigned i;
   for (i = 0; i < st->n; i++)
      if (st->v[i].id == id) { out->msl = st->v[i].text; memcpy(out->tg, st->v[i].tg, sizeof out->tg); return 1; }
   return 0;
}

static const char *kk_lsfg_show_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct LsfgOut { float4 pos [[position]]; float2 uv; };\n"
   "vertex LsfgOut lsfg_vs(uint vid [[vertex_id]]) {\n"
   "  LsfgOut o; float2 p = float2((vid << 1) & 2, vid & 2);\n"
   "  o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0); o.uv = p; return o;\n"
   "}\n"
   "constexpr sampler lsfg_s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
   "fragment float4 lsfg_show(LsfgOut in [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
   "  return float4(t.sample(lsfg_s, in.uv).rgb, 1.0);\n"
   "}\n";

/* What the passes were built for. */
struct kk_lsfg_key {
   unsigned w, h, generated;
   unsigned long format, drawable;
   float flow;
   bool performance;
};

static struct {
   pthread_mutex_t mu;
   _Atomic int want;                  /* -1 until read; 0 or 1 */
   char ctl[1024], status[1100];
   /* the control file as last read (the worker) */
   bool seen, enabled, force, measure, performance;
   unsigned generated;
   float flow;
   double hz, polled;
   struct timespec mtime;
   off_t size;
   /* the passes: g, show, key, building, want_key, dead, dead_key, why under mu; the worker alone drops them */
   struct kk_lsfg *g;
   id<MTLRenderPipelineState> show;
   struct kk_lsfg_key key, want_key, dead_key;
   bool building, dead;
   char why[300];
   id<MTLCommandBuffer> last;         /* the worker: the last command buffer of the passes */
   /* the status (the worker) */
   double stat_t, cost_ms;
   unsigned long long frames, made, fast;
   bool said_off, said_start;
} g_kk_lsfg = { .mu = PTHREAD_MUTEX_INITIALIZER, .want = -1, .generated = 1, .flow = 1.0f };

bool wsi_metal_lsfg_wanted(void) {
   int w = atomic_load_explicit(&g_kk_lsfg.want, memory_order_relaxed);
   if (w < 0) {
      const char *c = getenv("MADEIRA_LSFG_HOST_CTL");
      w = c && *c && strlen(c) < sizeof g_kk_lsfg.ctl - 1;
      if (w) {
         pthread_mutex_lock(&g_kk_lsfg.mu);
         snprintf(g_kk_lsfg.ctl, sizeof g_kk_lsfg.ctl, "%s", c);
         snprintf(g_kk_lsfg.status, sizeof g_kk_lsfg.status, "%s.status", c);
         pthread_mutex_unlock(&g_kk_lsfg.mu);
         KK_LSFG_LOG("asked for by the app (control file %s): the game draws into stand-ins\n", c);
      }
      atomic_store_explicit(&g_kk_lsfg.want, w, memory_order_relaxed);
   }
   return w > 0;
}

static void kk_lsfg_status(const char *text) {
   int fd = open(g_kk_lsfg.status, O_WRONLY | O_CREAT | O_TRUNC, 0644);
   if (fd < 0) return;
   if (write(fd, text, strlen(text)) < 0) { /* the menu shows nothing new */ }
   close(fd);
}

/* The control file the app rewrites when the in-game menu changes something: "enabled=1", "generated=2", "flow=1.5", "force=1",
 * "performance=1", "measure=1", "hz=120" (as DXMT reads it). Looked at twice a second at most, read again when it changed. */
static void kk_lsfg_poll(void) {
   double now = CACurrentMediaTime();
   struct stat sb;
   char buf[2048], *line, *save = NULL;
   bool en, fc, ms, pf;
   unsigned gen;
   float fl;
   double hz;
   int fd;
   ssize_t got;
   if (g_kk_lsfg.polled && now - g_kk_lsfg.polled < 0.5) return;
   g_kk_lsfg.polled = now;
   if (stat(g_kk_lsfg.ctl, &sb) != 0) {
      if (g_kk_lsfg.seen) { g_kk_lsfg.seen = false; g_kk_lsfg.enabled = false; }
      return;
   }
   if (g_kk_lsfg.seen && sb.st_size == g_kk_lsfg.size && sb.st_mtimespec.tv_sec == g_kk_lsfg.mtime.tv_sec
       && sb.st_mtimespec.tv_nsec == g_kk_lsfg.mtime.tv_nsec)
      return;
   fd = open(g_kk_lsfg.ctl, O_RDONLY);
   if (fd < 0) return;
   got = read(fd, buf, sizeof buf - 1);
   close(fd);
   if (got < 0) return;
   buf[got] = 0;
   g_kk_lsfg.size = sb.st_size; g_kk_lsfg.mtime = sb.st_mtimespec;
   en = g_kk_lsfg.enabled; fc = g_kk_lsfg.force; ms = g_kk_lsfg.measure; pf = g_kk_lsfg.performance;
   gen = g_kk_lsfg.generated; fl = g_kk_lsfg.flow; hz = g_kk_lsfg.hz;
   for (line = strtok_r(buf, "\r\n", &save); line; line = strtok_r(NULL, "\r\n", &save)) {
      char *eq = strchr(line, '=');
      const char *k = line, *v;
      if (!eq) continue;
      *eq = 0; v = eq + 1;
      if (!strcmp(k, "enabled")) en = atoi(v) != 0;
      else if (!strcmp(k, "force")) fc = atoi(v) != 0;
      else if (!strcmp(k, "measure")) ms = atoi(v) != 0;
      else if (!strcmp(k, "performance")) pf = atoi(v) != 0;
      else if (!strcmp(k, "generated")) { int g = atoi(v); gen = g < 1 ? 1 : g > 3 ? 3 : (unsigned)g; }
      else if (!strcmp(k, "flow")) { float f = (float)atof(v); fl = f < 1.0f ? 1.0f : f > 4.0f ? 4.0f : f; }
      else if (!strcmp(k, "hz")) hz = atof(v);
   }
   if (!g_kk_lsfg.seen || en != g_kk_lsfg.enabled || gen != g_kk_lsfg.generated || fl != g_kk_lsfg.flow || pf != g_kk_lsfg.performance
       || fc != g_kk_lsfg.force || ms != g_kk_lsfg.measure) {
      KK_LSFG_LOG("control: %s, %u made a frame, flow 1/%.2g, %s passes%s%s\n", en ? "on" : "off", gen, (double)fl, pf ? "lighter" : "quality",
                  fc ? ", always" : "", ms ? ", measure only" : "");
   }
   g_kk_lsfg.seen = true;
   g_kk_lsfg.enabled = en; g_kk_lsfg.force = fc; g_kk_lsfg.measure = ms; g_kk_lsfg.performance = pf;
   g_kk_lsfg.generated = gen; g_kk_lsfg.flow = fl; g_kk_lsfg.hz = hz;
}

/* The passes are given up (the worker): destroyed once the GPU is done with the last frame that used them. */
static void kk_lsfg_drop(void) {
   struct kk_lsfg *g;
   id<MTLRenderPipelineState> show;
   id<MTLCommandBuffer> last = g_kk_lsfg.last;
   pthread_mutex_lock(&g_kk_lsfg.mu);
   g = g_kk_lsfg.g; show = g_kk_lsfg.show;
   g_kk_lsfg.g = NULL; g_kk_lsfg.show = nil;
   pthread_mutex_unlock(&g_kk_lsfg.mu);
   g_kk_lsfg.last = nil;
   if (!g && !show) { [last release]; return; }
   dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
      if (last) [last waitUntilCompleted];
      [last release];
      [show release];
      kk_lsfg_destroy(g);
   });
}

/* Builds the passes for `key` on a background queue (the shaders compile: seconds). */
static void kk_lsfg_kick(id<MTLDevice> dev, struct kk_lsfg_key key) {
   const char *e = getenv("MADEIRA_LSFG_HOST_MSL");
   char *msl_path = strdup(e ? e : "");
   pthread_mutex_lock(&g_kk_lsfg.mu);
   g_kk_lsfg.building = true;
   g_kk_lsfg.want_key = key;
   pthread_mutex_unlock(&g_kk_lsfg.mu);
   [dev retain];
   dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      @autoreleasepool {
         struct kk_lsfg_store st;
         struct kk_lsfg *g = NULL;
         id<MTLRenderPipelineState> show = nil;
         char why[300] = "";
         double t0 = CACurrentMediaTime();
         if (kk_lsfg_store_load(msl_path, &st, why, sizeof why))
            g = kk_lsfg_create(dev, key.w, key.h, (MTLPixelFormat)key.format, key.generated, key.flow, key.performance, kk_lsfg_store_get, &st,
                               why, sizeof why);
         kk_lsfg_store_free(&st);
         free(msl_path);
         if (g) {
            NSError *err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kk_lsfg_show_msl] options:nil error:&err];
            id<MTLFunction> vs = [lib newFunctionWithName:@"lsfg_vs"], fs = [lib newFunctionWithName:@"lsfg_show"];
            MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = vs; d.fragmentFunction = fs;
            d.colorAttachments[0].pixelFormat = (MTLPixelFormat)key.drawable;
            show = vs && fs ? [dev newRenderPipelineStateWithDescriptor:d error:&err] : nil;
            [d release]; [vs release]; [fs release]; [lib release];
            if (!show) {
               snprintf(why, sizeof why, "no pipeline to show the frames made (%s)", err ? err.localizedDescription.UTF8String : "no reason given");
               kk_lsfg_destroy(g);
               g = NULL;
            }
         }
         pthread_mutex_lock(&g_kk_lsfg.mu);
         g_kk_lsfg.building = false;
         if (g && !memcmp(&key, &g_kk_lsfg.want_key, sizeof key) && !g_kk_lsfg.g) {
            g_kk_lsfg.g = g; g_kk_lsfg.show = show; g_kk_lsfg.key = key;
            g = NULL; show = nil;
            KK_LSFG_LOG("ready in %.0f ms: %ux%u Metal format %lu, %s passes, motion search %ux%u, %u made a frame\n", (CACurrentMediaTime() - t0) * 1000.0,
                        key.w, key.h, key.format, key.performance ? "lighter" : "quality", (unsigned)(key.w / key.flow), (unsigned)(key.h / key.flow), key.generated);
         } else if (!g && !memcmp(&key, &g_kk_lsfg.want_key, sizeof key)) {
            g_kk_lsfg.dead = true;
            g_kk_lsfg.dead_key = key;
            snprintf(g_kk_lsfg.why, sizeof g_kk_lsfg.why, "%s", why[0] ? why : "the passes could not be built");
            KK_LSFG_LOG("could not be set up: %s\n", g_kk_lsfg.why);
         }
         pthread_mutex_unlock(&g_kk_lsfg.mu);
         [show release];
         kk_lsfg_destroy(g);   /* built for settings that changed meanwhile */
         [dev release];
      }
   });
}

unsigned wsi_metal_lsfg_run(id<MTLCommandQueue> queue, id<MTLTexture> picture, MTLPixelFormat drawable_format, double dt, int hz,
                            int backlog, __unsafe_unretained id<MTLTexture> out[3], id<MTLCommandBuffer> *reads) {
   double now = CACurrentMediaTime(), screen, secs;
   struct kk_lsfg_key key;
   struct kk_lsfg *g;
   unsigned made = 0;
   bool can;
   char text[600];
   *reads = nil;
   if (!wsi_metal_lsfg_wanted()) return 0;
   kk_lsfg_poll();
   if (!g_kk_lsfg.enabled) {
      if (g_kk_lsfg.g) kk_lsfg_drop();
      if (!g_kk_lsfg.said_off) { kk_lsfg_status("state=off\n"); g_kk_lsfg.said_off = true; }
      g_kk_lsfg.said_start = false;
      g_kk_lsfg.frames = g_kk_lsfg.made = g_kk_lsfg.fast = 0; g_kk_lsfg.stat_t = 0; g_kk_lsfg.cost_ms = 0;
      return 0;
   }
   g_kk_lsfg.said_off = false;
   memset(&key, 0, sizeof key);   /* compared with memcmp: no stray bytes */
   key.w = (unsigned)picture.width; key.h = (unsigned)picture.height; key.generated = g_kk_lsfg.generated;
   key.format = (unsigned long)picture.pixelFormat; key.drawable = (unsigned long)drawable_format;
   key.flow = g_kk_lsfg.flow; key.performance = g_kk_lsfg.performance;
   {
      bool stale, dead, building;
      pthread_mutex_lock(&g_kk_lsfg.mu);
      g = g_kk_lsfg.g;
      stale = g && memcmp(&g_kk_lsfg.key, &key, sizeof key) != 0;   /* another size, format or setting: built again */
      dead = g_kk_lsfg.dead && !memcmp(&g_kk_lsfg.dead_key, &key, sizeof key);
      building = g_kk_lsfg.building;
      if (g_kk_lsfg.dead && !dead) g_kk_lsfg.dead = false;   /* the settings changed since it failed: try again */
      pthread_mutex_unlock(&g_kk_lsfg.mu);
      if (stale) { kk_lsfg_drop(); g = NULL; g_kk_lsfg.said_start = false; }
      if (dead) {
         if (!(g_kk_lsfg.stat_t > 0) || now - g_kk_lsfg.stat_t >= 2.0) {
            g_kk_lsfg.stat_t = now;
            snprintf(text, sizeof text, "state=error\nmessage=%s\n", g_kk_lsfg.why);
            kk_lsfg_status(text);
         }
         return 0;
      }
      if (!g) {
         if (!building) kk_lsfg_kick(picture.device, key);
         if (!g_kk_lsfg.said_start) { kk_lsfg_status("state=starting\n"); g_kk_lsfg.said_start = true; }
         g_kk_lsfg.stat_t = 0;
         return 0;
      }
   }
   g_kk_lsfg.frames++;
   screen = g_kk_lsfg.hz > 0 ? g_kk_lsfg.hz : hz > 0 ? hz : 60.0;
   /* the screen has to be able to show the extra frames (a game near the screen's rate gets none and keeps no history),
    * unless asked for anyway; a worker with another frame ready behind this one is behind and makes none */
   can = dt > 0 && dt <= 0.16 && backlog == 0 && (g_kk_lsfg.force || dt >= ((double)key.generated + 0.9) / screen);
   if (!can) {
      kk_lsfg_break_history(g);
      g_kk_lsfg.fast++;
   } else {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      double c0 = CACurrentMediaTime();
      if (cb) {
         made = kk_lsfg_encode(g, cb, picture, true, out);
         [cb commit];
         *reads = [cb retain];
         [g_kk_lsfg.last release];
         g_kk_lsfg.last = [cb retain];
      }
      g_kk_lsfg.cost_ms += (CACurrentMediaTime() - c0) * 1000.0;
      g_kk_lsfg.made += made;
      if (g_kk_lsfg.measure) made = 0;   /* "measure only": the passes ran, nothing extra is shown */
   }
   secs = now - g_kk_lsfg.stat_t;
   if (g_kk_lsfg.stat_t > 0 && secs >= 2.0) {
      double passes = g_kk_lsfg.frames > g_kk_lsfg.fast ? g_kk_lsfg.cost_ms / (double)(g_kk_lsfg.frames - g_kk_lsfg.fast) : 0.0;
      KK_LSFG_LOG("%.1f s: game %.1f fps (frame %.1f ms), generated %.1f/s, frames without (%llu: screen %.0f Hz cannot show more, or the "
                  "worker was behind), passes cost %.2f ms on the worker per frame\n",
                  secs, g_kk_lsfg.frames / secs, dt * 1000.0, g_kk_lsfg.made / secs, g_kk_lsfg.fast, screen, passes);
      snprintf(text, sizeof text, "state=%s\ngame=%.1f\ngenerated=%.1f\nwithout=%llu\nframes=%llu\nscreen=%.0f\ncost=%.2f\nsize=%ux%u\nflow=%ux%u\n",
               g_kk_lsfg.made ? "generating" : "running", g_kk_lsfg.frames / secs, g_kk_lsfg.made / secs, g_kk_lsfg.fast, g_kk_lsfg.frames, screen,
               passes, key.w, key.h, (unsigned)(key.w / key.flow), (unsigned)(key.h / key.flow));
      kk_lsfg_status(text);
      g_kk_lsfg.stat_t = now; g_kk_lsfg.frames = g_kk_lsfg.made = g_kk_lsfg.fast = 0; g_kk_lsfg.cost_ms = 0;
   } else if (!(g_kk_lsfg.stat_t > 0)) {
      g_kk_lsfg.stat_t = now;
      g_kk_lsfg.frames = g_kk_lsfg.made = g_kk_lsfg.fast = 0; g_kk_lsfg.cost_ms = 0;
   }
   return made;
}

void wsi_metal_lsfg_show(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst) {
   struct kk_lsfg *g = g_kk_lsfg.g;   /* the worker's: only the worker drops it */
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   id<MTLRenderCommandEncoder> enc;
   if (!g || !g_kk_lsfg.show) return;
   rp.colorAttachments[0].texture = dst;
   rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   enc = [cb renderCommandEncoderWithDescriptor:rp];
   [enc waitForFence:kk_lsfg_done_fence(g) beforeStages:MTLRenderStageFragment];   /* after the passes that made it */
   [enc setRenderPipelineState:g_kk_lsfg.show];
   [enc setFragmentTexture:src atIndex:0];
   [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   [enc updateFence:kk_lsfg_done_fence(g) afterStages:MTLRenderStageFragment];   /* the next frame's passes write it again after this */
   [enc endEncoding];
}

void wsi_metal_lsfg_session_ended(void) {
   if (atomic_load_explicit(&g_kk_lsfg.want, memory_order_relaxed) > 0) {
      kk_lsfg_drop();
      g_kk_lsfg.seen = false; g_kk_lsfg.enabled = false; g_kk_lsfg.polled = 0;
      g_kk_lsfg.said_off = g_kk_lsfg.said_start = false;
      pthread_mutex_lock(&g_kk_lsfg.mu);
      g_kk_lsfg.dead = false;
      memset(&g_kk_lsfg.want_key, 0, sizeof g_kk_lsfg.want_key);   /* a build still on its way is not installed */
      pthread_mutex_unlock(&g_kk_lsfg.mu);
   }
   atomic_store_explicit(&g_kk_lsfg.want, -1, memory_order_relaxed);   /* the next session reads its own variable */
}
