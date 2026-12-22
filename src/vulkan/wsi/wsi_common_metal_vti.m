/*
 * Copyright 2026 BCD (thebcd69)
 *
 * SPDX-License-Identifier: MIT
 */

/* madeira-bcd: Apple's VideoToolbox low-latency frame interpolation (iOS 26)
 * for the presents of a Vulkan swapchain, the way BCD's winemetal does it for
 * DirectX games (tools/patch-winemetal-vt-interp.py in BCD's tree): one or
 * three pictures between every two frames of the game, made from the two
 * pictures alone on a worker thread.
 *
 * Inert unless MADEIRA_VT_INTERP is 1 or 3 (the app exports it for a game
 * whose own line `vt-interpolation` asks): wsi_metal_vti_wanted() is false,
 * every swapchain is made as before and wsi_metal_vti_present() returns false
 * at once.
 *
 * With it, for the followed layer (the first whose picture is 640x360 or more):
 *   - the game never takes the layer's drawables: KosmicKrisp's swapchain image
 *     is copied into one of three stand-in textures of this module's own
 *     (wsi_metal_vti_acquire; see "stand-ins" below for why);
 *   - at each present, on the game's thread: the device's Metal 4 queue signals
 *     an event after the copy into the stand-in, and a command buffer of this
 *     module's own queue waits for that event and copies the picture into a
 *     pixel buffer (BGRA, or two planes of 8-bit 4:2:0, whichever the
 *     processor takes). The stand-in goes to the worker; the game's thread
 *     never waits for the model or for a drawable;
 *   - on the worker, once that copy has completed on the GPU (its completion
 *     handler hands the frame over; frames go in the order of their presents):
 *     it lets VideoToolbox make the pictures between the frame before and this
 *     one, presents each from a drawable and a command buffer of its own at its
 *     own time, and then the game's own frame, copied from the stand-in as it
 *     is, from a drawable of its own; the stand-in then goes back to the game.
 *     A game whose GPU is behind has several frames on their way at once (X-Plane
 *     12 in flight: 130-155 ms from a present to its frame done on the GPU); a
 *     worker that sat waiting for each one in turn, with three source buffers,
 *     gave one frame in five its picture (build 704), so the worker never waits
 *     for the GPU and there are six source buffers.
 * Pictures are made only when the screen can show them (game frame time x the
 * screen's top rate: 2 for one, 4 for three) and only while no other frame is
 * ready for the worker, so a model that is too slow costs the extra pictures,
 * not the game's frames. A frame-rate limit holds the game's own frames (Wine's
 * win32u, before the present); the pictures come on top. A session is made on a
 * background queue (the model takes longer than a frame to load) and frames
 * present as without the key until it is there. Three errors in a row, a
 * picture format that is not one of the four 8-bit ones, a size the processor
 * refuses: one line in the log says why and the game goes on without extra
 * pictures. madeira_kk_vti_set() is the in-game menu's switch,
 * madeira_kk_vti_status() its status.
 *
 * With MADEIRA_LSFG_HOST_CTL (the app's control file of Lossless Scaling's
 * frame generation, for a game whose `lossless-scaling` line asks) the same
 * stand-ins and worker carry Lossless Scaling's frames instead
 * (wsi_common_metal_lsfg.m): a frame reaches the worker once it is done on the
 * GPU, the passes run there, and the frames they make are presented as the
 * pictures are; VideoToolbox makes none in that session. */

#include "wsi_common_metal_vti.h"
#include "wsi_common_metal_lsfg.h"

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/CABase.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <VideoToolbox/VideoToolbox.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef KK_VTI_AVAILABLE   /* the host check defines it when it builds with stand-ins */
#define KK_VTI_AVAILABLE @available(iOS 26.0, macOS 26.0, *)
#endif
#if TARGET_OS_SIMULATOR
#define KK_VTI_BUILT 0     /* VideoToolbox's frame processors are not in the simulator's SDK */
#else
#define KK_VTI_BUILT 1
#endif

#define KK_VTI_LOG(...) do { fprintf(stderr, "[vt-interp] kosmickrisp " __VA_ARGS__); fflush(stderr); } while (0)

/* kkvti-pure-begin: plain C (BCD's tests/host/check-kk-vt-interp.py compiles these on the host) */
/* MADEIRA_VT_INTERP: how many pictures between two frames. 1 or 3; anything else is off. */
static int kk_vti_parse(const char *text) {
   int v = text ? atoi(text) : 0;
   return v == 1 ? 1 : v == 3 ? 3 : 0;
}
/* How many pictures this game frame gets. want: 1 or 3 (what the session was made for). dt: the game's frame time in
 * seconds. hz: the screen's top rate (0 = not known: 60). backlog: frames waiting behind this one on the worker. The
 * screen has to be able to show them all (a little slack for a game just above half or a quarter of the rate), and a
 * worker that is behind makes none, so it catches up. */
static int kk_vti_count(int want, double dt, int hz, int backlog) {
   double shown;
   if (want < 1 || backlog > 0 || !(dt > 0.0)) return 0;
   if (hz <= 0) hz = 60;
   shown = dt * (double)hz * 1.05;   /* how many screen refreshes one game frame lasts */
   if (want >= 3 && shown >= 4.0) return 3;
   return shown >= 2.0 ? 1 : 0;
}
/* When picture i of n (i = 1..n) and the game's own frame (i = n + 1) go to the screen, in seconds after the first. */
static double kk_vti_offset(int i, int n, double dt) {
   if (n < 1 || i <= 1) return 0.0;
   if (i > n + 1) i = n + 1;
   return dt * (double)(i - 1) / (double)(n + 1);
}
#define KK_VTI_BGRA 0x42475241u   /* 'BGRA' */
#define KK_VTI_420F 0x34323066u   /* '420f': 8-bit 4:2:0, two planes, full range */
#define KK_VTI_420V 0x34323076u   /* '420v': the same, video range */
/* The pixel format used, of those the processor takes: BGRA first, then 4:2:0 full range, then video range. 0 = none. */
static unsigned kk_vti_pick(const unsigned *fourcc, int count) {
   static const unsigned order[3] = { KK_VTI_BGRA, KK_VTI_420F, KK_VTI_420V };
   int o, i;
   for (o = 0; o < 3; o++)
      for (i = 0; i < count; i++)
         if (fourcc[i] == order[o]) return order[o];
   return 0;
}
/* The drawable formats handled (Metal's numbers: BGRA8Unorm 80, BGRA8Unorm_sRGB 81, RGBA8Unorm 70, RGBA8Unorm_sRGB 71).
 * *linear: reading such a texture gives linear values (the picture is stored sRGB-encoded). 0 = not handled. */
static int kk_vti_layer_format(unsigned long fmt, int *linear) {
   *linear = fmt == 81 || fmt == 71;
   return fmt == 80 || fmt == 81 || fmt == 70 || fmt == 71;
}
/* A pixel format's four letters for the log. */
static const char *kk_vti_fourcc(unsigned v, char out[8]) {
   int i;
   for (i = 0; i < 4; i++) {
      unsigned c = (v >> (24 - 8 * i)) & 0xff;
      out[i] = (c >= 32 && c < 127) ? (char)c : '?';
   }
   out[4] = 0;
   return out;
}
/* kkvti-pure-end */

static const char *kk_vti_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct VtiOut { float4 pos [[position]]; float2 uv; };\n"
   "struct VtiArgs { float lin; float video; };\n"
   "vertex VtiOut vti_vs(uint vid [[vertex_id]]) {\n"
   "  VtiOut o; float2 p = float2((vid << 1) & 2, vid & 2);\n"
   "  o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0); o.uv = p; return o;\n"
   "}\n"
   "constexpr sampler vti_s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
   "static float3 vti_encode(float3 c) { c = saturate(c); return mix(c * 12.92, 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }\n"
   "static float3 vti_decode(float3 c) { c = saturate(c); return mix(c / 12.92, pow((c + 0.055) / 1.055, float3(2.4)), step(0.04045, c)); }\n"
   "static float3 vti_stored(texture2d<float> t, float2 uv, float lin) {\n"
   "  float3 c = t.sample(vti_s, uv).rgb; return lin > 0.5 ? vti_encode(c) : saturate(c);\n"
   "}\n"
   "fragment float4 vti_copy(VtiOut in [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
   "  return float4(t.sample(vti_s, in.uv).rgb, 1.0);\n"
   "}\n"
   "fragment float4 vti_y(VtiOut in [[stage_in]], texture2d<float> t [[texture(0)]], constant VtiArgs &a [[buffer(0)]]) {\n"
   "  float y = dot(vti_stored(t, in.uv, a.lin), float3(0.2126, 0.7152, 0.0722));\n"
   "  if (a.video > 0.5) y = (16.0 + 219.0 * y) / 255.0;\n"
   "  return float4(y, 0.0, 0.0, 1.0);\n"
   "}\n"
   "fragment float4 vti_c(VtiOut in [[stage_in]], texture2d<float> t [[texture(0)]], constant VtiArgs &a [[buffer(0)]]) {\n"
   "  float3 c = vti_stored(t, in.uv, a.lin);\n"
   "  float y = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
   "  float2 cc = float2((c.b - y) / 1.8556, (c.r - y) / 1.5748);\n"
   "  cc = (128.0 + (a.video > 0.5 ? 224.0 : 255.0) * cc) / 255.0;\n"
   "  return float4(cc, 0.0, 1.0);\n"
   "}\n"
   "fragment float4 vti_rgb(VtiOut in [[stage_in]], texture2d<float> ty [[texture(0)]], texture2d<float> tc [[texture(1)]],\n"
   "                        constant VtiArgs &a [[buffer(0)]]) {\n"
   "  float y = ty.sample(vti_s, in.uv).r;\n"
   "  float2 cc = tc.sample(vti_s, in.uv).rg * 255.0 - 128.0;\n"
   "  if (a.video > 0.5) { y = (y * 255.0 - 16.0) / 219.0; cc = cc / 224.0; } else { cc = cc / 255.0; }\n"
   "  float3 c = float3(y + 1.5748 * cc.y, y - 0.1873 * cc.x - 0.4681 * cc.y, y + 1.8556 * cc.x);\n"
   "  return float4(a.lin > 0.5 ? vti_decode(c) : saturate(c), 1.0);\n"
   "}\n";

/* Source buffers: the frame being made into one and the frames on their way to the worker (at most three, one for each
 * stand-in), each worker job reading its own and the one before; two to spare. */
#define KK_VTI_RING 6
/* One session: a processor made for one size, its pixel buffers and their Metal textures. Everything up to `refs` is set
 * once by kk_vti_open and only read afterwards. */
struct kk_vti_session {
   unsigned w, h, fourcc;
   unsigned long layer_fmt;
   int linear, video, planar, frames;   /* frames: 1 or 3, what the configuration was made for */
   int blit_in, blit_out;               /* the pixel buffer's texture has the drawable's own format: plain copies */
   id proc, config;                     /* VTFrameProcessor, VTLowLatencyFrameInterpolationConfiguration */
   CVPixelBufferRef src[KK_VTI_RING], dst[3];
   id<MTLTexture> src_t[KK_VTI_RING][2], dst_t[3][2];
   id<MTLRenderPipelineState> p_in, p_y, p_c, p_out;
   _Atomic int refs;
   _Atomic int reset;                   /* the worker: a copy failed, the next frame has no frame before it */
   /* under g_kk_vti_mu, the game's thread: which buffer the last frame went into */
   int g_last, g_valid;
   long long g_us;
   /* the worker */
   int errors;
};
static struct {
   _Atomic int want;                 /* -1 until MADEIRA_VT_INTERP was read; then 0, 1 or 3 */
   _Atomic int live;                 /* the menu's switch: -1 = as the game started (on), 0 off, 1 on */
   _Atomic int state;                /* 0 nothing yet, 1 the model is loading, 2 ready, -1 not possible (why) */
   _Atomic int outstanding;          /* frames handed to the worker and not presented yet */
   int backlog;                      /* the worker: frames ready for it behind the one it is on */
   _Atomic int attempts;
   _Atomic int hz;                   /* the screen's top rate, 0 until known */
   _Atomic(void *) layer;            /* the layer followed: compared, never dereferenced */
   _Atomic unsigned long long layer_abs;
   _Atomic unsigned w, h;            /* what the session is, or is being, made for */
   _Atomic unsigned long fmt;
   struct kk_vti_session *s;         /* under g_kk_vti_mu */
   uint64_t last_abs;                /* the followed layer's present thread */
   double dt;
   double next_free;                 /* the worker: when the last frame it presented is due */
   char why[220];
   _Atomic unsigned long long frames, generated, skip_rate, skip_busy, errors, pairs, vt_us, wait_us, waits, no_drawable;
   /* the worker's one-second report, for the menu */
   uint64_t stat_abs;
   unsigned long long stat_frames, stat_generated;
   volatile double game_fps, generated_fps, pair_ms;
} g_kk_vti = { .want = -1, .live = -1 };
static pthread_mutex_t g_kk_vti_mu = PTHREAD_MUTEX_INITIALIZER;

/* The module's own queues and event, made once for the device the drawables come from. `queue` takes the copies into the
 * source buffers, each waiting for the device's queue; `out` the worker's pictures and frames, so that they never queue
 * on the GPU behind the copies of later frames still waiting for the game's (a command buffer waits for the ones before
 * it on its queue). */
static struct {
   pthread_mutex_t mu;
   id<MTLDevice> device;
   id<MTLCommandQueue> queue, out;
   id<MTLSharedEvent> event;
   uint64_t value;                   /* the game's thread */
} g_kk_vti_gpu = { .mu = PTHREAD_MUTEX_INITIALIZER };

/* The screen's top rate, read once on the main thread (UIKit's UIScreen is in the app's process; the driver does not link
 * it). MADEIRA_VT_PANEL_HZ names it instead (the host check). Until it is known the count takes 60. */
static void kk_vti_learn_hz(void) {
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      const char *e = getenv("MADEIRA_VT_PANEL_HZ");
      if (e && atoi(e) > 0) {
         atomic_store_explicit(&g_kk_vti.hz, atoi(e), memory_order_relaxed);
         return;
      }
      dispatch_async(dispatch_get_main_queue(), ^{
         Class screen = NSClassFromString(@"UIScreen");
         SEL main_sel = sel_registerName("mainScreen"), fps_sel = sel_registerName("maximumFramesPerSecond");
         if (!screen || ![screen respondsToSelector:main_sel]) return;
         id main = ((id (*)(id, SEL))objc_msgSend)(screen, main_sel);
         if (!main || ![main respondsToSelector:fps_sel]) return;
         long hz = (long)((NSInteger (*)(id, SEL))objc_msgSend)(main, fps_sel);
         if (hz > 0 && hz <= 1000) {
            atomic_store_explicit(&g_kk_vti.hz, (int)hz, memory_order_relaxed);
            KK_VTI_LOG("the screen's top rate is %ld Hz\n", hz);
         }
      });
   });
}

static int kk_vti_want(void) {
   int w = atomic_load_explicit(&g_kk_vti.want, memory_order_relaxed);
   if (w >= 0) return w;
   w = kk_vti_parse(getenv("MADEIRA_VT_INTERP"));
   if (w) {
      int ok = 0;
      if (KK_VTI_AVAILABLE) ok = KK_VTI_BUILT;
      if (!ok) {
         KK_VTI_LOG("MADEIRA_VT_INTERP=%d: VideoToolbox frame interpolation needs iOS 26 on a device -- off\n", w);
         w = 0;
      } else {
         KK_VTI_LOG("on: up to %d picture(s) between two frames of the Vulkan game, made by VideoToolbox on a worker thread\n", w);
         kk_vti_learn_hz();
      }
   }
   atomic_store_explicit(&g_kk_vti.want, w, memory_order_relaxed);
   return w;
}
static int kk_vti_on(void) {
   return kk_vti_want() && atomic_load_explicit(&g_kk_vti.live, memory_order_relaxed) != 0;
}
/* A short, bounded wait for the lock (a thread killed with its process can leave it held). */
static int kk_vti_lock(void) {
   int i;
   for (i = 0; i < 20; i++) {
      if (!pthread_mutex_trylock(&g_kk_vti_mu)) return 1;
      usleep(250);
   }
   return 0;
}
static dispatch_queue_t kk_vti_worker(void) {
   static dispatch_queue_t q;
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      q = dispatch_queue_create("madeira.kk-vt-interp", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
   });
   return q;
}
static uint64_t kk_vti_abs_ns(uint64_t abs) {
   static mach_timebase_info_data_t tb;
   if (!tb.denom) mach_timebase_info(&tb);
   return abs * tb.numer / tb.denom;
}
static long long kk_vti_us_between(struct timespec a, struct timespec b) {
   return (long long)(b.tv_sec - a.tv_sec) * 1000000ll + (b.tv_nsec - a.tv_nsec) / 1000;
}

static void kk_vti_close(struct kk_vti_session *s) {
   int i, p;
   if (!s) return;
   @autoreleasepool {
#if KK_VTI_BUILT
      if (KK_VTI_AVAILABLE) [(VTFrameProcessor *)s->proc endSession];
#endif
      [s->proc release]; [s->config release];
      for (i = 0; i < KK_VTI_RING; i++) {
         for (p = 0; p < 2; p++) [s->src_t[i][p] release];
         if (s->src[i]) CVPixelBufferRelease(s->src[i]);
      }
      for (i = 0; i < 3; i++) {
         for (p = 0; p < 2; p++) [s->dst_t[i][p] release];
         if (s->dst[i]) CVPixelBufferRelease(s->dst[i]);
      }
      [s->p_in release]; [s->p_y release]; [s->p_c release]; [s->p_out release];
   }
   KK_VTI_LOG("session for %ux%u closed\n", s->w, s->h);
   free(s);
}
static void kk_vti_release(struct kk_vti_session *s) {
   if (s && atomic_fetch_sub_explicit(&s->refs, 1, memory_order_acq_rel) == 1)
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ kk_vti_close(s); });
}
/* The session in force is given up (the menu's switch, another size, three errors, the end of the game). Frames already
 * with the worker keep their own reference. */
static void kk_vti_drop(int state) {
   struct kk_vti_session *s = NULL;
   if (kk_vti_lock()) {
      s = g_kk_vti.s;
      g_kk_vti.s = NULL;
      atomic_store_explicit(&g_kk_vti.state, state, memory_order_relaxed);
      pthread_mutex_unlock(&g_kk_vti_mu);
   }
   kk_vti_release(s);
}

/* A pixel buffer the processor takes and Metal can draw into. */
static CVPixelBufferRef kk_vti_buffer(NSDictionary *need, unsigned fourcc, unsigned w, unsigned h) {
   NSDictionary *mine = @{ (id)kCVPixelBufferPixelFormatTypeKey: @(fourcc), (id)kCVPixelBufferWidthKey: @(w), (id)kCVPixelBufferHeightKey: @(h),
                           (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
   CFDictionaryRef resolved = NULL;
   CVPixelBufferRef pb = NULL;
   if (need && CVPixelBufferCreateResolvedAttributesDictionary(kCFAllocatorDefault, (CFArrayRef)@[need, mine], &resolved) != kCVReturnSuccess) {
      if (resolved) CFRelease(resolved);
      resolved = NULL;
   }
   if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, fourcc, resolved ? resolved : (CFDictionaryRef)mine, &pb) != kCVReturnSuccess) pb = NULL;
   if (resolved) CFRelease(resolved);
   if (pb) {   /* what the numbers in it mean: sRGB-encoded, BT.709 */
      CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
      CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB, kCVAttachmentMode_ShouldPropagate);
      if (fourcc != KK_VTI_BGRA)
         CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
   }
   return pb;
}
static id<MTLTexture> kk_vti_plane(id<MTLDevice> dev, CVPixelBufferRef pb, int plane, MTLPixelFormat fmt) {
   IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
   size_t w = CVPixelBufferIsPlanar(pb) ? CVPixelBufferGetWidthOfPlane(pb, plane) : CVPixelBufferGetWidth(pb);
   size_t h = CVPixelBufferIsPlanar(pb) ? CVPixelBufferGetHeightOfPlane(pb, plane) : CVPixelBufferGetHeight(pb);
   MTLTextureDescriptor *d;
   if (!surf || !w || !h) return nil;
   d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
   d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
   d.storageMode = MTLStorageModeShared;
   return [dev newTextureWithDescriptor:d iosurface:surf plane:(NSUInteger)plane];
}
/* The textures of a pixel buffer's planes: one (BGRA, in the drawable's own encoding) or two (Y, CbCr). 1 = all there. */
static int kk_vti_planes(id<MTLDevice> dev, CVPixelBufferRef pb, int planar, int linear, id<MTLTexture> t[2]) {
   if (!pb) return 0;
   if (!planar) {
      t[0] = kk_vti_plane(dev, pb, 0, linear ? MTLPixelFormatBGRA8Unorm_sRGB : MTLPixelFormatBGRA8Unorm);
      return t[0] != nil;
   }
   t[0] = kk_vti_plane(dev, pb, 0, MTLPixelFormatR8Unorm);
   t[1] = kk_vti_plane(dev, pb, 1, MTLPixelFormatRG8Unorm);
   return t[0] && t[1];
}
static id<MTLRenderPipelineState> kk_vti_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *fragment, MTLPixelFormat fmt) {
   MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
   id<MTLFunction> vs = [lib newFunctionWithName:@"vti_vs"], fs = [lib newFunctionWithName:fragment];
   id<MTLRenderPipelineState> pso;
   d.vertexFunction = vs;
   d.fragmentFunction = fs;
   d.colorAttachments[0].pixelFormat = fmt;
   pso = (vs && fs) ? [dev newRenderPipelineStateWithDescriptor:d error:NULL] : nil;
   [d release]; [vs release]; [fs release];
   return pso;
}
/* One full-picture pass: t0 (and t1) through `pso` into dst. */
static void kk_vti_pass(id<MTLCommandBuffer> cb, id<MTLRenderPipelineState> pso, id<MTLTexture> t0, id<MTLTexture> t1,
                        id<MTLTexture> dst, int linear, int video) {
   struct { float lin, video; } args = { linear ? 1.0f : 0.0f, video ? 1.0f : 0.0f };
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   id<MTLRenderCommandEncoder> enc;
   rp.colorAttachments[0].texture = dst;
   rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   enc = [cb renderCommandEncoderWithDescriptor:rp];
   [enc setRenderPipelineState:pso];
   [enc setFragmentTexture:t0 atIndex:0];
   if (t1) [enc setFragmentTexture:t1 atIndex:1];
   [enc setFragmentBytes:&args length:sizeof args atIndex:0];
   [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   [enc endEncoding];
}
static void kk_vti_copy(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst) {
   id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
   if (src.width == dst.width && src.height == dst.height) {
      [blit copyFromTexture:src toTexture:dst];
   } else {   /* a drawable of another size than the swapchain (the app resized the layer): the part both have */
      NSUInteger w = src.width < dst.width ? src.width : dst.width, h = src.height < dst.height ? src.height : dst.height;
      [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                  toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
   }
   [blit endEncoding];
}
/* The game's picture into source buffer `i`. */
static void kk_vti_encode_in(id<MTLCommandBuffer> cb, struct kk_vti_session *s, id<MTLTexture> picture, int i) {
   if (s->planar) {
      kk_vti_pass(cb, s->p_y, picture, nil, s->src_t[i][0], s->linear, s->video);
      kk_vti_pass(cb, s->p_c, picture, nil, s->src_t[i][1], s->linear, s->video);
   } else if (s->blit_in) {
      kk_vti_copy(cb, picture, s->src_t[i][0]);
   } else {
      kk_vti_pass(cb, s->p_in, picture, nil, s->src_t[i][0], 0, 0);
   }
}
/* Picture `i` the processor made, into a drawable's texture (the drawable's format). */
static void kk_vti_encode_out(id<MTLCommandBuffer> cb, struct kk_vti_session *s, int i, id<MTLTexture> target) {
   if (s->planar) kk_vti_pass(cb, s->p_out, s->dst_t[i][0], s->dst_t[i][1], target, s->linear, s->video);
   else if (s->blit_out) kk_vti_copy(cb, s->dst_t[i][0], target);
   else kk_vti_pass(cb, s->p_out, s->dst_t[i][0], nil, target, 0, 0);
}

/* A session for pictures of w x h in the drawable's format, or NULL and why. Slow (the model loads): never on a game's thread. */
static struct kk_vti_session *kk_vti_open(id<MTLDevice> dev, unsigned w, unsigned h, unsigned long layer_fmt, int frames,
                                          char *why, size_t why_n) {
   struct kk_vti_session *s = NULL;
   int linear = 0, ok = 0, i;
   why[0] = 0;
   if (!kk_vti_layer_format(layer_fmt, &linear)) {
      snprintf(why, why_n, "the game's picture has Metal format %lu; only 8-bit BGRA and RGBA pictures are handled", layer_fmt);
      return NULL;
   }
#if KK_VTI_BUILT
   if (KK_VTI_AVAILABLE) {
      @autoreleasepool {
         VTLowLatencyFrameInterpolationConfiguration *config = nil;
         VTFrameProcessor *proc = nil;
         NSError *err = nil;
         NSArray<NSNumber *> *formats;
         unsigned offered[16], fourcc;
         int count = 0;
         id<MTLLibrary> lib = nil;
         struct timespec t0, t1;
         char four[8];
         MTLPixelFormat layer_format = (MTLPixelFormat)layer_fmt;
         do {
            if (![VTLowLatencyFrameInterpolationConfiguration isSupported]) {
               snprintf(why, why_n, "VideoToolbox says this device does not support low-latency frame interpolation");
               break;
            }
            config = [[VTLowLatencyFrameInterpolationConfiguration alloc] initWithFrameWidth:w frameHeight:h numberOfInterpolatedFrames:frames >= 3 ? 2 : 1];
            if (!config) {
               snprintf(why, why_n, "VideoToolbox takes no pictures of %ux%u for %d frame(s) between two (the size is refused)", w, h, frames);
               break;
            }
            formats = config.frameSupportedPixelFormats;
            for (NSNumber *f in formats)
               if (count < 16) offered[count++] = f.unsignedIntValue;
            fourcc = kk_vti_pick(offered, count);
            if (!fourcc) {
               char list[120] = "";
               for (i = 0; i < count; i++) snprintf(list + strlen(list), sizeof list - strlen(list), "%s'%s'", i ? ", " : "", kk_vti_fourcc(offered[i], four));
               snprintf(why, why_n, "VideoToolbox takes only the pixel formats %s here; BGRA, 420f and 420v are handled", count ? list : "(none)");
               break;
            }
            proc = [[VTFrameProcessor alloc] init];
            clock_gettime(CLOCK_MONOTONIC, &t0);
            if (!proc || ![proc startSessionWithConfiguration:config error:&err]) {
               snprintf(why, why_n, "the VideoToolbox session for %ux%u did not start: %s", w, h, err ? err.localizedDescription.UTF8String : "no reason given");
               break;
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            s = calloc(1, sizeof *s);
            if (!s) break;
            s->w = w; s->h = h; s->fourcc = fourcc; s->layer_fmt = layer_fmt; s->linear = linear; s->frames = frames >= 3 ? 3 : 1;
            s->planar = fourcc != KK_VTI_BGRA;
            s->video = fourcc == KK_VTI_420V;
            s->proc = [proc retain]; s->config = [config retain];
            s->g_last = -1;
            atomic_store_explicit(&s->refs, 1, memory_order_relaxed);
            ok = 1;
            for (i = 0; i < KK_VTI_RING && ok; i++) {
               s->src[i] = kk_vti_buffer(config.sourcePixelBufferAttributes, fourcc, w, h);
               ok = kk_vti_planes(dev, s->src[i], s->planar, linear, s->src_t[i]);
            }
            for (i = 0; i < s->frames && ok; i++) {
               s->dst[i] = kk_vti_buffer(config.destinationPixelBufferAttributes, fourcc, w, h);
               ok = kk_vti_planes(dev, s->dst[i], s->planar, linear, s->dst_t[i]);
            }
            if (!ok) { snprintf(why, why_n, "no pixel buffers of %ux%u '%s' that Metal can draw into", w, h, kk_vti_fourcc(fourcc, four)); break; }
            /* BGRA with a BGRA drawable: the buffer's texture has the drawable's own format and the picture is copied as it is */
            s->blit_in = s->blit_out = !s->planar && s->src_t[0][0].pixelFormat == layer_format;
            if (s->planar || !s->blit_in) {
               lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kk_vti_msl] options:nil error:&err];
               if (lib && s->planar) {
                  s->p_y = kk_vti_pipeline(dev, lib, @"vti_y", MTLPixelFormatR8Unorm);
                  s->p_c = kk_vti_pipeline(dev, lib, @"vti_c", MTLPixelFormatRG8Unorm);
                  s->p_out = kk_vti_pipeline(dev, lib, @"vti_rgb", layer_format);
                  ok = s->p_y && s->p_c && s->p_out;
               } else if (lib) {
                  s->p_in = kk_vti_pipeline(dev, lib, @"vti_copy", s->src_t[0][0].pixelFormat);
                  s->p_out = kk_vti_pipeline(dev, lib, @"vti_copy", layer_format);
                  ok = s->p_in && s->p_out;
               } else ok = 0;
               [lib release];
               if (!ok) { snprintf(why, why_n, "the conversion passes did not compile: %s", err ? err.localizedDescription.UTF8String : "no pipeline"); break; }
            }
            KK_VTI_LOG("session ready: %ux%u, up to %d picture(s) between two frames, pixel format '%s'%s, the model loaded in %.0f ms\n",
                       w, h, s->frames, kk_vti_fourcc(fourcc, four),
                       s->planar ? " (the picture is converted to it and back)" : s->blit_in ? "" : " (the picture is copied through a pass)",
                       (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
         } while (0);
         [proc release]; [config release];
      }
   } else
#endif
   snprintf(why, why_n, "VideoToolbox frame interpolation needs iOS 26 on a device");
   (void)dev; (void)w; (void)h; (void)frames; (void)i;
   if (s && !ok) { kk_vti_close(s); s = NULL; }
   if (!s && !why[0]) snprintf(why, why_n, "out of memory");
   return s;
}
/* The game's thread: a session for this size is wanted and none is there or being made. */
static void kk_vti_kick(id<MTLDevice> dev, unsigned w, unsigned h, unsigned long fmt) {
   int expect = atomic_load_explicit(&g_kk_vti.state, memory_order_relaxed), frames = kk_vti_want();
   if (expect == 1) return;
   if (expect != 0 && atomic_load_explicit(&g_kk_vti.w, memory_order_relaxed) == w && atomic_load_explicit(&g_kk_vti.h, memory_order_relaxed) == h &&
       atomic_load_explicit(&g_kk_vti.fmt, memory_order_relaxed) == fmt)
      return;   /* ready, or not possible, for this very size */
   if (atomic_load_explicit(&g_kk_vti.attempts, memory_order_relaxed) >= 6) return;   /* a game that keeps changing its size */
   if (!atomic_compare_exchange_strong(&g_kk_vti.state, &expect, 1)) return;
   atomic_fetch_add_explicit(&g_kk_vti.attempts, 1, memory_order_relaxed);
   atomic_store_explicit(&g_kk_vti.w, w, memory_order_relaxed);
   atomic_store_explicit(&g_kk_vti.h, h, memory_order_relaxed);
   atomic_store_explicit(&g_kk_vti.fmt, fmt, memory_order_relaxed);
   [dev retain];
   dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      char why[220];
      struct kk_vti_session *s = kk_vti_open(dev, w, h, fmt, frames, why, sizeof why), *old = NULL;
      [dev release];
      if (!kk_vti_lock()) { kk_vti_release(s); atomic_store_explicit(&g_kk_vti.state, -1, memory_order_relaxed); return; }
      if (s && atomic_load_explicit(&g_kk_vti.live, memory_order_relaxed) == 0) {   /* switched off while the model loaded */
         atomic_store_explicit(&g_kk_vti.state, 0, memory_order_relaxed);
         pthread_mutex_unlock(&g_kk_vti_mu);
         kk_vti_release(s);
         return;
      }
      old = g_kk_vti.s;
      g_kk_vti.s = s;
      if (!s) {
         snprintf(g_kk_vti.why, sizeof g_kk_vti.why, "%s", why);
         KK_VTI_LOG("no extra pictures: %s\n", why);
      }
      atomic_store_explicit(&g_kk_vti.state, s ? 2 : -1, memory_order_relaxed);
      pthread_mutex_unlock(&g_kk_vti_mu);
      kk_vti_release(old);
   });
}

/* The worker: the pictures between frame `prev` and frame `src` of the ring. Returns how many (0: none). */
static int kk_vti_run(struct kk_vti_session *s, int prev, long long prev_us, int src, long long us, int n) {
   int made = 0;
#if KK_VTI_BUILT
   if (KK_VTI_AVAILABLE) {
      static const double phase1[1] = { 0.5 }, phase3[3] = { 0.25, 0.5, 0.75 };
      const double *phase = n >= 3 ? phase3 : phase1;
      NSMutableArray<NSNumber *> *phases = [NSMutableArray array];
      NSMutableArray<VTFrameProcessorFrame *> *dests = [NSMutableArray array];
      VTFrameProcessorFrame *sf, *pf;
      VTLowLatencyFrameInterpolationParameters *params = nil;
      NSError *err = nil;
      struct timespec t0, t1;
      int i, ok;
      n = n >= 3 ? 3 : 1;
      if (us <= prev_us + n) us = prev_us + n + 1;   /* times that go forwards, with room for the pictures between */
      sf = [[[VTFrameProcessorFrame alloc] initWithBuffer:s->src[src] presentationTimeStamp:CMTimeMake(us, 1000000)] autorelease];
      pf = [[[VTFrameProcessorFrame alloc] initWithBuffer:s->src[prev] presentationTimeStamp:CMTimeMake(prev_us, 1000000)] autorelease];
      for (i = 0; i < n; i++) {
         long long at = prev_us + (long long)((double)(us - prev_us) * phase[i]);
         VTFrameProcessorFrame *df = [[[VTFrameProcessorFrame alloc] initWithBuffer:s->dst[i] presentationTimeStamp:CMTimeMake(at, 1000000)] autorelease];
         if (df) { [dests addObject:df]; [phases addObject:@((float)phase[i])]; }
      }
      if (sf && pf && (int)dests.count == n)
         params = [[[VTLowLatencyFrameInterpolationParameters alloc] initWithSourceFrame:sf previousFrame:pf interpolationPhase:phases
                                                                      destinationFrames:dests] autorelease];
      clock_gettime(CLOCK_MONOTONIC, &t0);
      ok = params && [(VTFrameProcessor *)s->proc processWithParameters:params error:&err];
      clock_gettime(CLOCK_MONOTONIC, &t1);
      if (!ok) {
         unsigned long long e = atomic_fetch_add_explicit(&g_kk_vti.errors, 1, memory_order_relaxed) + 1;
         s->errors++;
         if (e <= 3 || (e % 256) == 0)
            KK_VTI_LOG("VideoToolbox made no picture (%s; %llu so far)\n",
                       err ? err.localizedDescription.UTF8String : params ? "no reason given" : "the frames were not accepted", e);
         return 0;
      }
      s->errors = 0;
      atomic_fetch_add_explicit(&g_kk_vti.pairs, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&g_kk_vti.vt_us, (unsigned long long)kk_vti_us_between(t0, t1), memory_order_relaxed);
      made = n;
   }
#endif
   (void)s; (void)prev; (void)prev_us; (void)src; (void)us;
   return made;
}
/* The worker, once a second: the numbers the menu shows, and a line in the log every ten seconds. */
static void kk_vti_report(uint64_t now_abs, int generated) {
   double secs;
   g_kk_vti.stat_frames++;
   g_kk_vti.stat_generated += (unsigned long long)generated;
   if (!g_kk_vti.stat_abs) { g_kk_vti.stat_abs = now_abs; g_kk_vti.stat_frames = 0; g_kk_vti.stat_generated = 0; return; }
   secs = (double)kk_vti_abs_ns(now_abs - g_kk_vti.stat_abs) / 1e9;
   if (secs < 1.0) return;
   {
      static unsigned long long last_pairs, last_vt, last_wait, last_waits;
      static unsigned lines;
      unsigned long long pairs = atomic_load_explicit(&g_kk_vti.pairs, memory_order_relaxed), vt = atomic_load_explicit(&g_kk_vti.vt_us, memory_order_relaxed),
                         wait = atomic_load_explicit(&g_kk_vti.wait_us, memory_order_relaxed), dp = pairs - last_pairs,
                         waits = atomic_load_explicit(&g_kk_vti.waits, memory_order_relaxed), dw = waits - last_waits;
      g_kk_vti.game_fps = g_kk_vti.stat_frames / secs;
      g_kk_vti.generated_fps = g_kk_vti.stat_generated / secs;
      g_kk_vti.pair_ms = dp ? (double)(vt - last_vt) / 1000.0 / (double)dp : 0.0;
      if ((lines++ % 10) == 0)
         KK_VTI_LOG("%.1f s: game %.1f fps, pictures %.1f/s, VideoToolbox %.1f ms a pair, %.1f ms from a present to its frame done on the GPU, "
                    "screen %d Hz | so far: %llu pictures, skipped: screen cannot show them %llu, worker busy %llu, no drawable %llu, errors %llu\n",
                    secs, g_kk_vti.game_fps, g_kk_vti.generated_fps, g_kk_vti.pair_ms, dw ? (double)(wait - last_wait) / 1000.0 / (double)dw : 0.0,
                    atomic_load_explicit(&g_kk_vti.hz, memory_order_relaxed),
                    atomic_load_explicit(&g_kk_vti.generated, memory_order_relaxed), atomic_load_explicit(&g_kk_vti.skip_rate, memory_order_relaxed),
                    atomic_load_explicit(&g_kk_vti.skip_busy, memory_order_relaxed), atomic_load_explicit(&g_kk_vti.no_drawable, memory_order_relaxed),
                    atomic_load_explicit(&g_kk_vti.errors, memory_order_relaxed));
      last_pairs = pairs; last_vt = vt; last_wait = wait; last_waits = waits;
   }
   g_kk_vti.stat_abs = now_abs; g_kk_vti.stat_frames = 0; g_kk_vti.stat_generated = 0;
}
/* MADEIRA_KK_VTI_SELFTEST=1 (BCD's host check only): after each picture the worker reads back the middle row of the two
 * source frames and of the drawable it drew, finds a bright bar in each and logs where, so the check can tell that the
 * picture lies between its two frames and that its colours survived the conversions. Nothing of it runs without the
 * variable. */
static int kk_vti_selftest(void) {
   static int on = -1;
   if (on < 0) { const char *e = getenv("MADEIRA_KK_VTI_SELFTEST"); on = e && e[0] == '1'; }
   return on;
}
/* The centre of the bright run in one row of 8-bit samples `step` bytes apart, or -1; *hi: the brightest sample inside
 * the run, *lo: the brightest one more than 8 samples away from it (the background, without the bar's soft edges). */
static double kk_vti_row_bar(const uint8_t *row, unsigned w, unsigned step, unsigned *hi, unsigned *lo) {
   unsigned x, n = 0, first = 0, last = 0;
   double sum = 0;
   *hi = 0; *lo = 0;
   for (x = 0; x < w; x++) {
      unsigned v = row[(size_t)x * step];
      if (v > 128) { if (!n) first = x; last = x; n++; sum += x; if (v > *hi) *hi = v; }
   }
   for (x = 0; x < w; x++) {
      unsigned v = row[(size_t)x * step];
      if (n && x + 8 >= first && x <= last + 8) continue;
      if (v > *lo) *lo = v;
   }
   return n ? sum / n : -1.0;
}
static double kk_vti_buffer_bar(CVPixelBufferRef pb) {
   unsigned hi, lo;
   double c = -1;
   if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return -1;
   if (CVPixelBufferIsPlanar(pb)) {
      size_t h = CVPixelBufferGetHeightOfPlane(pb, 0), bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
      const uint8_t *base = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
      if (base) c = kk_vti_row_bar(base + (h / 2) * bpr, (unsigned)CVPixelBufferGetWidthOfPlane(pb, 0), 1, &hi, &lo);
   } else {
      size_t h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb);
      const uint8_t *base = CVPixelBufferGetBaseAddress(pb);
      if (base) c = kk_vti_row_bar(base + (h / 2) * bpr + 1, (unsigned)CVPixelBufferGetWidth(pb), 4, &hi, &lo);   /* G */
   }
   CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
   return c;
}
static void kk_vti_selftest_drawn(id<MTLCommandQueue> queue, id<MTLTexture> target, struct kk_vti_session *s, int prev, int src, int i, int n) {
   @autoreleasepool {
      unsigned w = (unsigned)target.width, h = (unsigned)target.height, hi, lo;
      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat width:w height:1 mipmapped:NO];
      td.storageMode = MTLStorageModeShared;
      id<MTLTexture> row = [[queue.device newTextureWithDescriptor:td] autorelease];
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      uint8_t *px = malloc((size_t)w * 4);
      double c;
      [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, h / 2, 0) sourceSize:MTLSizeMake(w, 1, 1)
               toTexture:row destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      [row getBytes:px bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, 1) mipmapLevel:0];
      c = kk_vti_row_bar(px + 1, w, 4, &hi, &lo);
      free(px);
      KK_VTI_LOG("selftest: picture %d/%d bar at %.1f between %.1f and %.1f, bar %u, background %u\n",
                 i + 1, n, c, kk_vti_buffer_bar(s->src[prev]), kk_vti_buffer_bar(s->src[src]), hi, lo);
   }
}

/* MADEIRA_KK_VTI_SELFTEST=1 with Lossless Scaling: the middle row of a drawable a frame the passes made was drawn into, its
 * bright bar and the game's frame it goes before (BCD's host check knows where that frame's bar is). */
static void kk_vti_selftest_lsfg(id<MTLCommandQueue> queue, id<MTLTexture> target, int i, int n, uint64_t frame) {
   @autoreleasepool {
      unsigned w = (unsigned)target.width, h = (unsigned)target.height, hi, lo, x, wide = 0;
      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat width:w height:1 mipmapped:NO];
      td.storageMode = MTLStorageModeShared;
      id<MTLTexture> row = [[queue.device newTextureWithDescriptor:td] autorelease];
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      uint8_t *px = malloc((size_t)w * 4);
      double c;
      [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, h / 2, 0) sourceSize:MTLSizeMake(w, 1, 1)
               toTexture:row destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      [row getBytes:px bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, 1) mipmapLevel:0];
      c = kk_vti_row_bar(px + 1, w, 4, &hi, &lo);
      for (x = 0; x < w; x++) wide += px[(size_t)x * 4 + 1] > 128;   /* a blend of two frames shows two bars, motion one */
      free(px);
      KK_VTI_LOG("selftest: lsfg picture %d/%d before frame %llu bar at %.1f, %u wide, bar %u, background %u\n", i + 1, n,
                 (unsigned long long)frame, c, wide, hi, lo);
   }
}

/* ---- stand-ins: while the key is set, the game draws into these, never into the layer's own drawables ----
 *
 * A layer has at most three drawables, and one of them is on the screen. A worker that takes another drawable for a
 * picture while the game holds one and has handed over the next one has to wait for one that is not coming: on the
 * owner's iPhone (build 703) X-Plane 12 fell from 60 to 3.6 FPS with the pictures on, its frames waiting in
 * nextDrawable. So with the key the game never takes a drawable: KosmicKrisp's swapchain image is copied into one of
 * three textures of this module's own (a stand-in, which answers `texture` like a drawable), and only the worker takes
 * the layer's drawables, one at a time, for each picture and for the game's own frame, which is copied as it is. */
@interface KKVTIStandIn : NSObject {
@public
   id<MTLTexture> _texture;
   CAMetalLayer *_layer;         /* retained */
   void *_ring;                  /* the ring it belongs to (a KKVTIRing, retained) */
   int _slot;
   _Atomic int _state;           /* 0 free, 1 with the game, 2 with the worker */
}
- (id<MTLTexture>)texture;
@end
@implementation KKVTIStandIn
- (id<MTLTexture>)texture { return _texture; }
- (void)dealloc {
   [_texture release];
   [_layer release];
   [(id)_ring release];
   [super dealloc];
}
@end

/* Three stand-ins for one layer, one size and one format, and the residency set that keeps them resident on the device's
 * Metal 4 queue. */
@interface KKVTIRing : NSObject {
@public
   void *_layer;                 /* compared, never dereferenced */
   unsigned _w, _h;
   unsigned long _fmt;
   KKVTIStandIn *_slots[3];
   id _set;                      /* id<MTLResidencySet> */
   pthread_mutex_t _mu;
   pthread_cond_t _cv;
}
@end
@implementation KKVTIRing
- (instancetype)init {
   if ((self = [super init])) { pthread_mutex_init(&_mu, NULL); pthread_cond_init(&_cv, NULL); }
   return self;
}
- (void)dealloc {
   [_set release];
   pthread_cond_destroy(&_cv);
   pthread_mutex_destroy(&_mu);
   [super dealloc];
}
@end

static pthread_mutex_t g_kk_vti_ring_mu = PTHREAD_MUTEX_INITIALIZER;
static KKVTIRing *g_kk_vti_ring;   /* the ring of the followed layer (under g_kk_vti_ring_mu) */

static void kk_vti_slot_free(KKVTIStandIn *st) {
   KKVTIRing *ring = (KKVTIRing *)st->_ring;
   pthread_mutex_lock(&ring->_mu);
   atomic_store_explicit(&st->_state, 0, memory_order_release);
   pthread_cond_broadcast(&ring->_cv);
   pthread_mutex_unlock(&ring->_mu);
}

/* A ring for this layer at this size and format, made on the game's thread (three textures, a residency set added to
 * the Metal 4 queue). NULL when it cannot be made; the reason is logged once. */
static KKVTIRing *kk_vti_ring_make(id q4, CAMetalLayer *layer, unsigned w, unsigned h, unsigned long fmt) {
   id<MTLDevice> dev = layer.device;
   KKVTIRing *ring;
   int i;
   if (!dev) return nil;
   ring = [[KKVTIRing alloc] init];
   ring->_layer = (void *)layer; ring->_w = w; ring->_h = h; ring->_fmt = fmt;
   for (i = 0; i < 3; i++) {
      MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)fmt width:w height:h mipmapped:NO];
      KKVTIStandIn *st;
      d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
      d.storageMode = MTLStorageModePrivate;
      st = [[KKVTIStandIn alloc] init];
      st->_texture = [dev newTextureWithDescriptor:d];
      st->_layer = [layer retain];
      st->_ring = [ring retain];
      st->_slot = i;
      atomic_store_explicit(&st->_state, 0, memory_order_relaxed);
      ring->_slots[i] = st;   /* the ring keeps no reference: each stand-in keeps the ring */
      if (!st->_texture) { KK_VTI_LOG("no texture of %ux%u for a stand-in: the game draws into the layer's drawables\n", w, h); goto fail; }
   }
   if (q4) {
      /* Metal 4 makes nothing resident on its own: the device's queue writes the stand-ins, so they go into a residency set
       * on it (the layer's drawables have the layer's own set, which KosmicKrisp adds) */
      SEL add = @selector(addResidencySet:);
      if (![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)] || ![q4 respondsToSelector:add]) {
         KK_VTI_LOG("no residency sets here: the game draws into the layer's drawables\n");
         goto fail;
      }
      MTLResidencySetDescriptor *rd = [[[MTLResidencySetDescriptor alloc] init] autorelease];
      NSError *err = nil;
      id<MTLResidencySet> set;
      rd.initialCapacity = 3;
      rd.label = @"madeira kk-vt-interp stand-ins";
      set = [dev newResidencySetWithDescriptor:rd error:&err];
      if (!set) { KK_VTI_LOG("no residency set for the stand-ins (%s)\n", err ? err.localizedDescription.UTF8String : "no reason given"); goto fail; }
      for (i = 0; i < 3; i++) [set addAllocation:ring->_slots[i]->_texture];
      [set commit];
      [set requestResidency];
      ((void (*)(id, SEL, id))objc_msgSend)(q4, add, set);
      ring->_set = set;
   }
   KK_VTI_LOG("stand-ins for layer %p: three %ux%u textures (Metal format %lu); the worker takes the layer's drawables\n", (void *)layer, w, h, fmt);
   return ring;   /* one reference, the caller's */
fail:
   for (i = 0; i < 3; i++) [ring->_slots[i] release];
   [ring release];
   return nil;
}

bool
wsi_metal_vti_is_stand_in(void *drawable)
{
   return drawable && [(id)drawable isKindOfClass:[KKVTIStandIn class]];
}

void *
wsi_metal_vti_acquire(void *mtl4_queue, const void *metal_layer, unsigned width, unsigned height, int *status)
{
   *status = 0;
   if (!wsi_metal_vti_wanted() || !metal_layer || width < 640 || height < 360) return NULL;
   @autoreleasepool {
      CAMetalLayer *layer = (CAMetalLayer *)metal_layer;
      unsigned long fmt = (unsigned long)layer.pixelFormat;
      void *followed = atomic_load_explicit(&g_kk_vti.layer, memory_order_relaxed);
      uint64_t now = mach_absolute_time();
      KKVTIRing *ring;
      KKVTIStandIn *st = nil;
      struct timespec until;
      int linear, i;
      if (layer.framebufferOnly || !kk_vti_layer_format(fmt, &linear)) return NULL;   /* a swapchain made before the key, or a format the passes do not take */
      if (followed != (void *)layer) {
         /* one layer is followed: the first with a picture of 640x360 or more, until it has not presented for two seconds */
         uint64_t seen = atomic_load_explicit(&g_kk_vti.layer_abs, memory_order_relaxed);
         if (followed && kk_vti_abs_ns(now - seen) < 2000000000ull) return NULL;
         atomic_store_explicit(&g_kk_vti.layer, (void *)layer, memory_order_relaxed);
         g_kk_vti.last_abs = 0;
         KK_VTI_LOG("follows layer %p (%ux%u, Metal format %lu)\n", (void *)layer, width, height, fmt);
      }
      atomic_store_explicit(&g_kk_vti.layer_abs, now, memory_order_relaxed);
      pthread_mutex_lock(&g_kk_vti_ring_mu);
      ring = g_kk_vti_ring;
      if (!ring || ring->_layer != (void *)layer || ring->_w != width || ring->_h != height || ring->_fmt != fmt) {
         static int refused;
         KKVTIRing *made = refused >= 3 ? nil : kk_vti_ring_make((id)mtl4_queue, layer, width, height, fmt);
         if (!made) {
            refused++;
            pthread_mutex_unlock(&g_kk_vti_ring_mu);
            return NULL;
         }
         if (ring) {   /* the old ring's stand-ins still with the worker keep it; the ring itself goes with its last one */
            for (i = 0; i < 3; i++) [ring->_slots[i] release];
            [ring release];
         }
         g_kk_vti_ring = ring = made;
      }
      [ring retain];
      pthread_mutex_unlock(&g_kk_vti_ring_mu);
      /* a free stand-in, waiting at most a second for the worker to give one back (as nextDrawable waits for a drawable) */
      clock_gettime(CLOCK_REALTIME, &until);
      until.tv_sec += 1;
      pthread_mutex_lock(&ring->_mu);
      for (;;) {
         for (i = 0; i < 3 && !st; i++) {
            int expect = 0;
            if (atomic_compare_exchange_strong(&ring->_slots[i]->_state, &expect, 1)) st = ring->_slots[i];
         }
         if (st || pthread_cond_timedwait(&ring->_cv, &ring->_mu, &until) == ETIMEDOUT) break;
      }
      pthread_mutex_unlock(&ring->_mu);
      if (!st) {
         static unsigned waits;
         if (++waits <= 4 || (waits % 64) == 0)
            KK_VTI_LOG("every stand-in is still with the worker after a second (#%u)\n", waits);
         *status = -1;
         [ring release];
         return NULL;
      }
      [st retain];
      [ring release];
      *status = 1;
      return st;
   }
}

void
wsi_metal_vti_unpresented(void *drawable)
{
   if (!wsi_metal_vti_is_stand_in(drawable)) return;
   KKVTIStandIn *st = (KKVTIStandIn *)drawable;
   if (atomic_load_explicit(&st->_state, memory_order_acquire) == 1) kk_vti_slot_free(st);   /* given back without a present */
}

/* The app's ring of frames made (BCD's BCDFrameRing.c, bcd_frame_made_push_n): the in-game HUD writes them after the game's rate
 * ("15+15"), apart from its frame times. Looked up in the process once (the app exports it; the driver does not link the app); not
 * there (a host check, another app), nothing happens. */
static void kk_vti_made(unsigned n) {
   static void (*push)(uint32_t);
   static dispatch_once_t once;
   dispatch_once(&once, ^{ push = (void (*)(uint32_t))dlsym(RTLD_DEFAULT, "bcd_frame_made_push_n"); });
   if (n && push) push(n);
}

/* madeira-bcd: opt-in native Metal Post-FX (MADEIRA_POSTFX=1). Looked up once in the app's process via dlsym
 * (same contract as bcd_frame_made_push_n); inert unless MADEIRA_POSTFX=1. */
static _Atomic int g_kk_postfx_want = -1;
static id<MTLTexture> g_kk_postfx_tmp;   /* worker-only scratch texture when LSFG or VTI converts before Post-FX */

static bool kk_postfx_wanted(void) {
   int w = atomic_load_explicit(&g_kk_postfx_want, memory_order_relaxed);
   if (w < 0) {
      const char *e = getenv("MADEIRA_POSTFX");
      w = (e && e[0] == '1' && !e[1]) ? 1 : 0;
      atomic_store_explicit(&g_kk_postfx_want, w, memory_order_relaxed);
   }
   return w != 0;
}

static int kk_postfx_active(void) {
   static int (*fn)(void);
   static dispatch_once_t once;
   if (!kk_postfx_wanted()) return 0;
   dispatch_once(&once, ^{ fn = (int (*)(void))dlsym(RTLD_DEFAULT, "bcd_postfx_is_active"); });
   return fn ? fn() : 0;
}

static int kk_postfx_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst) {
   static int (*fn)(void *, void *, void *, int);
   static dispatch_once_t once;
   if (!kk_postfx_active()) return 0;
   dispatch_once(&once, ^{ fn = (int (*)(void *, void *, void *, int))dlsym(RTLD_DEFAULT, "bcd_postfx_encode"); });
   return fn ? fn((void *)cb, (void *)src, (void *)dst, 0) : 0;
}

static id<MTLTexture> kk_postfx_tmp(id<MTLDevice> dev, id<MTLTexture> like) {
   if (!dev || !like || !like.width || !like.height) return nil;
   if (g_kk_postfx_tmp
       && g_kk_postfx_tmp.device == dev
       && g_kk_postfx_tmp.width == like.width
       && g_kk_postfx_tmp.height == like.height
       && g_kk_postfx_tmp.pixelFormat == like.pixelFormat)
      return g_kk_postfx_tmp;
   [g_kk_postfx_tmp release];
   g_kk_postfx_tmp = nil;
   MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat
                                                                                width:like.width
                                                                               height:like.height
                                                                            mipmapped:NO];
   d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   d.storageMode = MTLStorageModePrivate;
   g_kk_postfx_tmp = [dev newTextureWithDescriptor:d];
   return g_kk_postfx_tmp;
}

/* ---- the hand-over: frames reach the worker once their picture is on the GPU, in the order of their presents ----
 * A frame with a copy into a source buffer is ready when that copy completed (its completion handler); one without
 * (no session yet, or the menu's switch is off) is ready at once, as its present waits for the device's queue on the
 * GPU, and still goes after the frames before it. */
@interface KKVTIJob : NSObject {
@public
   void (^_run)(void);
   uint64_t _abs;                /* when the game presented it */
   _Atomic int _ready;
}
@end
@implementation KKVTIJob
- (void)dealloc {
   [_run release];
   [super dealloc];
}
@end
static pthread_mutex_t g_kk_vti_jobs_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray *g_kk_vti_jobs;   /* the frames handed over and not yet with the worker, oldest first (under g_kk_vti_jobs_mu) */
static id<MTLCommandBuffer> g_kk_vti_last_out;   /* the worker: the command buffer of the last picture */

/* On the worker: every frame at the head that is ready, oldest first. */
static void kk_vti_drain(void) {
   for (;;) {
      KKVTIJob *j = nil;
      int behind = 0;
      NSUInteger i;
      pthread_mutex_lock(&g_kk_vti_jobs_mu);
      if (g_kk_vti_jobs.count && atomic_load_explicit(&((KKVTIJob *)g_kk_vti_jobs[0])->_ready, memory_order_acquire)) {
         j = [g_kk_vti_jobs[0] retain];
         [g_kk_vti_jobs removeObjectAtIndex:0];
         for (i = 0; i < g_kk_vti_jobs.count && atomic_load_explicit(&((KKVTIJob *)g_kk_vti_jobs[i])->_ready, memory_order_acquire); i++)
            behind++;
      }
      pthread_mutex_unlock(&g_kk_vti_jobs_mu);
      if (!j) return;
      g_kk_vti.backlog = behind;
      j->_run();
      [j release];
   }
}
/* A frame is ready for the worker (any thread). gpu: it waited for its copy, which says how far behind the GPU is. */
static void kk_vti_ready(KKVTIJob *j, int gpu) {
   if (gpu) {
      atomic_fetch_add_explicit(&g_kk_vti.wait_us, kk_vti_abs_ns(mach_absolute_time() - j->_abs) / 1000, memory_order_relaxed);
      atomic_fetch_add_explicit(&g_kk_vti.waits, 1, memory_order_relaxed);
   }
   atomic_store_explicit(&j->_ready, 1, memory_order_release);
   dispatch_async(kk_vti_worker(), ^{ kk_vti_drain(); });
}

/* The worker: one frame of the game in stand-in `st`. s (may be NULL), copy, prev..us: what the game's thread prepared for the
 * pictures; wait_value: the event value after which the stand-in holds the game's picture (0: none to wait for). The game's
 * frame is always presented here, last, from a drawable of its own, and the stand-in given back. */
static void kk_vti_job(id<MTLCommandQueue> queue, KKVTIStandIn *st, id<MTLSharedEvent> event, uint64_t wait_value,
                       struct kk_vti_session *s, id<MTLCommandBuffer> copy, int has_prev, int prev, long long prev_us, int src,
                       long long us, double dt, void (*handler)(void *, uint64_t), void *info, uint64_t present_id, int lsfg) {
   @autoreleasepool {
      CAMetalLayer *layer = st->_layer;
      int n = 0, made = 0, shown = 0, i;
      if (s && copy && has_prev) {
         int backlog = g_kk_vti.backlog;
         n = kk_vti_count(s->frames, dt, atomic_load_explicit(&g_kk_vti.hz, memory_order_relaxed), backlog);
         if (!n) atomic_fetch_add_explicit(backlog > 0 ? &g_kk_vti.skip_busy : &g_kk_vti.skip_rate, 1, memory_order_relaxed);
      }
      if (n) {
         [copy waitUntilCompleted];   /* done already: the frame came to the worker from its completion handler */
         if (g_kk_vti_last_out) [g_kk_vti_last_out waitUntilCompleted];   /* the processor writes the buffers the last pictures were read from */
         if (copy.status == MTLCommandBufferStatusError) {
            atomic_store_explicit(&s->reset, 1, memory_order_relaxed);
         } else {
            made = kk_vti_run(s, prev, prev_us, src, us, n);
            if (!made && s->errors >= 3 && atomic_load_explicit(&g_kk_vti.state, memory_order_relaxed) == 2) {
               if (kk_vti_lock()) {
                  snprintf(g_kk_vti.why, sizeof g_kk_vti.why, "VideoToolbox failed three times in a row");
                  pthread_mutex_unlock(&g_kk_vti_mu);
               }
               KK_VTI_LOG("three errors in a row: no more extra pictures in this session\n");
               atomic_store_explicit(&g_kk_vti.attempts, 1000, memory_order_relaxed);
               kk_vti_drop(-1);
            }
         }
      }
      {
         double now = CACurrentMediaTime(), base = now < g_kk_vti.next_free ? g_kk_vti.next_free : now, due;
         id<CAMetalDrawable> d;
         id<MTLCommandBuffer> g, reads = nil;
         __unsafe_unretained id<MTLTexture> lsfg_out[3] = { nil, nil, nil };
         unsigned pw = s ? s->w : (unsigned)st->_texture.width, ph = s ? s->h : (unsigned)st->_texture.height;
         if (lsfg)   /* Lossless Scaling's frames instead of VideoToolbox's pictures (reads: the passes' command buffer) */
            made = (int)wsi_metal_lsfg_run(queue, st->_texture, layer.pixelFormat, dt, atomic_load_explicit(&g_kk_vti.hz, memory_order_relaxed),
                                           g_kk_vti.backlog, lsfg_out, &reads);
         /* the pictures, each from a drawable and a command buffer of its own; nothing else takes the layer's drawables */
         for (i = 0; i < made; i++) {
            double at = base + kk_vti_offset(i + 1, made, dt);
            d = [layer nextDrawable];
            if (!d) { atomic_fetch_add_explicit(&g_kk_vti.no_drawable, 1, memory_order_relaxed); break; }
            if (d.texture.width != pw || d.texture.height != ph)
               break;   /* the layer was resized: no pictures until the swapchain is (the unused drawable goes back with the pool) */
            g = [queue commandBuffer];
            if (!g) break;
            if (lsfg) {
               id<MTLTexture> pfx_t = kk_postfx_active() ? kk_postfx_tmp(queue.device, d.texture) : nil;
               if (pfx_t) {
                  wsi_metal_lsfg_show(g, lsfg_out[i], pfx_t);
                  if (!kk_postfx_encode(g, pfx_t, d.texture)) kk_vti_copy(g, pfx_t, d.texture);
               } else {
                  wsi_metal_lsfg_show(g, lsfg_out[i], d.texture);
               }
               if (kk_vti_selftest()) {
                  [g commit];
                  [g waitUntilCompleted];
                  kk_vti_selftest_lsfg(queue, d.texture, i, made, present_id);
                  g = [queue commandBuffer];
               }
            } else {
               id<MTLTexture> pfx_t = kk_postfx_active() ? kk_postfx_tmp(queue.device, d.texture) : nil;
               if (pfx_t) {
                  kk_vti_encode_out(g, s, i, pfx_t);
                  if (!kk_postfx_encode(g, pfx_t, d.texture)) kk_vti_copy(g, pfx_t, d.texture);
               } else {
                  kk_vti_encode_out(g, s, i, d.texture);
               }
               if (kk_vti_selftest()) {   /* read back before it is presented */
                  [g commit];
                  [g waitUntilCompleted];
                  kk_vti_selftest_drawn(queue, d.texture, s, prev, src, i, made);
                  g = [queue commandBuffer];
               }
            }
            if (at <= CACurrentMediaTime()) [g presentDrawable:d]; else [g presentDrawable:d atTime:at];
            [g commit];
            if (!lsfg) {
               [g_kk_vti_last_out release];
               g_kk_vti_last_out = [g retain];
            }
            shown++;
         }
         /* the game's own frame last, copied as it is; never before the frame the worker scheduled last */
         due = shown ? base + kk_vti_offset(made + 1, made, dt) : base;
         d = [layer nextDrawable];
         g = d ? [queue commandBuffer] : nil;
         if (g) {
            if (wait_value) [g encodeWaitForEvent:event value:wait_value];   /* reads of the stand-in after the game's copy into it */
            if (!kk_postfx_encode(g, st->_texture, d.texture)) kk_vti_copy(g, st->_texture, d.texture);
            if (handler) {
               [d addPresentedHandler:^(id<MTLDrawable> shown_drawable) { (void)shown_drawable; handler(info, present_id); }];
               handler = NULL;
            }
            if (due > CACurrentMediaTime()) [g presentDrawable:d atTime:due]; else [g presentDrawable:d];
            [st retain];
            [copy retain];
            [reads retain];
            [g addCompletedHandler:^(id<MTLCommandBuffer> done) {
               (void)done;
               if (copy) [copy waitUntilCompleted];   /* the pixel buffer's copy read the stand-in too */
               if (reads) [reads waitUntilCompleted];   /* and Lossless Scaling's passes */
               kk_vti_slot_free(st);
               [copy release];
               [reads release];
               [st release];
            }];
            [g commit];
         } else {
            atomic_fetch_add_explicit(&g_kk_vti.no_drawable, 1, memory_order_relaxed);
            if (copy) [copy waitUntilCompleted];
            if (reads) [reads waitUntilCompleted];
            kk_vti_slot_free(st);   /* the frame is lost; its stand-in goes back */
         }
         if (handler) handler(info, present_id);   /* no drawable for the frame: a present wait must not hang */
         g_kk_vti.next_free = due > CACurrentMediaTime() ? due : 0.0;
         atomic_fetch_add_explicit(&g_kk_vti.frames, 1, memory_order_relaxed);
         atomic_fetch_add_explicit(&g_kk_vti.generated, (unsigned long long)shown, memory_order_relaxed);
         kk_vti_made((unsigned)shown);   /* VideoToolbox's pictures or Lossless Scaling's frames, for the HUD's "+N" */
         if (!lsfg && kk_vti_want()) kk_vti_report(mach_absolute_time(), shown);   /* Lossless Scaling's passes report on their own */
         [reads release];
      }
      [st release];
      [copy release];
      kk_vti_release(s);
      atomic_fetch_sub_explicit(&g_kk_vti.outstanding, 1, memory_order_release);
   }
}

/* The module's queue and event for the device of these drawables (the first device seen; another gets none). */
static int kk_vti_gpu(id<MTLDevice> dev, id<MTLCommandQueue> *queue, id<MTLCommandQueue> *out, id<MTLSharedEvent> *event) {
   int ok;
   pthread_mutex_lock(&g_kk_vti_gpu.mu);
   if (!g_kk_vti_gpu.device && dev) {
      g_kk_vti_gpu.device = [dev retain];
      g_kk_vti_gpu.queue = [dev newCommandQueue];
      g_kk_vti_gpu.queue.label = @"madeira kk-vt-interp";
      g_kk_vti_gpu.out = [dev newCommandQueue];
      g_kk_vti_gpu.out.label = @"madeira kk-vt-interp out";
      g_kk_vti_gpu.event = [dev newSharedEvent];
   }
   ok = g_kk_vti_gpu.device == dev && g_kk_vti_gpu.queue && g_kk_vti_gpu.out && g_kk_vti_gpu.event;
   *queue = ok ? g_kk_vti_gpu.queue : nil;
   *out = ok ? g_kk_vti_gpu.out : nil;
   *event = ok ? g_kk_vti_gpu.event : nil;
   pthread_mutex_unlock(&g_kk_vti_gpu.mu);
   return ok;
}

bool
wsi_metal_vti_wanted(void)
{
   return kk_vti_want() != 0 || wsi_metal_lsfg_wanted() || kk_postfx_wanted();
}

void
wsi_metal_vti_present(void *mtl4_queue, void *drawable_ptr, void (*handler)(void *, uint64_t), void *info, uint64_t present_id)
{
   @autoreleasepool {
      KKVTIStandIn *st = (KKVTIStandIn *)drawable_ptr;
      id<MTLTexture> picture = st->_texture;
      id<MTLCommandQueue> queue = nil, out = nil;
      id<MTLSharedEvent> event = nil;
      struct kk_vti_session *s = NULL;
      id<MTLCommandBuffer> copy = nil;
      uint64_t now = mach_absolute_time(), wait_value = 0;
      unsigned w = (unsigned)picture.width, h = (unsigned)picture.height;
      unsigned long fmt = (unsigned long)picture.pixelFormat;
      int on, gen = 0, has_prev = 0, prev = -1, src = -1, stall = 0, expect = 1, lsfg = wsi_metal_lsfg_wanted();
      long long prev_us = 0, us = (long long)(kk_vti_abs_ns(now) / 1000);
      double dt;
      atomic_compare_exchange_strong(&st->_state, &expect, 2);
      if (!kk_vti_gpu(picture.device, &queue, &out, &event)) {   /* cannot happen with one device; give the frame back unshown */
         kk_vti_slot_free(st);
         if (handler) handler(info, present_id);
         return;
      }
      atomic_store_explicit(&g_kk_vti.layer_abs, now, memory_order_relaxed);
      on = !lsfg && kk_vti_on();   /* Lossless Scaling's frames, or VideoToolbox's pictures: one of them */
      if (on) kk_vti_kick(picture.device, w, h, fmt);
      if (lsfg) kk_vti_learn_hz();
      gen = on && atomic_load_explicit(&g_kk_vti.state, memory_order_relaxed) == 2;
      /* the game's frame time */
      dt = g_kk_vti.dt;
      if (g_kk_vti.last_abs) {
         double d = (double)kk_vti_abs_ns(now - g_kk_vti.last_abs) / 1e9;
         if (d < 1.0 / 240.0) d = 1.0 / 240.0;
         if (d > 0.25) { d = 0.25; stall = 1; }   /* a stall: the frame before is no neighbour of this one */
         dt = dt > 0 ? dt * 0.8 + d * 0.2 : d;
      } else stall = 1;
      g_kk_vti.last_abs = now;
      g_kk_vti.dt = dt;
      /* the device's queue has committed the copy of the game's image into the stand-in: an event after it orders every read */
      if (mtl4_queue && [(id)mtl4_queue respondsToSelector:@selector(signalEvent:value:)]) {
         wait_value = ++g_kk_vti_gpu.value;
         ((void (*)(id, SEL, id, uint64_t))objc_msgSend)((id)mtl4_queue, @selector(signalEvent:value:), event, wait_value);
      }
      if (gen && kk_vti_lock()) {
         s = g_kk_vti.s;
         /* a frame while KK_VTI_RING - 1 are with the worker would be written over a buffer one of them still reads (three
          * stand-ins keep it to three) */
         if (s && s->w == w && s->h == h && s->layer_fmt == fmt
             && atomic_load_explicit(&g_kk_vti.outstanding, memory_order_acquire) <= KK_VTI_RING - 2) {
            atomic_fetch_add_explicit(&s->refs, 1, memory_order_relaxed);
            src = (s->g_last + 1) % KK_VTI_RING;
            has_prev = s->g_valid && !stall && !atomic_exchange_explicit(&s->reset, 0, memory_order_relaxed);
            prev = s->g_last; prev_us = s->g_us;
            s->g_last = src; s->g_valid = 1; s->g_us = us;
         } else {
            if (s) s->g_valid = 0;
            s = NULL;
         }
         pthread_mutex_unlock(&g_kk_vti_mu);
      }
      if (s) {   /* the picture into its buffer, after the device's queue has written the stand-in */
         copy = [queue commandBuffer];
         if (copy) {
            [copy retain];
            if (wait_value) [copy encodeWaitForEvent:event value:wait_value];
            kk_vti_encode_in(copy, s, picture, src);
         } else has_prev = 0;
      } else if (lsfg) {   /* nothing to copy: the frame goes to the worker once the device's queue is past it */
         copy = [queue commandBuffer];
         if (copy) {
            [copy retain];
            if (wait_value) [copy encodeWaitForEvent:event value:wait_value];
         }
      }
      atomic_fetch_add_explicit(&g_kk_vti.outstanding, 1, memory_order_acq_rel);
      [st retain];
      [out retain];
      [event retain];
      {
         KKVTIJob *job = [[KKVTIJob alloc] init];
         job->_abs = now;
         job->_run = [^{
            kk_vti_job(out, st, event, wait_value, s, copy, has_prev, prev, prev_us, src, us, dt, handler, info, present_id, lsfg);
            [event release];
            [out release];
         } copy];
         pthread_mutex_lock(&g_kk_vti_jobs_mu);
         if (!g_kk_vti_jobs) g_kk_vti_jobs = [[NSMutableArray alloc] init];
         [g_kk_vti_jobs addObject:job];
         pthread_mutex_unlock(&g_kk_vti_jobs_mu);
         if (copy) {   /* the worker gets the frame once its copy is done on the GPU: it never sits waiting for it */
            [copy addCompletedHandler:^(id<MTLCommandBuffer> done) { (void)done; kk_vti_ready(job, 1); }];
            [copy commit];
         } else {
            kk_vti_ready(job, 0);
         }
         [job release];
      }
   }
}

/* The in-game menu's switch. on: 1, 0, or -1 for "as the game started". Returns what is in force (1 or 0). */
int madeira_kk_vti_set(int on) {
   int v = on > 0 ? 1 : on < 0 ? -1 : 0, was = atomic_exchange_explicit(&g_kk_vti.live, v, memory_order_relaxed);
   if (v != was && atomic_load_explicit(&g_kk_vti.want, memory_order_relaxed) > 0) {
      KK_VTI_LOG("live switch: %s\n", v ? "ON" : "OFF (the session is closed; switching on loads the model again)");
      if (!v) {
         atomic_store_explicit(&g_kk_vti.attempts, 0, memory_order_relaxed);
         if (atomic_load_explicit(&g_kk_vti.state, memory_order_relaxed) != 1) kk_vti_drop(0);
      }
   }
   return atomic_load_explicit(&g_kk_vti.want, memory_order_relaxed) > 0 && v != 0;
}
/* For the in-game menu: 0 = not asked for or switched off, 1 = the model is loading (or no frame of the game yet), 2 = ready
 * and waiting (no picture in the last second), 3 = making pictures, 4 = not possible (madeira_kk_vti_why says why). */
int madeira_kk_vti_status(int *width, int *height, double *game_fps, double *generated_fps, double *pair_ms) {
   int state = atomic_load_explicit(&g_kk_vti.state, memory_order_relaxed);
   if (width) *width = (int)atomic_load_explicit(&g_kk_vti.w, memory_order_relaxed);
   if (height) *height = (int)atomic_load_explicit(&g_kk_vti.h, memory_order_relaxed);
   if (game_fps) *game_fps = g_kk_vti.game_fps;
   if (generated_fps) *generated_fps = g_kk_vti.generated_fps;
   if (pair_ms) *pair_ms = g_kk_vti.pair_ms;
   if (atomic_load_explicit(&g_kk_vti.want, memory_order_relaxed) <= 0 || atomic_load_explicit(&g_kk_vti.live, memory_order_relaxed) == 0) return 0;
   /* no swapchain of this driver has presented a picture yet (the game draws through another path): the app asks winemetal */
   if (state == 0 && !atomic_load_explicit(&g_kk_vti.layer, memory_order_relaxed)) return 0;
   if (state < 0) return 4;
   if (state == 2) return g_kk_vti.generated_fps > 0.5 ? 3 : 2;
   return 1;
}
/* Why no pictures can be made (status 4), as a sentence without a full stop. Returns its length. */
int madeira_kk_vti_why(char *out, int cap) {
   if (!out || cap <= 0) return 0;
   out[0] = 0;
   if (kk_vti_lock()) {
      snprintf(out, (size_t)cap, "%s", g_kk_vti.why);
      pthread_mutex_unlock(&g_kk_vti_mu);
   }
   return (int)strlen(out);
}
/* The game ended: the session and its model are given back. */
void madeira_kk_vti_session_ended(void) {
   if (atomic_load_explicit(&g_kk_vti.want, memory_order_relaxed) > 0) {
      kk_vti_drop(0);
      atomic_store_explicit(&g_kk_vti.attempts, 0, memory_order_relaxed);
      atomic_store_explicit(&g_kk_vti.layer, NULL, memory_order_relaxed);
      atomic_store_explicit(&g_kk_vti.live, -1, memory_order_relaxed);
   }
   atomic_store_explicit(&g_kk_vti.want, -1, memory_order_relaxed);   /* the next session reads its own MADEIRA_VT_INTERP */
   atomic_store_explicit(&g_kk_postfx_want, -1, memory_order_relaxed);
   dispatch_async(kk_vti_worker(), ^{
      wsi_metal_lsfg_session_ended();   /* after the frames still with the worker */
      [g_kk_postfx_tmp release];
      g_kk_postfx_tmp = nil;
   });
}
