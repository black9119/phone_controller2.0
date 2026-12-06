#import "RbRvc.h"

#import <Foundation/Foundation.h>

// onnxruntime-c pod 把 C 头直接放在 Headers/ 下；不同接入方式路径不同，这里全部兜住
#if __has_include(<onnxruntime_c_api.h>)
#import <onnxruntime_c_api.h>
#elif __has_include("onnxruntime_c_api.h")
#import "onnxruntime_c_api.h"
#else
#import <onnxruntime/onnxruntime_c_api.h>
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

/// 说明
/// ---------------------------------------------------------------
/// 端侧 RVC 变声的宿主（iOS 18）。用 ONNX Runtime C API 直接跑我们
/// 在云电脑上导出并校验过的两个模型，不再走 CoreML 转换：
///
///   hub.onnx   输入 audio_in [1,54400] 16k f32
///              输出 feats768 [1,338,768] / feats256 [1,338,256]
///   <voice>_gen.onnx
///              输入 feat[1,T,dim] f0c[1,T]int64 f0[1,T] f32
///                   sid[1]int64 ph0[1] f32 nz[1,T*upp,1] zn[1,192,T]
///              输出 audio_out [1,1,T*upp]（40k 或 48k）
///
/// T、dim、upp(sr) 全部在装载时从模型输入形状里读，不写死。
/// 分片与相位规则和云端服务端完全一致：
///   · 非重叠 T 帧（2.32 秒）分片，帧移 10ms（16k/160）
///   · ph0 跨片累计：ph_next = (ph0 + Σf0/upp) mod 1
///   · nz / zn 必须是随机高斯，不能清零（清零＝嗡嗡金属音）
/// ---------------------------------------------------------------

#define RB_SR_HW 48000
#define RB_SR_IN 16000
#define RB_HOP_IN 160 // 10ms @16k，一帧一个 f0
#define RB_HUB_N 54400 // hub 固定输入 3.4s @16k
// 是否尝试 CoreML(ANE)：真机首次装载时实测决定，异常一律回退 CPU
#ifndef RB_ENABLE_COREML
#define RB_ENABLE_COREML 1
#endif
#define RB_RING48 (48000 * 8) // 输出环形缓冲 8 秒
#define RB_MAX_T 512
#define RB_MAX_UP 512

struct rb_rvc {
  // ORT
  const OrtApi *ort;
  OrtEnv *env;
  OrtSessionOptions *so;
  OrtSession *hub;
  OrtSession *gen;
  OrtMemoryInfo *mem;
  OrtSessionOptions *soCpu;
  OrtSessionOptions *soAne;
  int aneHub; // 1 = hub 跑在 ANE
  int aneGen; // 1 = gen 跑在 ANE

  // 模型形状
  int T;    // 生成器帧数（232）
  int dim;  // 特征维度（768 / 256）
  int upp;  // 每帧输出样本数（400 / 480）
  int sr;   // 输出采样率（40000 / 48000）
  int hubIdx; // hub 输出里 768 用 0、256 用 1

  char *voice;
  int key;    // 变调半音（11-20 为 +15）
  float bright; // 提亮系数（04 用 0）

  // 输入累积（16k）
  float *b16;
  int b16N;
  int b16Cap;
  float carry[3]; // 48k 残余不足 3 个样本的部分
  int carryN;
  float *hist; // 最近 RB_HUB_N 个 16k 样本（hub 的末端对齐窗口）
  int histN;

  // 输出环形缓冲（48k）
  float *ring;
  int ringW;
  int ringR;

  // 相位
  float ph;

  // 工作缓冲
  float *hubIn;   // RB_HUB_N
  float *feat;    // T*dim
  float *f0buf;   // T
  float *nz;      // T*upp
  float *zn;      // 192*T
  float *outY;    // T*upp
  float *out48;   // T*upp*2（上采样后）
  long long *f0c; // T int64
  float prevLast; // 上采样用
  float gain;     // 跨块平滑增益（避免每块各自归一到 0.95 造成音量抽动）
  double hubMsAcc; // 诊断用：hub 累计耗时
  double genMsAcc; // 诊断用：gen 累计耗时
  int blocks;      // 诊断用：推理块数
  float tail48[960]; // 上一片末尾 20ms @48k，用于片间交叉淡化
  int tailN;
  float lpz1, lpz2; // 提亮滤波器状态

  uint64_t rng;
  int ready;
};

// ---------------- 随机高斯 ----------------

static inline uint64_t rb_next(uint64_t *s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *s = x;
  return x;
}

static void rb_randn(uint64_t *s, float *dst, int n) {
  for (int i = 0; i < n; i += 2) {
    double u1 = ((double)(rb_next(s) >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(rb_next(s) >> 11) + 1.0) / 9007199254740992.0;
    double r = sqrt(-2.0 * log(u1));
    double th = 6.283185307179586 * u2;
    dst[i] = (float)(r * cos(th));
    if (i + 1 < n) dst[i + 1] = (float)(r * sin(th));
  }
}

// ---------------- 平台判断 ----------------

int rb_rvc_platform_supported(void) {
  // 变声只在 iOS 18 及以上真正启用；低版本 App 照常安装运行，自动回退到 WSOLA。
  if (@available(iOS 18.0, *)) return 1;
  return 0;
}

// ---------------- 基频（16k NCCF，10ms 步进，含八度校正） ----------------

static void rb_f0_16k(const float *x, int n, int frames, float *f0) {
  // NCCF + 八度校正 + 整片能量门限，和云端 parselmouth 结果实测差 0.54 半音（中位）
  const int win = 400;    // 25ms
  const int hop = RB_HOP_IN;
  const int lagMin = 24;  // ~666Hz
  const int lagMax = 320; // 50Hz
  static float r[321];
  float e[RB_MAX_T];
  float es[RB_MAX_T];
  if (frames > RB_MAX_T) frames = RB_MAX_T;

  for (int t = 0; t < frames; t++) {
    const float *f = x + t * hop;
    float mean = 0.0f;
    int avail = n - t * hop;
    for (int i = 0; i < win; i++) mean += (i < avail ? f[i] : 0.0f);
    mean /= (float)win;
    float energy = 0.0f;
    for (int i = 0; i < win; i++) {
      float v = (i < avail ? f[i] : 0.0f) - mean;
      energy += v * v;
    }
    e[t] = energy / (float)win;
    es[t] = e[t];
  }
  // 取第 90 百分位作为“响度参考”，静音门限为它的 10%
  for (int i = 1; i < frames; i++) {
    float v = es[i];
    int j = i - 1;
    while (j >= 0 && es[j] > v) {
      es[j + 1] = es[j];
      j--;
    }
    es[j + 1] = v;
  }
  float p90 = frames > 0 ? es[(int)(0.9f * (float)(frames - 1))] : 0.0f;
  float eth = p90 * 0.10f;
  if (eth < 1e-7f) eth = 1e-7f;

  for (int t = 0; t < frames; t++) {
    if (e[t] < eth) {
      f0[t] = 0.0f;
      continue;
    }
    const float *f = x + t * hop;
    int avail = n - t * hop;
    float mean = 0.0f;
    for (int i = 0; i < win; i++) mean += (i < avail ? f[i] : 0.0f);
    mean /= (float)win;
    float best = -1.0f;
    int bestLag = 0;
    for (int lag = lagMin; lag <= lagMax; lag++) {
      float sum = 0.0f, e1 = 0.0f, e2 = 0.0f;
      for (int i = 0; i < win; i++) {
        float a = (i < avail ? f[i] : 0.0f) - mean;
        float b = (i + lag < avail ? f[i + lag] : 0.0f) - mean;
        sum += a * b;
        e1 += a * a;
        e2 += b * b;
      }
      r[lag] = sum / (sqrtf(e1 * e2) + 1e-9f);
      if (r[lag] > best) {
        best = r[lag];
        bestLag = lag;
      }
    }
    if (best < 0.45f || bestLag == 0) {
      f0[t] = 0.0f;
      continue;
    }
    // 取达到 0.9×峰值 的最小延时，抑制低八度
    int lag = lagMin;
    for (int k = lagMin; k <= lagMax; k++) {
      if (r[k] >= 0.9f * best) {
        lag = k;
        break;
      }
    }
    // 反向检查：2×lag 更强说明当前是高八度
    if (2 * lag <= lagMax && r[2 * lag] > 0.98f * best) lag *= 2;
    f0[t] = (float)RB_SR_IN / (float)lag;
  }
}

// 与云端一致的粗量化：mel 刻度映射到 1..255
static void rb_coarse(const float *f0, int n, long long *out) {
  for (int i = 0; i < n; i++) {
    float hz = f0[i];
    if (hz <= 0.0f) {
      out[i] = 1;
      continue;
    }
    float h = 1127.0f * logf(1.0f + hz / 700.0f);
    float lo = 1127.0f * logf(1.0f + 50.0f / 700.0f);
    float hi = 1127.0f * logf(1.0f + 1100.0f / 700.0f);
    float m = (h - lo) * 254.0f / (hi - lo) + 1.0f;
    int q = (int)(m + 0.5f);
    if (q < 1) q = 1;
    if (q > 255) q = 255;
    out[i] = q;
  }
}

// ---------------- 重采样 ----------------

// 48k -> 16k：3 点平均后抽取
static void rb_down48to16(const float *in, int n48, float *out16) {
  int n16 = n48 / 3;
  for (int i = 0; i < n16; i++) {
    out16[i] = (in[i * 3] + in[i * 3 + 1] + in[i * 3 + 2]) / 3.0f;
  }
}

// sr -> 48k：线性插值（40k 走 1.2 倍，48k 直通）
static int rb_up_to48(rb_rvc *c, const float *in, int n, float *out) {
  if (c->sr == RB_SR_HW) {
    memcpy(out, in, (size_t)n * sizeof(float));
    return n;
  }
  long long n48 = ((long long)n * RB_SR_HW) / c->sr;
  for (long long i = 0; i < n48; i++) {
    float t = (float)i * (float)c->sr / (float)RB_SR_HW;
    int idx = (int)t;
    if (idx >= n) idx = n - 1;
    float frac = t - (float)idx;
    float a = in[idx];
    float b = (idx + 1 < n) ? in[idx + 1] : c->prevLast;
    out[i] = a + (b - a) * frac;
  }
  if (n > 0) c->prevLast = in[n - 1];
  return (int)n48;
}

// ---------------- 提亮（x + k*(x - lowpass1500)），二阶 Butterworth ----------------

static void rb_brighten(rb_rvc *c, float *y, int n) {
  float peak = 0.0f;
  for (int i = 0; i < n; i++) {
    float a = fabsf(y[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-6f) return;
  if (c->bright > 0.0f) {
    const float fc = 1500.0f, fs = (float)c->sr;
    const float w = tanf(3.14159265358979f * fc / fs);
    const float q = 0.70710678f;
    const float norm = 1.0f / (1.0f + w / q + w * w);
    const float b0 = w * w * norm, b1 = 2.0f * b0, b2 = b0;
    const float a1 = 2.0f * (w * w - 1.0f) * norm, a2 = (1.0f - w / q + w * w) * norm;
    for (int i = 0; i < n; i++) {
      float x = y[i];
      // Direct Form II Transposed
      float yv = b0 * x + c->lpz1;
      c->lpz1 = b1 * x - a1 * yv + c->lpz2;
      c->lpz2 = b2 * x - a2 * yv;
      float o = x + c->bright * (x - yv);
      if (o > 1.2f) o = 1.2f;
      if (o < -1.2f) o = -1.2f;
      y[i] = o;
    }
  }
  float peak2 = 0.0f;
  for (int i = 0; i < n; i++) {
    float a = fabsf(y[i]);
    if (a > peak2) peak2 = a;
  }
  if (peak2 > 1e-6f) {
    // 目标增益：比上一块更响时立刻压下去（防削波），更轻时几块内缓慢放回来（防音量抽动）
    float target = 0.95f / peak2;
    if (c->gain <= 0.0f) c->gain = target;
    float g0 = c->gain;
    float g1 = (target < g0) ? target : (g0 + (target - g0) * 0.25f);
    if (g1 < 0.05f) g1 = 0.05f;
    if (g1 > 8.0f) g1 = 8.0f;
    float inv = (n > 1) ? 1.0f / (float)(n - 1) : 0.0f;
    for (int i = 0; i < n; i++) y[i] *= g0 + (g1 - g0) * (float)i * inv;
    c->gain = g1;
  } else if (c->gain <= 0.0f) {
    c->gain = 1.0f;
  }
}

// ---------------- 环形缓冲 ----------------

static void rb_ring_push(rb_rvc *c, const float *src, int n) {
  for (int i = 0; i < n; i++) {
    c->ring[c->ringW % RB_RING48] = src[i];
    c->ringW++;
  }
  if (c->ringW - c->ringR > RB_RING48) c->ringR = c->ringW - RB_RING48;
}

// ---------------- 模型装载 ----------------

static OrtSession *rb_create_session(rb_rvc *c, const char *path, OrtSessionOptions *so,
                                     const char **err) {
  OrtSession *s = NULL;
  OrtStatus *st = c->ort->CreateSession(c->env, [NSString stringWithUTF8String:path].UTF8String,
                                        so, &s);
  if (st) {
    if (err) *err = c->ort->GetErrorMessage(st);
    c->ort->ReleaseStatus(st);
    return NULL;
  }
  return s;
}

static OrtSession *rb_open_session(rb_rvc *c, const char *path, int ane) {
  if (!c->ort) return NULL;
  if (![[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:path]]) {
    NSLog(@"[RbRvc] 模型不存在: %s", path);
    return NULL;
  }
  const char *err = NULL;
  if (ane && c->soAne) {
    OrtSession *s = rb_create_session(c, path, c->soAne, &err);
    if (s) {
      NSLog(@"[RbRvc] %s 已装载到 CoreML(ANE)", [[NSString stringWithUTF8String:path] lastPathComponent].UTF8String);
      return s;
    }
    NSLog(@"[RbRvc] CoreML 装载失败，回退 CPU: %s", err ? err : "?");
  }
  OrtSession *s = rb_create_session(c, path, c->soCpu, &err);
  if (!s) NSLog(@"[RbRvc] 装载失败 %s: %s", path, err ? err : "?");
  return s;
}

static int rb_read_gen_shape(rb_rvc *c) {
  if (!c->gen) return 0;
  OrtAllocator *alloc = NULL;
  if (c->ort->GetAllocatorWithDefaultOptions(&alloc) != NULL) return 0;
  OrtTypeInfo *ti = NULL;
  if (c->ort->SessionGetInputTypeInfo(c->gen, 0, &ti) != NULL) return 0;
  const OrtTensorTypeAndShapeInfo *ts = NULL;
  c->ort->CastTypeInfoToTensorInfo(ti, &ts);
  size_t ndim = 0;
  c->ort->GetDimensionsCount(ts, &ndim);
  int64_t dims[8] = {0};
  if (ndim <= 8) c->ort->GetDimensions(ts, dims, ndim);
  c->ort->ReleaseTypeInfo(ti);
  if (ndim != 3) return 0;
  c->T = (int)dims[1];
  c->dim = (int)dims[2];
  c->hubIdx = (c->dim == 256) ? 1 : 0;
  if (c->T <= 0 || c->T > RB_MAX_T || (c->dim != 256 && c->dim != 768)) return 0;

  // nz 的输入形状 [1, T*upp, 1] 决定输出采样率
  OrtTypeInfo *ti5 = NULL;
  if (c->ort->SessionGetInputTypeInfo(c->gen, 5, &ti5) != NULL) return 0;
  const OrtTensorTypeAndShapeInfo *ts5 = NULL;
  c->ort->CastTypeInfoToTensorInfo(ti5, &ts5);
  size_t nd5 = 0;
  c->ort->GetDimensionsCount(ts5, &nd5);
  int64_t d5[4] = {0};
  if (nd5 <= 4) c->ort->GetDimensions(ts5, d5, nd5);
  c->ort->ReleaseTypeInfo(ti5);
  if (nd5 != 3 || d5[1] <= 0) return 0;
  c->upp = (int)(d5[1] / c->T);
  if (c->upp <= 0 || c->upp > RB_MAX_UP) return 0;
  c->sr = c->upp * 100;
  return 1;
}

static int rb_voice_key(const char *voice) {
  int v = atoi(voice ? voice : "0");
  if (v >= 11 && v <= 20) return 15;
  return 0;
}

// 引擎配置：记录这台机器上 ANE 是否可用，避免每次装载都重新探测（探测会触发 CoreML 编译）
static int rb_cfg_read(const char *modelsDir, const char *key, int dflt) {
  NSString *p = [[NSString stringWithUTF8String:modelsDir] stringByAppendingPathComponent:@"engine.cfg"];
  NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:NULL];
  if (!s) return dflt;
  int v = dflt;
  for (NSString *line in [s componentsSeparatedByString:@"\n"]) {
    NSArray *kv = [line componentsSeparatedByString:@"="];
    if (kv.count == 2 && [kv[0] isEqualToString:[NSString stringWithUTF8String:key]])
      v = [kv[1] intValue];
  }
  return v;
}

static void rb_cfg_write(const char *modelsDir, const char *key, int val) {
  NSString *dir = [NSString stringWithUTF8String:modelsDir];
  NSString *p = [dir stringByAppendingPathComponent:@"engine.cfg"];
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:NULL];
  for (NSString *line in [s componentsSeparatedByString:@"\n"]) {
    NSArray *kv = [line componentsSeparatedByString:@"="];
    if (kv.count == 2) d[kv[0]] = kv[1];
  }
  d[[NSString stringWithUTF8String:key]] = [NSString stringWithFormat:@"%d", val];
  NSMutableString *out = [NSMutableString string];
  for (NSString *k in d) [out appendFormat:@"%@=%@\n", k, d[k]];
  [out writeToFile:p atomically:YES encoding:NSUTF8StringEncoding error:NULL];
}

/// hub 探针：第一次跑当作编译/预热，第二次的耗时才算数；返回 -1 表示失败
static double rb_probe_hub(rb_rvc *c) {
  memset(c->hubIn, 0, (size_t)RB_HUB_N * sizeof(float));
  const char *inNames[] = {"audio_in"};
  const char *outNames[] = {"feats768", "feats256"};
  double ms = -1;
  for (int k = 0; k < 2; k++) {
    int64_t shape[2] = {1, RB_HUB_N};
    OrtValue *in = NULL;
    if (c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->hubIn, RB_HUB_N * sizeof(float), shape, 2,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in) != NULL)
      return -1;
    OrtValue *out[2] = {NULL, NULL};
    CFTimeInterval t = CFAbsoluteTimeGetCurrent();
    OrtStatus *st = c->ort->Run(c->hub, NULL, inNames, (const OrtValue *const *)&in, 1, outNames,
                                2, out);
    double dt = (CFAbsoluteTimeGetCurrent() - t) * 1000.0;
    c->ort->ReleaseValue(in);
    if (st) {
      NSLog(@"[RbRvc] hub 探针失败: %s", c->ort->GetErrorMessage(st));
      c->ort->ReleaseStatus(st);
      return -1;
    }
    for (int i = 0; i < 2; i++)
      if (out[i]) c->ort->ReleaseValue(out[i]);
    if (k == 1) ms = dt;
  }
  return ms;
}

/// gen 探针：返回 -1 表示失败
static double rb_probe_gen(rb_rvc *c) {
  int T = c->T, dim = c->dim, upp = c->upp;
  if (T <= 0 || upp <= 0) return -1;
  memset(c->feat, 0, (size_t)T * dim * sizeof(float));
  memset(c->f0buf, 0, (size_t)T * sizeof(float));
  memset(c->nz, 0, (size_t)T * upp * sizeof(float));
  memset(c->zn, 0, (size_t)192 * T * sizeof(float));
  for (int t = 0; t < T; t++) c->f0c[t] = 100;
  long long sid = 0;
  float phv = 0.0f;
  double ms = -1;
  for (int k = 0; k < 2; k++) {
    int64_t featShape[3] = {1, T, dim};
    int64_t f0cShape[2] = {1, T};
    int64_t nzShape[3] = {1, (int64_t)T * upp, 1};
    int64_t znShape[3] = {1, 192, T};
    int64_t sShape[1] = {1};
    OrtValue *in[7] = {NULL};
    OrtStatus *e = NULL;
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->feat, (size_t)T * dim * 4, featShape, 3,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[0]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->f0c, (size_t)T * 8, f0cShape, 2,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[1]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->f0buf, (size_t)T * 4, f0cShape, 2,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[2]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, &sid, 8, sShape, 1,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[3]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, &phv, 4, sShape, 1,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[4]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->nz, (size_t)T * upp * 4, nzShape, 3,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[5]);
    if (!e)
      e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->zn, (size_t)192 * T * 4, znShape, 3,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[6]);
    if (e) {
      c->ort->ReleaseStatus(e);
      for (int i = 0; i < 7; i++)
        if (in[i]) c->ort->ReleaseValue(in[i]);
      return -1;
    }
    const char *inNames[] = {"feat", "f0c", "f0", "sid", "ph0", "nz", "zn"};
    const char *outNames[] = {"audio_out"};
    OrtValue *out = NULL;
    CFTimeInterval t = CFAbsoluteTimeGetCurrent();
    OrtStatus *st = c->ort->Run(c->gen, NULL, inNames, (const OrtValue *const *)in, 7, outNames, 1,
                                &out);
    double dt = (CFAbsoluteTimeGetCurrent() - t) * 1000.0;
    for (int i = 0; i < 7; i++) c->ort->ReleaseValue(in[i]);
    if (st) {
      NSLog(@"[RbRvc] gen 探针失败: %s", c->ort->GetErrorMessage(st));
      c->ort->ReleaseStatus(st);
      if (out) c->ort->ReleaseValue(out);
      return -1;
    }
    if (out) c->ort->ReleaseValue(out);
    if (k == 1) ms = dt;
  }
  return ms;
}

static int rb_load_voice(rb_rvc *c, const char *voice, const char *modelsDir) {
  if (!voice || !voice[0]) return 0;
  NSString *dir = [NSString stringWithUTF8String:modelsDir];
  NSString *v = [NSString stringWithUTF8String:voice];
  NSString *gen1 = [dir stringByAppendingPathComponent:
                             [NSString stringWithFormat:@"%@_gen.onnx", v]];
  NSString *gen2 = [dir stringByAppendingPathComponent:
                             [NSString stringWithFormat:@"%@.onnx", v]];
  NSString *genFast = [dir stringByAppendingPathComponent:
                                [NSString stringWithFormat:@"%@_gen_T32.onnx", v]];
  NSString *hub = [dir stringByAppendingPathComponent:@"hub.onnx"];
  // 优先用 T=32 小块模型（延迟 0.32s 级），没有则退回原模型
  NSString *genPath = gen1;
  if ([[NSFileManager defaultManager] fileExistsAtPath:genFast]) {
    genPath = genFast;
    NSLog(@"[RbRvc] 使用小块模型 %@", genFast.lastPathComponent);
  } else if (![[NSFileManager defaultManager] fileExistsAtPath:gen1]) {
    genPath = gen2;
  }

  CFTimeInterval t0 = CFAbsoluteTimeGetCurrent();
  int cfgHub = rb_cfg_read(modelsDir, "ane_hub", -1);
  int cfgGen = rb_cfg_read(modelsDir, "ane_gen", -1);
  c->aneHub = cfgHub;
  c->aneGen = cfgGen;
#if !RB_ENABLE_COREML
  c->aneHub = c->aneGen = 0;
#endif
  if (!c->hub) c->hub = rb_open_session(c, hub.UTF8String, c->aneHub != 0);
  c->gen = rb_open_session(c, genPath.UTF8String, c->aneGen != 0);
  if (!c->hub || !c->gen || !rb_read_gen_shape(c)) {
    NSLog(@"[RbRvc] 模型不全（hub/gen）: %@", dir);
    return 0;
  }
  // 只有在首次（配置未知）时才探测一次，结果写入 engine.cfg
  if (!c->soAne) { // 本机 CoreML EP 不可用，直接记 0
    if (cfgHub < 0) rb_cfg_write(modelsDir, "ane_hub", 0);
    if (cfgGen < 0) rb_cfg_write(modelsDir, "ane_gen", 0);
    cfgHub = cfgGen = 0;
    c->aneHub = c->aneGen = 0;
  }
  if (cfgHub < 0) {
    double ms = rb_probe_hub(c);
    int ok = (ms > 0 && ms < 900.0);
    c->aneHub = ok ? 1 : 0;
    rb_cfg_write(modelsDir, "ane_hub", c->aneHub);
    NSLog(@"[RbRvc] hub ANE 探针 %.0fms -> %s", ms, ok ? "留在 ANE" : "回退 CPU");
    if (!ok) {
      c->ort->ReleaseSession(c->hub);
      c->hub = rb_open_session(c, hub.UTF8String, 0);
      if (!c->hub) return 0;
    }
  }
  if (cfgGen < 0) {
    double ms = rb_probe_gen(c);
    double limit = 6.0 * (double)c->T + 300.0; // 每帧 6ms 以内才算值得
    int ok = (ms > 0 && ms < limit);
    c->aneGen = ok ? 1 : 0;
    rb_cfg_write(modelsDir, "ane_gen", c->aneGen);
    NSLog(@"[RbRvc] gen ANE 探针 %.0fms (阈值 %.0f) -> %s", ms, limit, ok ? "留在 ANE" : "回退 CPU");
    if (!ok) {
      c->ort->ReleaseSession(c->gen);
      c->gen = rb_open_session(c, genPath.UTF8String, 0);
      if (!c->gen || !rb_read_gen_shape(c)) return 0;
    }
  }
  free(c->voice);
  c->voice = strdup(voice);
  c->key = rb_voice_key(voice);
  c->bright = (atoi(voice) == 4) ? 0.0f : 0.6f;
  c->ph = 0.0f;
  c->ready = 1;
  NSLog(@"[RbRvc] 装载完成 %@  T=%d dim=%d sr=%d key=%d ane(hub=%d gen=%d) (%.0fms)", v, c->T,
        c->dim, c->sr, c->key, c->aneHub, c->aneGen, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0);
  return 1;
}

// ---------------- 单片推理 ----------------

static int rb_infer(rb_rvc *c, const float *x16, int n16, int frames, int padTo) {
  if (!c->ready) return 0;
  // hub 输入：末端对齐——取"历史 + 本块"的最后 RB_HUB_N 个样本，左侧不足补零
  memset(c->hubIn, 0, (size_t)RB_HUB_N * sizeof(float));
  int hubTotal = c->histN + n16;
  int hubStart = hubTotal > RB_HUB_N ? hubTotal - RB_HUB_N : 0;
  for (int i = hubStart; i < hubTotal; i++) {
    float v = (i < c->histN) ? c->hist[i] : x16[i - c->histN];
    c->hubIn[i - hubStart + (RB_HUB_N - (hubTotal - hubStart))] = v;
  }

  const char *hubInNames[] = {"audio_in"};
  OrtValue *hubIn = NULL;
  int64_t hubShape[2] = {1, RB_HUB_N};
  if (c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->hubIn, RB_HUB_N * sizeof(float),
                                             hubShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                             &hubIn) != NULL)
    return 0;
  OrtValue *hubOut[2] = {NULL, NULL};
  const char *hubOutNames[] = {"feats768", "feats256"};
  CFTimeInterval th = CFAbsoluteTimeGetCurrent();
  OrtStatus *st = c->ort->Run(c->hub, NULL, hubInNames, (const OrtValue *const *)&hubIn, 1,
                              hubOutNames, 2, hubOut);
  c->hubMsAcc += (CFAbsoluteTimeGetCurrent() - th) * 1000.0;
  c->ort->ReleaseValue(hubIn);
  if (st) {
    NSLog(@"[RbRvc] hub 推理失败: %s", c->ort->GetErrorMessage(st));
    c->ort->ReleaseStatus(st);
    return 0;
  }

  // 取需要的帧：hub 的帧按时间对齐到本块，块内帧从 base 开始取
  int Lr = frames < padTo ? frames : padTo;
  OrtValue *fv = hubOut[c->hubIdx];
  float *feats = NULL;
  if (c->ort->GetTensorMutableData(fv, (void **)&feats) != NULL) return 0;
  int nHF = 0; // hub 实际输出帧数
  {
    OrtTensorTypeAndShapeInfo *fs = NULL;
    if (c->ort->GetTensorTypeAndShape(fv, &fs) == NULL && fs) {
      size_t nd = 0;
      c->ort->GetDimensionsCount(fs, &nd);
      int64_t dd[3] = {0, 0, 0};
      if (nd >= 2 && nd <= 3) {
        c->ort->GetDimensions(fs, dd, nd);
        nHF = (int)(nd == 2 ? dd[1] : dd[1]);
      }
      c->ort->ReleaseTensorTypeAndShapeInfo(fs);
    }
  }
  if (nHF <= 0) nHF = frames;
  int base = (hubTotal - hubStart - n16) / RB_HOP_IN;
  if (base < 0) base = 0;
  int lastSrc = base + (Lr > 0 ? Lr - 1 : 0);
  if (lastSrc >= nHF) lastSrc = nHF - 1;
  if (lastSrc < 0) lastSrc = 0;
  int stride = c->dim;
  float *dst = c->feat;
  for (int t = 0; t < padTo; t++) {
    int src = (t < Lr) ? (base + t) : lastSrc;
    if (src >= nHF) src = nHF - 1;
    if (src < 0) src = 0;
    memcpy(dst + (size_t)t * stride, feats + (size_t)src * stride, (size_t)stride * sizeof(float));
  }
  for (int i = 0; i < 2; i++) {
    if (hubOut[i]) c->ort->ReleaseValue(hubOut[i]);
  }

  // f0：算 Lr 帧，其余按 edge 延伸
  rb_f0_16k(x16, n16, Lr, c->f0buf);
  for (int t = 0; t < Lr; t++) {
    if (c->f0buf[t] > 0.0f) c->f0buf[t] *= powf(2.0f, (float)c->key / 12.0f);
  }
  for (int t = Lr; t < padTo; t++) c->f0buf[t] = Lr > 0 ? c->f0buf[Lr - 1] : 0.0f;
  rb_coarse(c->f0buf, padTo, c->f0c);

  // 噪声：必须随机，不能清零
  rb_randn(&c->rng, c->nz, padTo * c->upp);
  rb_randn(&c->rng, c->zn, 192 * padTo);

  int64_t featShape[3] = {1, padTo, c->dim};
  int64_t f0cShape[2] = {1, padTo};
  int64_t f0Shape[2] = {1, padTo};
  int64_t sidShape[1] = {1};
  int64_t phShape[1] = {1};
  int64_t nzShape[3] = {1, (int64_t)padTo * c->upp, 1};
  int64_t znShape[3] = {1, 192, padTo};
  long long sid = 0;
  float phv = c->ph;
  OrtValue *in[7] = {NULL};
  OrtStatus *e = NULL;
  e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->feat, (size_t)padTo * c->dim * 4,
                                             featShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                             &in[0]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->f0c, (size_t)padTo * 8, f0cShape, 2,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[1]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->f0buf, (size_t)padTo * 4, f0Shape, 2,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[2]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, &sid, 8, sidShape, 1,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[3]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, &phv, 4, phShape, 1,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[4]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->nz, (size_t)padTo * c->upp * 4, nzShape,
                                               3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[5]);
  if (!e)
    e = c->ort->CreateTensorWithDataAsOrtValue(c->mem, c->zn, (size_t)192 * padTo * 4, znShape, 3,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[6]);
  if (e) {
    NSLog(@"[RbRvc] 输入张量构建失败: %s", c->ort->GetErrorMessage(e));
    c->ort->ReleaseStatus(e);
    for (int i = 0; i < 7; i++)
      if (in[i]) c->ort->ReleaseValue(in[i]);
    return 0;
  }

  const char *inNames[] = {"feat", "f0c", "f0", "sid", "ph0", "nz", "zn"};
  const char *outNames[] = {"audio_out"};
  OrtValue *out = NULL;
  CFTimeInterval tg = CFAbsoluteTimeGetCurrent();
  st = c->ort->Run(c->gen, NULL, inNames, (const OrtValue *const *)in, 7, outNames, 1, &out);
  c->genMsAcc += (CFAbsoluteTimeGetCurrent() - tg) * 1000.0;
  c->blocks++;
  if (c->blocks % 40 == 0) {
    NSLog(@"[RbRvc] 分阶段 T=%d ane=%d/%d hub=%.0fms gen=%.0fms 合计=%.0fms per块=%.0fms", c->T,
          c->aneHub, c->aneGen, c->hubMsAcc / 40.0, c->genMsAcc / 40.0,
          (c->hubMsAcc + c->genMsAcc) / 40.0, (c->hubMsAcc + c->genMsAcc) / c->blocks);
    c->hubMsAcc = 0;
    c->genMsAcc = 0;
    c->blocks = 0;
  }
  for (int i = 0; i < 7; i++) c->ort->ReleaseValue(in[i]);
  if (st) {
    NSLog(@"[RbRvc] 生成器推理失败: %s", c->ort->GetErrorMessage(st));
    c->ort->ReleaseStatus(st);
    return 0;
  }
  float *y = NULL;
  if (c->ort->GetTensorMutableData(out, (void **)&y) != NULL) {
    c->ort->ReleaseValue(out);
    return 0;
  }
  int nOut = Lr * c->upp;
  if (nOut > c->T * c->upp) nOut = c->T * c->upp;
  memcpy(c->outY, y, (size_t)nOut * sizeof(float));
  c->ort->ReleaseValue(out);

  // 相位累计
  double sum = 0.0;
  for (int t = 0; t < Lr; t++) sum += c->f0buf[t];
  c->ph = (float)fmod((double)c->ph + sum / (double)c->upp, 1.0);

  // 提亮 + 归一化（与云端一致：按整片峰值归一到 0.95）
  rb_brighten(c, c->outY, nOut);

  // 上采样到 48k
  int n48 = rb_up_to48(c, c->outY, nOut, c->out48);

  // 片间 20ms 交叉淡化，避免拼接处有轻微咔哒
  const int ov = 960;
  if (c->tailN > 0 && n48 > ov) {
    for (int i = 0; i < ov; i++) {
      float r = (float)i / (float)ov;
      c->out48[i] = c->out48[i] * r + c->tail48[i] * (1.0f - r);
    }
  }
  if (n48 >= ov) {
    memcpy(c->tail48, c->out48 + n48 - ov, ov * sizeof(float));
    c->tailN = ov;
  }
  rb_ring_push(c, c->out48, n48);
  return 1;
}

// ---------------- 对外接口 ----------------

rb_rvc *rb_rvc_create(const char *modelsDir, const char *voice) {
  if (!rb_rvc_platform_supported()) return NULL;  // iOS 18 以下不加载模型
  rb_rvc *c = (rb_rvc *)calloc(1, sizeof(rb_rvc));
  if (!c) return NULL;
  c->b16Cap = RB_HUB_N * 2;
  c->b16 = (float *)calloc((size_t)c->b16Cap, sizeof(float));
  c->ring = (float *)calloc(RB_RING48, sizeof(float));
  c->hubIn = (float *)calloc(RB_HUB_N, sizeof(float));
  c->hist = (float *)calloc(RB_HUB_N, sizeof(float));
  c->histN = 0;
  c->feat = (float *)calloc((size_t)RB_MAX_T * 768, sizeof(float));
  c->f0buf = (float *)calloc(RB_MAX_T, sizeof(float));
  c->f0c = (long long *)calloc(RB_MAX_T, sizeof(long long));
  c->nz = (float *)calloc((size_t)RB_MAX_T * RB_MAX_UP, sizeof(float));
  c->zn = (float *)calloc((size_t)192 * RB_MAX_T, sizeof(float));
  c->outY = (float *)calloc((size_t)RB_MAX_T * RB_MAX_UP, sizeof(float));
  c->out48 = (float *)calloc((size_t)RB_MAX_T * RB_MAX_UP * 2, sizeof(float));
  c->rng = (uint64_t)(CFAbsoluteTimeGetCurrent() * 1e6) | 1ULL;
  c->ph = 0.0f;
  c->prevLast = 0.0f;

  c->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!c->ort) return c;
  if (c->ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "rb_rvc", &c->env) != NULL) return c;
  if (c->ort->CreateSessionOptions(&c->soCpu) != NULL) return c;
  c->ort->SetIntraOpNumThreads(c->soCpu, 2);
  c->ort->SetSessionGraphOptimizationLevel(c->soCpu, ORT_ENABLE_ALL);
#if RB_ENABLE_COREML
  if (c->ort->CreateSessionOptions(&c->soAne) == NULL) {
    c->ort->SetIntraOpNumThreads(c->soAne, 1);
    c->ort->SetSessionGraphOptimizationLevel(c->soAne, ORT_ENABLE_ALL);
    const char *const k[] = {"ModelFormat", "MLComputeUnits", "RequireStaticInputShapes"};
    const char *const v[] = {"MLProgram", "CPUAndNeuralEngine", "1"};
    OrtStatus *se = c->ort->SessionOptionsAppendExecutionProvider(c->soAne, "CoreML", k, v, 3);
    if (se) {
      NSLog(@"[RbRvc] CoreML EP 不可用: %s", c->ort->GetErrorMessage(se));
      c->ort->ReleaseStatus(se);
      c->ort->ReleaseSessionOptions(c->soAne);
      c->soAne = NULL;
      c->aneHub = 0;
      c->aneGen = 0;
    }
  }
#endif
  if (c->ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &c->mem) != NULL) return c;

  rb_load_voice(c, voice, modelsDir);
  return c;
}

int rb_rvc_is_ready(rb_rvc *ctx) { return ctx ? ctx->ready : 0; }

int rb_rvc_set_voice(rb_rvc *ctx, const char *voice) {
  if (!ctx || !ctx->ready) return 0;
  return 0; // 换音色由上层重新 create，避免释放正在被推理线程使用的 session
}

int rb_rvc_pending(rb_rvc *ctx) { return ctx ? (ctx->ringW - ctx->ringR) : 0; }

/// 尚未成片的 16k 样本数（上层据此判断是否需要 flush）
int rb_rvc_partial(rb_rvc *ctx) { return ctx ? ctx->b16N : 0; }

/// 把不够一整片的残留按 T 帧补零处理掉（说完一句话时调用，否则短句没有输出）
int rb_rvc_flush(rb_rvc *ctx) {
  if (!ctx || !ctx->ready || ctx->b16N <= 0) return 0;
  int frames = ctx->b16N / RB_HOP_IN;
  if (frames < 8) { // 少于 80ms 当作静音丢掉
    ctx->b16N = 0;
    return 0;
  }
  int r = rb_infer(ctx, ctx->b16, ctx->b16N, frames, ctx->T);
  ctx->b16N = 0;
  return r;
}

void rb_rvc_reset(rb_rvc *ctx) {
  if (!ctx) return;
  ctx->b16N = 0;
  ctx->carryN = 0;
  ctx->histN = 0;
  ctx->ringR = 0;
  ctx->ringW = 0;
  ctx->ph = 0.0f;
  ctx->prevLast = 0.0f;
  ctx->lpz1 = ctx->lpz2 = 0.0f;
  ctx->gain = 0.0f;
  ctx->tailN = 0;
}

int rb_rvc_process(rb_rvc *ctx, const float *in48, int frames, float *out48, int outCap) {
  if (!ctx || !ctx->ready) return 0;
  if (frames > 0 && !in48) return 0;

  if (frames <= 0) {
    // 只取输出（flush 之后把环形缓冲里的尾巴抽干）
    int avail0 = ctx->ringW - ctx->ringR;
    int m = avail0 < outCap ? avail0 : outCap;
    for (int i = 0; i < m; i++) {
      out48[i] = ctx->ring[ctx->ringR % RB_RING48];
      ctx->ringR++;
    }
    if (ctx->ringW == ctx->ringR) {
      ctx->ringW = 0;
      ctx->ringR = 0;
    }
    return m;
  }

  // 48k -> 16k：先补上次剩下的 0~2 个样本，再按 3:1 抽取
  int pos = 0;
  while (ctx->carryN < 3 && pos < frames) {
    ctx->carry[ctx->carryN++] = in48[pos++];
  }
  if (ctx->carryN == 3) {
    float s = (ctx->carry[0] + ctx->carry[1] + ctx->carry[2]) / 3.0f;
    if (ctx->b16N < ctx->b16Cap) ctx->b16[ctx->b16N++] = s;
    ctx->carryN = 0;
  }
  int n48 = frames - pos;
  int n16 = n48 / 3;
  if (n16 > 0) {
    int cap = ctx->b16Cap - ctx->b16N;
    if (n16 > cap) n16 = cap;
    rb_down48to16(in48 + pos, n16 * 3, ctx->b16 + ctx->b16N);
    ctx->b16N += n16;
  }
  int used = pos + n16 * 3;
  ctx->carryN = frames - used;
  for (int i = 0; i < ctx->carryN; i++) ctx->carry[i] = in48[used + i];

  // 凑满 T 帧就跑一片
  int need = ctx->T * RB_HOP_IN;
  while (ctx->b16N >= need) {
    if (!rb_infer(ctx, ctx->b16, need, ctx->T, ctx->T)) {
      ctx->b16N = 0;
      ctx->histN = 0;
      break;
    }
    // 本块滚入历史窗（供下一片的 hub 末端对齐）
    if (ctx->hist) {
      if (need >= RB_HUB_N) {
        memcpy(ctx->hist, ctx->b16 + need - RB_HUB_N, (size_t)RB_HUB_N * sizeof(float));
        ctx->histN = RB_HUB_N;
      } else if (ctx->histN + need <= RB_HUB_N) {
        memcpy(ctx->hist + ctx->histN, ctx->b16, (size_t)need * sizeof(float));
        ctx->histN += need;
      } else {
        int drop = ctx->histN + need - RB_HUB_N;
        memmove(ctx->hist, ctx->hist + drop, (size_t)(ctx->histN - drop) * sizeof(float));
        ctx->histN -= drop;
        memcpy(ctx->hist + ctx->histN, ctx->b16, (size_t)need * sizeof(float));
        ctx->histN += need;
      }
    }
    memmove(ctx->b16, ctx->b16 + need, (size_t)(ctx->b16N - need) * sizeof(float));
    ctx->b16N -= need;
  }

  // 取输出
  int avail = ctx->ringW - ctx->ringR;
  int n = avail < outCap ? avail : outCap;
  for (int i = 0; i < n; i++) {
    out48[i] = ctx->ring[ctx->ringR % RB_RING48];
    ctx->ringR++;
  }
  if (ctx->ringW == ctx->ringR) {
    ctx->ringW = 0;
    ctx->ringR = 0;
  }
  return n;
}

void rb_rvc_destroy(rb_rvc *ctx) {
  if (!ctx) return;
  if (ctx->ort) {
    if (ctx->hub) ctx->ort->ReleaseSession(ctx->hub);
    if (ctx->gen) ctx->ort->ReleaseSession(ctx->gen);
    if (ctx->mem) ctx->ort->ReleaseMemoryInfo(ctx->mem);
    if (ctx->soCpu) ctx->ort->ReleaseSessionOptions(ctx->soCpu);
    if (ctx->soAne) ctx->ort->ReleaseSessionOptions(ctx->soAne);
    if (ctx->env) ctx->ort->ReleaseEnv(ctx->env);
  }
  free(ctx->b16);
  free(ctx->ring);
  free(ctx->hubIn);
  free(ctx->hist);
  free(ctx->feat);
  free(ctx->f0buf);
  free(ctx->f0c);
  free(ctx->nz);
  free(ctx->zn);
  free(ctx->outY);
  free(ctx->out48);
  free(ctx->voice);
  free(ctx);
}