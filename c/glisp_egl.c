#define _POSIX_C_SOURCE 200809L
#define EGL_NO_X11
#define EGL_NO_PLATFORM_SPECIFIC_TYPES

#include "glisp_egl.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <fenv.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

#ifndef EGL_NO_CONFIG_KHR
#define EGL_NO_CONFIG_KHR ((EGLConfig)0)
#endif

#ifndef EGL_GL_TEXTURE_2D_KHR
#define EGL_GL_TEXTURE_2D_KHR 0x30B1
#endif

#ifndef EGL_IMAGE_PRESERVED_KHR
#define EGL_IMAGE_PRESERVED_KHR 0x30D2
#endif

/* GLES 3.0 constants defined explicitly so we link cleanly against GLESv2 headers everywhere. */
#ifndef GL_RGBA8
#define GL_RGBA8 0x8058
#endif
#ifndef GL_RGBA16F
#define GL_RGBA16F 0x881A
#endif
#ifndef GL_RGBA32F
#define GL_RGBA32F 0x8814
#endif
#ifndef GL_R32F
#define GL_R32F 0x822E
#endif
#ifndef GL_RG16F
#define GL_RG16F 0x822F
#endif
#ifndef GL_RED
#define GL_RED 0x1903
#endif
#ifndef GL_RG
#define GL_RG 0x8227
#endif
#ifndef GL_COLOR_ATTACHMENT1
#define GL_COLOR_ATTACHMENT1 0x8CE1
#endif
#ifndef GL_COLOR_ATTACHMENT2
#define GL_COLOR_ATTACHMENT2 0x8CE2
#endif
#ifndef GL_COLOR_ATTACHMENT3
#define GL_COLOR_ATTACHMENT3 0x8CE3
#endif
#ifndef GL_PIXEL_PACK_BUFFER
#define GL_PIXEL_PACK_BUFFER 0x88EB
#endif
#ifndef GL_STREAM_READ
#define GL_STREAM_READ 0x88E1
#endif
#ifndef GL_MAP_READ_BIT
#define GL_MAP_READ_BIT 0x0001
#endif
#ifndef GL_READ_FRAMEBUFFER
#define GL_READ_FRAMEBUFFER 0x8CA8
#endif
#ifndef GL_READ_BUFFER
#define GL_READ_BUFFER 0x0C02
#endif
#ifndef GL_NUM_PROGRAM_BINARY_FORMATS
#define GL_NUM_PROGRAM_BINARY_FORMATS 0x87FE
#endif
#ifndef GL_PROGRAM_BINARY_LENGTH
#define GL_PROGRAM_BINARY_LENGTH 0x8741
#endif
#ifndef GL_COMPUTE_SHADER
#define GL_COMPUTE_SHADER 0x91B9
#endif
#ifndef GL_SHADER_STORAGE_BUFFER
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#endif
#ifndef GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT
#define GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT 0x00000001u
#endif
#ifndef GL_SHADER_STORAGE_BARRIER_BIT
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000u
#endif
#ifndef GL_BUFFER_UPDATE_BARRIER_BIT
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200u
#endif

#define GLISP_MAX_TEX_UNITS    8u
#define GLISP_MAX_DIM          16384u
#define GLISP_MAX_PROGS        64u
#define GLISP_MAX_CACHED_UNIFS 32u
#define GLISP_MAX_TARGETS      64u
#define GLISP_MAX_MRT          4u

/* Dynamically resolved GLES 3.0 & EGL extension entrypoints (zero hard link deps). */
typedef void (GL_APIENTRY *pfn_glDrawBuffers)(GLsizei n, const GLenum *bufs);
typedef void (GL_APIENTRY *pfn_glReadBuffer)(GLenum mode);
typedef void *(GL_APIENTRY *pfn_glMapBufferRange)(GLenum target, GLintptr offset,
                                                  GLsizeiptr length, GLbitfield access);
typedef GLboolean (GL_APIENTRY *pfn_glUnmapBuffer)(GLenum target);
typedef void (GL_APIENTRY *pfn_glGetProgramBinary)(GLuint program, GLsizei bufSize,
                                                   GLsizei *length, GLenum *binaryFormat,
                                                   void *binary);
typedef void (GL_APIENTRY *pfn_glProgramBinary)(GLuint program, GLenum binaryFormat,
                                                const void *binary, GLsizei length);
typedef void (GL_APIENTRY *pfn_glUniform1ui)(GLint location, GLuint v0);
typedef void (GL_APIENTRY *pfn_glUniform2ui)(GLint location, GLuint v0, GLuint v1);
typedef void (GL_APIENTRY *pfn_glUniform3ui)(GLint location, GLuint v0, GLuint v1, GLuint v2);
typedef void (GL_APIENTRY *pfn_glUniform4ui)(GLint location, GLuint v0, GLuint v1, GLuint v2, GLuint v3);
typedef void (GL_APIENTRY *pfn_glGenVertexArrays)(GLsizei n, GLuint *arrays);
typedef void (GL_APIENTRY *pfn_glDeleteVertexArrays)(GLsizei n, const GLuint *arrays);
typedef void (GL_APIENTRY *pfn_glBindVertexArray)(GLuint array);
typedef void (GL_APIENTRY *pfn_glVertexAttribDivisor)(GLuint index, GLuint divisor);
typedef void (GL_APIENTRY *pfn_glDrawArraysInstanced)(GLenum mode, GLint first, GLsizei count, GLsizei instancecount);
typedef void (GL_APIENTRY *pfn_glDispatchCompute)(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z);
typedef void (GL_APIENTRY *pfn_glMemoryBarrier)(GLbitfield barriers);
typedef void (GL_APIENTRY *pfn_glBindBufferBase)(GLenum target, GLuint index, GLuint buffer);

typedef EGLImageKHR (EGLAPIENTRY *pfn_eglCreateImageKHR)(EGLDisplay dpy, EGLContext ctx,
                                                         EGLenum target, EGLClientBuffer buffer,
                                                         const EGLint *attrib_list);
typedef EGLBoolean (EGLAPIENTRY *pfn_eglDestroyImageKHR)(EGLDisplay dpy, EGLImageKHR image);
typedef EGLBoolean (EGLAPIENTRY *pfn_eglExportDMABUFImageQueryMESA)(EGLDisplay dpy,
                                                                    EGLImageKHR image,
                                                                    int *fourcc,
                                                                    int *num_planes,
                                                                    EGLuint64KHR *modifiers);
typedef EGLBoolean (EGLAPIENTRY *pfn_eglExportDMABUFImageMESA)(EGLDisplay dpy,
                                                               EGLImageKHR image,
                                                               int *fds,
                                                               EGLint *strides,
                                                               EGLint *offsets);

/* Fullscreen triangle in NDC:
 * (-1,-1) -> v_uv(0,0) top-left row 0; (3,-1) -> (2,0); (-1,3) -> (0,2). */
static const float k_fullscreen_tri[6] = {
    -1.0f, -1.0f,
     3.0f, -1.0f,
    -1.0f,  3.0f,
};

static const char k_vert_es300[] =
    "#version 300 es\n"
    "layout(location = 0) in vec2 a_pos;\n"
    "out vec2 v_uv;\n"
    "void main() {\n"
    "    v_uv = a_pos * 0.5 + 0.5;\n"
    "    gl_Position = vec4(a_pos, 0.0, 1.0);\n"
    "}\n";

static const char k_vert_es100[] =
    "#version 100\n"
    "attribute vec2 a_pos;\n"
    "varying vec2 v_uv;\n"
    "void main() {\n"
    "    v_uv = a_pos * 0.5 + 0.5;\n"
    "    gl_Position = vec4(a_pos, 0.0, 1.0);\n"
    "}\n";

typedef struct glisp_unif_entry {
    const char *ptr_hint;
    char        name[64];
    GLint       loc;
} glisp_unif_entry_t;

typedef struct glisp_prog_cache {
    GLuint             prog;
    GLint              u_resolution;
    GLint              u_time;
    GLint              u_scale;
    uint32_t           n_unifs;
    glisp_unif_entry_t unifs[GLISP_MAX_CACHED_UNIFS];
} glisp_prog_cache_t;

typedef struct glisp_fbo_target {
    bool     in_use;
    GLuint   fbo;
    GLuint   tex[GLISP_MAX_MRT];
    uint32_t num_attachments;
    uint32_t width;
    uint32_t height;
    uint32_t format;
    bool     mipmaps;
    /* Lazily allocated double-buffered PBO ring for async non-stalling readback. */
    GLuint   pbos[2];
    uint32_t pbo_idx;
    bool     pbo_primed;
} glisp_fbo_target_t;

typedef struct glisp_saved_state {
    fenv_t     fenv;
    EGLDisplay dpy;
    EGLSurface draw;
    EGLSurface read;
    EGLContext ctx;
} glisp_saved_state_t;

struct glisp_egl_ctx {
    pthread_mutex_t    lock;
    EGLDisplay         dpy;
    EGLContext         egl_ctx;
    EGLSurface         surf;
    bool               owns_display;
    bool               is_gles3;
    bool               is_gles31;
    bool               has_float_targets;
    bool               has_half_float_targets;
    bool               has_dmabuf_export;
    bool               has_program_binary;
    bool               has_instancing;
    bool               has_compute;
    char               info_str[256];

    /* Batch state (eliminates per-pass eglMakeCurrent / fegetenv overhead). */
    uint32_t            batch_depth;
    glisp_saved_state_t batch_saved;
    bool                batch_quad_bound;

    /* Dynamically resolved GLES 3.0 / 3.1 & EGL procs. */
    pfn_glDrawBuffers                  fn_draw_buffers;
    pfn_glReadBuffer                   fn_read_buffer;
    pfn_glMapBufferRange               fn_map_buffer_range;
    pfn_glUnmapBuffer                  fn_unmap_buffer;
    pfn_glGetProgramBinary             fn_get_program_binary;
    pfn_glProgramBinary                fn_program_binary;
    pfn_glUniform1ui                   fn_uniform1ui;
    pfn_glUniform2ui                   fn_uniform2ui;
    pfn_glUniform3ui                   fn_uniform3ui;
    pfn_glUniform4ui                   fn_uniform4ui;
    pfn_glGenVertexArrays              fn_gen_vaos;
    pfn_glDeleteVertexArrays           fn_delete_vaos;
    pfn_glBindVertexArray              fn_bind_vao;
    pfn_glVertexAttribDivisor          fn_attrib_divisor;
    pfn_glDrawArraysInstanced          fn_draw_instanced;
    pfn_glDispatchCompute              fn_dispatch_compute;
    pfn_glMemoryBarrier                fn_memory_barrier;
    pfn_glBindBufferBase               fn_bind_buffer_base;
    pfn_eglCreateImageKHR              fn_create_image_khr;
    pfn_eglDestroyImageKHR             fn_destroy_image_khr;
    pfn_eglExportDMABUFImageQueryMESA  fn_export_dmabuf_query;
    pfn_eglExportDMABUFImageMESA       fn_export_dmabuf;

    GLuint             quad_vbo;
    GLuint             fbo;
    GLuint             fbo_tex;
    uint32_t           fbo_w;
    uint32_t           fbo_h;

    uint8_t           *read_buf;
    size_t             read_cap;
    uint8_t           *upload_buf;
    size_t             upload_cap;

    glisp_prog_cache_t prog_cache[GLISP_MAX_PROGS];
    glisp_fbo_target_t targets[GLISP_MAX_TARGETS];
};

static void write_err(char *buf, uint32_t cap, const char *msg) {
    if (!buf || cap == 0) return;
    snprintf(buf, cap, "%s", msg ? msg : "");
}

static bool has_ext(const char *exts, const char *needle) {
    if (!exts || !needle) return false;
    size_t nlen = strlen(needle);
    const char *p = exts;
    while ((p = strstr(p, needle)) != NULL) {
        bool left_ok  = (p == exts || p[-1] == ' ');
        bool right_ok = (p[nlen] == '\0' || p[nlen] == ' ');
        if (left_ok && right_ok) return true;
        p += nlen;
    }
    return false;
}

static bool frag_wants_es300(const char *src) {
    if (!src) return false;
    const char *p = src;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (strncmp(p, "#version", 8) != 0) return false;
    p += 8;
    while (*p == ' ' || *p == '\t') p++;
    return strncmp(p, "300", 3) == 0;
}

static GLint filter_to_gl(uint32_t filter) {
    return (filter == GLISP_FILTER_NEAREST) ? GL_NEAREST : GL_LINEAR;
}

static bool resolve_tex_format(const glisp_egl_ctx_t *ctx, uint32_t fmt,
                               GLint *out_internal, GLenum *out_format, GLenum *out_type) {
    switch (fmt) {
    case GLISP_FMT_RGBA8:
        *out_internal = ctx->is_gles3 ? GL_RGBA8 : GL_RGBA;
        *out_format   = GL_RGBA;
        *out_type     = GL_UNSIGNED_BYTE;
        return true;
    case GLISP_FMT_RGBA16F:
        if (!ctx->is_gles3) return false;
        *out_internal = GL_RGBA16F;
        *out_format   = GL_RGBA;
        *out_type     = GL_FLOAT;
        return true;
    case GLISP_FMT_RGBA32F:
        if (!ctx->is_gles3) return false;
        *out_internal = GL_RGBA32F;
        *out_format   = GL_RGBA;
        *out_type     = GL_FLOAT;
        return true;
    case GLISP_FMT_R32F:
        if (!ctx->is_gles3) return false;
        *out_internal = GL_R32F;
        *out_format   = GL_RED;
        *out_type     = GL_FLOAT;
        return true;
    case GLISP_FMT_RG16F:
        if (!ctx->is_gles3) return false;
        *out_internal = GL_RG16F;
        *out_format   = GL_RG;
        *out_type     = GL_FLOAT;
        return true;
    default:
        return false;
    }
}

/* Guard SBCL's MXCSR floating-point traps and caller's EGL binding around every EGL/GL call. */
static void save_caller_state(glisp_saved_state_t *st) {
    fegetenv(&st->fenv);
    fesetenv(FE_DFL_ENV);
    st->dpy  = eglGetCurrentDisplay();
    st->draw = eglGetCurrentSurface(EGL_DRAW);
    st->read = eglGetCurrentSurface(EGL_READ);
    st->ctx  = eglGetCurrentContext();
}

static void restore_caller_state(EGLDisplay target_dpy, const glisp_saved_state_t *st) {
    if (st->dpy != EGL_NO_DISPLAY && st->ctx != EGL_NO_CONTEXT) {
        eglMakeCurrent(st->dpy, st->draw, st->read, st->ctx);
    } else if (target_dpy != EGL_NO_DISPLAY) {
        eglMakeCurrent(target_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    }
    feclearexcept(FE_ALL_EXCEPT);
    fesetenv(&st->fenv);
}

static bool egl_enter(glisp_egl_ctx_t *ctx, glisp_saved_state_t *st) {
    if (ctx->batch_depth > 0) {
        return true;
    }
    save_caller_state(st);
    if (eglMakeCurrent(ctx->dpy, ctx->surf, ctx->surf, ctx->egl_ctx) != EGL_TRUE) {
        restore_caller_state(ctx->dpy, st);
        return false;
    }
    return true;
}

static void egl_leave(glisp_egl_ctx_t *ctx, const glisp_saved_state_t *st) {
    if (ctx->batch_depth > 0) {
        return;
    }
    restore_caller_state(ctx->dpy, st);
}

/* --------------------------------------------------------------------------
 * Uniform Location Cache (avoids per-frame glGetUniformLocation driver stalls)
 * -------------------------------------------------------------------------- */
static glisp_prog_cache_t *prog_cache_find(glisp_egl_ctx_t *ctx, GLuint prog) {
    if (prog == 0) return NULL;
    for (uint32_t i = 0; i < GLISP_MAX_PROGS; i++) {
        if (ctx->prog_cache[i].prog == prog) return &ctx->prog_cache[i];
    }
    return NULL;
}

static void prog_cache_register(glisp_egl_ctx_t *ctx, GLuint prog) {
    if (prog == 0) return;
    glisp_prog_cache_t *slot = prog_cache_find(ctx, prog);
    if (!slot) {
        for (uint32_t i = 0; i < GLISP_MAX_PROGS; i++) {
            if (ctx->prog_cache[i].prog == 0) {
                slot = &ctx->prog_cache[i];
                break;
            }
        }
    }
    if (!slot) return;
    memset(slot, 0, sizeof(*slot));
    slot->prog = prog;
    slot->u_resolution = glGetUniformLocation(prog, "u_resolution");
    slot->u_time       = glGetUniformLocation(prog, "u_time");
    slot->u_scale      = glGetUniformLocation(prog, "u_scale");
}

static void prog_cache_remove(glisp_egl_ctx_t *ctx, GLuint prog) {
    glisp_prog_cache_t *slot = prog_cache_find(ctx, prog);
    if (slot) memset(slot, 0, sizeof(*slot));
}

static GLint prog_get_unif_loc(glisp_prog_cache_t *pc, GLuint prog, const char *name) {
    if (!name || !name[0]) return -1;
    if (pc) {
        for (uint32_t i = 0; i < pc->n_unifs; i++) {
            if (pc->unifs[i].ptr_hint == name) return pc->unifs[i].loc;
        }
        for (uint32_t i = 0; i < pc->n_unifs; i++) {
            if (strcmp(pc->unifs[i].name, name) == 0) {
                pc->unifs[i].ptr_hint = name;
                return pc->unifs[i].loc;
            }
        }
        GLint loc = glGetUniformLocation(prog, name);
        if (pc->n_unifs < GLISP_MAX_CACHED_UNIFS) {
            glisp_unif_entry_t *e = &pc->unifs[pc->n_unifs++];
            e->ptr_hint = name;
            snprintf(e->name, sizeof(e->name), "%s", name);
            e->loc = loc;
        }
        return loc;
    }
    return glGetUniformLocation(prog, name);
}

/* --------------------------------------------------------------------------
 * Shader Stage Compilation & Scratch Buffers
 * -------------------------------------------------------------------------- */
static GLuint compile_stage(GLenum stage, const char *src, char *err_buf, uint32_t err_cap) {
    GLuint sh = glCreateShader(stage);
    if (sh == 0) {
        write_err(err_buf, err_cap, "glCreateShader failed");
        return 0;
    }
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = GL_FALSE;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        if (err_buf && err_cap > 0) {
            GLsizei written = 0;
            glGetShaderInfoLog(sh, (GLsizei)err_cap, &written, err_buf);
            if (written == 0) {
                write_err(err_buf, err_cap,
                          stage == GL_VERTEX_SHADER ? "vertex shader compile failed"
                                                    : "fragment shader compile failed");
            }
        }
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static bool ensure_fbo(glisp_egl_ctx_t *ctx, uint32_t width, uint32_t height) {
    if (ctx->fbo != 0 && ctx->fbo_tex != 0 && ctx->fbo_w == width && ctx->fbo_h == height) {
        return true;
    }
    if (ctx->fbo == 0) {
        glGenFramebuffers(1, &ctx->fbo);
        if (ctx->fbo == 0) return false;
    }
    if (ctx->fbo_tex == 0) {
        glGenTextures(1, &ctx->fbo_tex);
        if (ctx->fbo_tex == 0) return false;
    }

    glBindTexture(GL_TEXTURE_2D, ctx->fbo_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)width, (GLsizei)height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindTexture(GL_TEXTURE_2D, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctx->fbo_tex, 0);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        ctx->fbo_w = 0;
        ctx->fbo_h = 0;
        return false;
    }
    ctx->fbo_w = width;
    ctx->fbo_h = height;
    return true;
}

static bool ensure_upload_buf(glisp_egl_ctx_t *ctx, size_t needed) {
    if (needed <= ctx->upload_cap) return true;
    uint8_t *nb = realloc(ctx->upload_buf, needed);
    if (!nb) return false;
    ctx->upload_buf = nb;
    ctx->upload_cap = needed;
    return true;
}

static bool ensure_read_buf(glisp_egl_ctx_t *ctx, size_t needed) {
    if (needed <= ctx->read_cap) return true;
    uint8_t *nb = realloc(ctx->read_buf, needed);
    if (!nb) return false;
    ctx->read_buf = nb;
    ctx->read_cap = needed;
    return true;
}

static void swizzle_rgba_bgra_row(const uint8_t *restrict src, uint8_t *restrict dst, uint32_t width) {
    /* 32-bit little-endian R<->B swap (auto-vectorizes to SSE/AVX/NEON shuffle at -O2). */
    for (uint32_t x = 0; x < width; x++) {
        uint32_t px;
        memcpy(&px, src + (size_t)x * 4u, 4u);
        px = (px & 0xFF00FF00u) | ((px & 0x00FF0000u) >> 16) | ((px & 0x000000FFu) << 16);
        memcpy(dst + (size_t)x * 4u, &px, 4u);
    }
}

static void copy_rgba_to_out(const uint8_t *src_rgba, uint32_t width, uint32_t height,
                             uint8_t *out_pixels, uint32_t out_stride, bool swizzle_bgra) {
    size_t tight_stride = (size_t)width * 4u;
    if (swizzle_bgra) {
        if (out_stride == tight_stride) {
            swizzle_rgba_bgra_row(src_rgba, out_pixels, width * height);
        } else {
            for (uint32_t y = 0; y < height; y++) {
                swizzle_rgba_bgra_row(src_rgba + (size_t)y * tight_stride,
                                      out_pixels + (size_t)y * (size_t)out_stride,
                                      width);
            }
        }
    } else if (out_stride == tight_stride) {
        memcpy(out_pixels, src_rgba, tight_stride * (size_t)height);
    } else {
        for (uint32_t y = 0; y < height; y++) {
            const uint8_t *src = src_rgba + (size_t)y * tight_stride;
            uint8_t *dst = out_pixels + (size_t)y * (size_t)out_stride;
            memcpy(dst, src, tight_stride);
        }
    }
}

static const uint8_t *prepare_rgba_upload(glisp_egl_ctx_t *ctx,
                                          uint32_t width, uint32_t height,
                                          const uint8_t *pixels, uint32_t stride,
                                          bool is_bgra) {
    size_t tight_stride = (size_t)width * 4u;
    if (!is_bgra && stride == tight_stride) {
        return pixels;
    }
    size_t rgba_bytes = tight_stride * (size_t)height;
    if (!ensure_upload_buf(ctx, rgba_bytes)) return NULL;

    if (is_bgra) {
        for (uint32_t y = 0; y < height; y++) {
            swizzle_rgba_bgra_row(pixels + (size_t)y * (size_t)stride,
                                  ctx->upload_buf + (size_t)y * tight_stride,
                                  width);
        }
    } else {
        for (uint32_t y = 0; y < height; y++) {
            const uint8_t *src = pixels + (size_t)y * (size_t)stride;
            uint8_t *dst = ctx->upload_buf + (size_t)y * tight_stride;
            memcpy(dst, src, tight_stride);
        }
    }
    return ctx->upload_buf;
}

static uint32_t bind_program_uniforms(glisp_egl_ctx_t *ctx, GLuint prog,
                                      uint32_t width, uint32_t height,
                                      float time_sec, float scale,
                                      const glisp_uniform_t *uniforms,
                                      uint32_t uniform_count) {
    glisp_prog_cache_t *pc = prog_cache_find(ctx, prog);
    GLint loc_res   = pc ? pc->u_resolution : glGetUniformLocation(prog, "u_resolution");
    GLint loc_time  = pc ? pc->u_time       : glGetUniformLocation(prog, "u_time");
    GLint loc_scale = pc ? pc->u_scale      : glGetUniformLocation(prog, "u_scale");
    if (loc_res >= 0)   glUniform2f(loc_res, (float)width, (float)height);
    if (loc_time >= 0)  glUniform1f(loc_time, time_sec);
    if (loc_scale >= 0) glUniform1f(loc_scale, scale);

    uint32_t tex_unit = 0;
    for (uint32_t i = 0; i < uniform_count; i++) {
        const glisp_uniform_t *u = &uniforms[i];
        if (!u->name || !u->name[0]) continue;
        GLint loc = prog_get_unif_loc(pc, prog, u->name);
        if (loc < 0) continue;
        switch (u->kind) {
        case GLISP_UNIFORM_FLOAT:
            glUniform1f(loc, u->v.f[0]);
            break;
        case GLISP_UNIFORM_INT:
        case GLISP_UNIFORM_BOOL:
            glUniform1i(loc, u->v.i[0]);
            break;
        case GLISP_UNIFORM_VEC2:
            glUniform2f(loc, u->v.f[0], u->v.f[1]);
            break;
        case GLISP_UNIFORM_VEC3:
            glUniform3f(loc, u->v.f[0], u->v.f[1], u->v.f[2]);
            break;
        case GLISP_UNIFORM_VEC4:
            glUniform4f(loc, u->v.f[0], u->v.f[1], u->v.f[2], u->v.f[3]);
            break;
        case GLISP_UNIFORM_IVEC2:
            glUniform2i(loc, u->v.i[0], u->v.i[1]);
            break;
        case GLISP_UNIFORM_IVEC3:
            glUniform3i(loc, u->v.i[0], u->v.i[1], u->v.i[2]);
            break;
        case GLISP_UNIFORM_IVEC4:
            glUniform4i(loc, u->v.i[0], u->v.i[1], u->v.i[2], u->v.i[3]);
            break;
        case GLISP_UNIFORM_UINT:
            if (ctx->fn_uniform1ui) ctx->fn_uniform1ui(loc, u->v.u[0]);
            break;
        case GLISP_UNIFORM_UVEC2:
            if (ctx->fn_uniform2ui) ctx->fn_uniform2ui(loc, u->v.u[0], u->v.u[1]);
            break;
        case GLISP_UNIFORM_UVEC3:
            if (ctx->fn_uniform3ui) ctx->fn_uniform3ui(loc, u->v.u[0], u->v.u[1], u->v.u[2]);
            break;
        case GLISP_UNIFORM_UVEC4:
            if (ctx->fn_uniform4ui) ctx->fn_uniform4ui(loc, u->v.u[0], u->v.u[1], u->v.u[2], u->v.u[3]);
            break;
        case GLISP_UNIFORM_TEX:
            if (tex_unit < GLISP_MAX_TEX_UNITS && u->v.tex_handle != 0) {
                glActiveTexture((GLenum)(GL_TEXTURE0 + tex_unit));
                glBindTexture(GL_TEXTURE_2D, (GLuint)u->v.tex_handle);
                glUniform1i(loc, (GLint)tex_unit);
                tex_unit++;
            }
            break;
        default:
            break;
        }
    }
    return tex_unit;
}

static void draw_program_into_bound_fbo(glisp_egl_ctx_t *ctx, GLuint prog,
                                        uint32_t width, uint32_t height,
                                        float time_sec, float scale,
                                        const glisp_uniform_t *uniforms,
                                        uint32_t uniform_count) {
    glViewport(0, 0, (GLsizei)width, (GLsizei)height);
    if (ctx->batch_depth == 0 || !ctx->batch_quad_bound) {
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_DEPTH_TEST);
    }

    glUseProgram(prog);
    uint32_t tex_unit = bind_program_uniforms(ctx, prog, width, height,
                                              time_sec, scale, uniforms, uniform_count);

    if (ctx->batch_depth > 0) {
        if (!ctx->batch_quad_bound) {
            glBindBuffer(GL_ARRAY_BUFFER, ctx->quad_vbo);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)0);
            ctx->batch_quad_bound = true;
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
        for (uint32_t u = 0; u < tex_unit; u++) {
            glActiveTexture((GLenum)(GL_TEXTURE0 + u));
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        glActiveTexture(GL_TEXTURE0);
    } else {
        glBindBuffer(GL_ARRAY_BUFFER, ctx->quad_vbo);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDisableVertexAttribArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        for (uint32_t u = 0; u < tex_unit; u++) {
            glActiveTexture((GLenum)(GL_TEXTURE0 + u));
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(0);
    }
}

static void readback_bound_fbo(glisp_egl_ctx_t *ctx, uint32_t width, uint32_t height,
                               uint8_t *out_pixels, uint32_t out_stride, bool swizzle_bgra) {
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    if (!swizzle_bgra && out_stride == width * 4u) {
        glReadPixels(0, 0, (GLsizei)width, (GLsizei)height, GL_RGBA, GL_UNSIGNED_BYTE, out_pixels);
        return;
    }
    glReadPixels(0, 0, (GLsizei)width, (GLsizei)height, GL_RGBA, GL_UNSIGNED_BYTE, ctx->read_buf);
    copy_rgba_to_out(ctx->read_buf, width, height, out_pixels, out_stride, swizzle_bgra);
}

/* --------------------------------------------------------------------------
 * Context Lifecycle & Capability Info
 * -------------------------------------------------------------------------- */
glisp_egl_ctx_t *glisp_egl_create(char *err_buf, uint32_t err_cap) {
    glisp_saved_state_t saved;
    save_caller_state(&saved);

    glisp_egl_ctx_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        restore_caller_state(EGL_NO_DISPLAY, &saved);
        write_err(err_buf, err_cap, "Out of memory allocating glisp EGL context");
        return NULL;
    }

    pthread_mutexattr_t mattr;
    pthread_mutexattr_init(&mattr);
    pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&ctx->lock, &mattr);
    pthread_mutexattr_destroy(&mattr);

    ctx->dpy = EGL_NO_DISPLAY;
    ctx->egl_ctx = EGL_NO_CONTEXT;
    ctx->surf = EGL_NO_SURFACE;

    ctx->dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    if (ctx->dpy != EGL_NO_DISPLAY) {
        ctx->owns_display = true;
    } else {
        ctx->dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        ctx->owns_display = false;
    }
    if (ctx->dpy == EGL_NO_DISPLAY) {
        write_err(err_buf, err_cap, "eglGetPlatformDisplay(SURFACELESS_MESA) and eglGetDisplay failed");
        goto fail;
    }

    EGLint major = 0, minor = 0;
    if (eglInitialize(ctx->dpy, &major, &minor) != EGL_TRUE) {
        write_err(err_buf, err_cap, "eglInitialize failed");
        goto fail;
    }
    if (eglBindAPI(EGL_OPENGL_ES_API) != EGL_TRUE) {
        write_err(err_buf, err_cap, "eglBindAPI(EGL_OPENGL_ES_API) failed");
        goto fail;
    }

    static const EGLint cfg_es3[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    static const EGLint cfg_es2[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    static const EGLint ctx_es3[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 0,
        EGL_NONE
    };
    static const EGLint ctx_es2[] = {
        EGL_CONTEXT_CLIENT_VERSION, 2,
        EGL_NONE
    };

    EGLConfig chosen_cfg = NULL;
    EGLint num_cfg = 0;
    if (eglChooseConfig(ctx->dpy, cfg_es3, &chosen_cfg, 1, &num_cfg) == EGL_TRUE && num_cfg > 0) {
        ctx->egl_ctx = eglCreateContext(ctx->dpy, chosen_cfg, EGL_NO_CONTEXT, ctx_es3);
    }
    if (ctx->egl_ctx == EGL_NO_CONTEXT) {
        ctx->egl_ctx = eglCreateContext(ctx->dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_es3);
    }
    if (ctx->egl_ctx == EGL_NO_CONTEXT) {
        num_cfg = 0;
        if (eglChooseConfig(ctx->dpy, cfg_es2, &chosen_cfg, 1, &num_cfg) == EGL_TRUE && num_cfg > 0) {
            ctx->egl_ctx = eglCreateContext(ctx->dpy, chosen_cfg, EGL_NO_CONTEXT, ctx_es2);
        }
        if (ctx->egl_ctx == EGL_NO_CONTEXT) {
            ctx->egl_ctx = eglCreateContext(ctx->dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_es2);
        }
    }
    if (ctx->egl_ctx == EGL_NO_CONTEXT) {
        write_err(err_buf, err_cap, "eglCreateContext failed for GLES 3.0 and GLES 2.0");
        goto fail;
    }

    if (eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx) != EGL_TRUE) {
        if (num_cfg > 0 && chosen_cfg != NULL) {
            static const EGLint pb_attr[] = {
                EGL_WIDTH, 1,
                EGL_HEIGHT, 1,
                EGL_NONE
            };
            ctx->surf = eglCreatePbufferSurface(ctx->dpy, chosen_cfg, pb_attr);
            if (ctx->surf == EGL_NO_SURFACE ||
                eglMakeCurrent(ctx->dpy, ctx->surf, ctx->surf, ctx->egl_ctx) != EGL_TRUE) {
                write_err(err_buf, err_cap, "eglMakeCurrent failed (surfaceless and pbuffer)");
                goto fail;
            }
        } else {
            write_err(err_buf, err_cap, "eglMakeCurrent(surfaceless) failed");
            goto fail;
        }
    }

    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *version  = (const char *)glGetString(GL_VERSION);
    const char *gl_exts  = (const char *)glGetString(GL_EXTENSIONS);
    const char *egl_exts = eglQueryString(ctx->dpy, EGL_EXTENSIONS);
    snprintf(ctx->info_str, sizeof(ctx->info_str), "%s | %s",
             renderer ? renderer : "unknown-renderer",
             version  ? version  : "unknown-version");
    ctx->is_gles3 = (version != NULL && strstr(version, "OpenGL ES 3.") != NULL);
    ctx->is_gles31 = (version != NULL &&
                      (strstr(version, "OpenGL ES 3.1") != NULL ||
                       strstr(version, "OpenGL ES 3.2") != NULL));

    /* Resolve GLES 3.0 / 3.1 and EGL extension entrypoints dynamically. */
    if (ctx->is_gles3) {
        ctx->fn_draw_buffers       = (pfn_glDrawBuffers)eglGetProcAddress("glDrawBuffers");
        ctx->fn_read_buffer        = (pfn_glReadBuffer)eglGetProcAddress("glReadBuffer");
        ctx->fn_map_buffer_range   = (pfn_glMapBufferRange)eglGetProcAddress("glMapBufferRange");
        ctx->fn_unmap_buffer       = (pfn_glUnmapBuffer)eglGetProcAddress("glUnmapBuffer");
        ctx->fn_get_program_binary = (pfn_glGetProgramBinary)eglGetProcAddress("glGetProgramBinary");
        ctx->fn_program_binary     = (pfn_glProgramBinary)eglGetProcAddress("glProgramBinary");
        ctx->fn_uniform1ui         = (pfn_glUniform1ui)eglGetProcAddress("glUniform1ui");
        ctx->fn_uniform2ui         = (pfn_glUniform2ui)eglGetProcAddress("glUniform2ui");
        ctx->fn_uniform3ui         = (pfn_glUniform3ui)eglGetProcAddress("glUniform3ui");
        ctx->fn_uniform4ui         = (pfn_glUniform4ui)eglGetProcAddress("glUniform4ui");
        ctx->fn_gen_vaos           = (pfn_glGenVertexArrays)eglGetProcAddress("glGenVertexArrays");
        ctx->fn_delete_vaos        = (pfn_glDeleteVertexArrays)eglGetProcAddress("glDeleteVertexArrays");
        ctx->fn_bind_vao           = (pfn_glBindVertexArray)eglGetProcAddress("glBindVertexArray");
        ctx->fn_attrib_divisor     = (pfn_glVertexAttribDivisor)eglGetProcAddress("glVertexAttribDivisor");
        ctx->fn_draw_instanced     = (pfn_glDrawArraysInstanced)eglGetProcAddress("glDrawArraysInstanced");
        ctx->has_instancing = (ctx->fn_gen_vaos && ctx->fn_delete_vaos && ctx->fn_bind_vao &&
                               ctx->fn_attrib_divisor && ctx->fn_draw_instanced);
    }
    if (ctx->is_gles31) {
        ctx->fn_dispatch_compute = (pfn_glDispatchCompute)eglGetProcAddress("glDispatchCompute");
        ctx->fn_memory_barrier   = (pfn_glMemoryBarrier)eglGetProcAddress("glMemoryBarrier");
        ctx->fn_bind_buffer_base = (pfn_glBindBufferBase)eglGetProcAddress("glBindBufferBase");
        ctx->has_compute = (ctx->fn_dispatch_compute && ctx->fn_memory_barrier &&
                            ctx->fn_bind_buffer_base);
    }

    ctx->has_float_targets = ctx->is_gles3 && has_ext(gl_exts, "GL_EXT_color_buffer_float");
    ctx->has_half_float_targets = ctx->is_gles3 &&
        (ctx->has_float_targets || has_ext(gl_exts, "GL_EXT_color_buffer_half_float"));

    if (ctx->fn_get_program_binary && ctx->fn_program_binary) {
        GLint n_fmts = 0;
        glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &n_fmts);
        ctx->has_program_binary = (n_fmts > 0);
    }

    if (has_ext(egl_exts, "EGL_MESA_image_dma_buf_export") &&
        has_ext(egl_exts, "EGL_KHR_gl_texture_2D_image")) {
        ctx->fn_create_image_khr    = (pfn_eglCreateImageKHR)eglGetProcAddress("eglCreateImageKHR");
        ctx->fn_destroy_image_khr   = (pfn_eglDestroyImageKHR)eglGetProcAddress("eglDestroyImageKHR");
        ctx->fn_export_dmabuf_query = (pfn_eglExportDMABUFImageQueryMESA)
            eglGetProcAddress("eglExportDMABUFImageQueryMESA");
        ctx->fn_export_dmabuf       = (pfn_eglExportDMABUFImageMESA)
            eglGetProcAddress("eglExportDMABUFImageMESA");
        ctx->has_dmabuf_export = (ctx->fn_create_image_khr && ctx->fn_destroy_image_khr &&
                                  ctx->fn_export_dmabuf_query && ctx->fn_export_dmabuf);
    }

    glGenBuffers(1, &ctx->quad_vbo);
    if (ctx->quad_vbo == 0) {
        write_err(err_buf, err_cap, "glGenBuffers failed for fullscreen triangle VBO");
        goto fail;
    }
    glBindBuffer(GL_ARRAY_BUFFER, ctx->quad_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(k_fullscreen_tri), k_fullscreen_tri, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    restore_caller_state(ctx->dpy, &saved);
    write_err(err_buf, err_cap, "");
    return ctx;

fail:
    if (ctx->quad_vbo != 0) {
        glDeleteBuffers(1, &ctx->quad_vbo);
        ctx->quad_vbo = 0;
    }
    restore_caller_state(ctx->dpy, &saved);
    if (ctx->surf != EGL_NO_SURFACE) eglDestroySurface(ctx->dpy, ctx->surf);
    if (ctx->egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(ctx->dpy, ctx->egl_ctx);
    if (ctx->dpy != EGL_NO_DISPLAY && ctx->owns_display) eglTerminate(ctx->dpy);
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
    return NULL;
}

void glisp_egl_destroy(glisp_egl_ctx_t *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    ctx->batch_depth = 0;
    ctx->batch_quad_bound = false;
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        for (uint32_t i = 0; i < GLISP_MAX_TARGETS; i++) {
            if (ctx->targets[i].in_use) {
                if (ctx->targets[i].pbos[0] || ctx->targets[i].pbos[1]) {
                    glDeleteBuffers(2, ctx->targets[i].pbos);
                }
                if (ctx->targets[i].fbo != 0) glDeleteFramebuffers(1, &ctx->targets[i].fbo);
                for (uint32_t a = 0; a < ctx->targets[i].num_attachments; a++) {
                    if (ctx->targets[i].tex[a] != 0) {
                        glDeleteTextures(1, &ctx->targets[i].tex[a]);
                    }
                }
                memset(&ctx->targets[i], 0, sizeof(ctx->targets[i]));
            }
        }
        if (ctx->fbo != 0) {
            glDeleteFramebuffers(1, &ctx->fbo);
            ctx->fbo = 0;
        }
        if (ctx->fbo_tex != 0) {
            glDeleteTextures(1, &ctx->fbo_tex);
            ctx->fbo_tex = 0;
        }
        if (ctx->quad_vbo != 0) {
            glDeleteBuffers(1, &ctx->quad_vbo);
            ctx->quad_vbo = 0;
        }
        egl_leave(ctx, &saved);
    }

    save_caller_state(&saved);
    if (ctx->surf != EGL_NO_SURFACE) {
        eglDestroySurface(ctx->dpy, ctx->surf);
        ctx->surf = EGL_NO_SURFACE;
    }
    if (ctx->egl_ctx != EGL_NO_CONTEXT) {
        eglDestroyContext(ctx->dpy, ctx->egl_ctx);
        ctx->egl_ctx = EGL_NO_CONTEXT;
    }
    if (ctx->dpy != EGL_NO_DISPLAY && ctx->owns_display) {
        eglTerminate(ctx->dpy);
    }
    ctx->dpy = EGL_NO_DISPLAY;
    restore_caller_state(EGL_NO_DISPLAY, &saved);

    free(ctx->read_buf);
    ctx->read_buf = NULL;
    ctx->read_cap = 0;
    free(ctx->upload_buf);
    ctx->upload_buf = NULL;
    ctx->upload_cap = 0;
    pthread_mutex_unlock(&ctx->lock);
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

int glisp_egl_info(glisp_egl_ctx_t *ctx, char *out_buf, uint32_t cap) {
    if (!ctx || !out_buf || cap == 0) return -1;
    pthread_mutex_lock(&ctx->lock);
    int n = snprintf(out_buf, cap, "%s", ctx->info_str);
    pthread_mutex_unlock(&ctx->lock);
    if (n < 0) return -1;
    return (uint32_t)n < cap ? n : (int)(cap - 1u);
}

int glisp_egl_is_gles3(glisp_egl_ctx_t *ctx) {
    return (ctx && ctx->is_gles3) ? 1 : 0;
}

int glisp_egl_has_float_targets(glisp_egl_ctx_t *ctx) {
    return (ctx && (ctx->has_float_targets || ctx->has_half_float_targets)) ? 1 : 0;
}

int glisp_egl_has_dmabuf_export(glisp_egl_ctx_t *ctx) {
    return (ctx && ctx->has_dmabuf_export) ? 1 : 0;
}

int glisp_egl_has_program_binary(glisp_egl_ctx_t *ctx) {
    return (ctx && ctx->has_program_binary) ? 1 : 0;
}

int glisp_egl_has_instancing(glisp_egl_ctx_t *ctx) {
    return (ctx && ctx->has_instancing) ? 1 : 0;
}

int glisp_egl_has_compute(glisp_egl_ctx_t *ctx) {
    return (ctx && ctx->has_compute) ? 1 : 0;
}

/* --------------------------------------------------------------------------
 * Nestable Batch Execution Scope
 * -------------------------------------------------------------------------- */
int glisp_egl_begin_batch(glisp_egl_ctx_t *ctx) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->batch_depth == 0) {
        save_caller_state(&ctx->batch_saved);
        if (eglMakeCurrent(ctx->dpy, ctx->surf, ctx->surf, ctx->egl_ctx) != EGL_TRUE) {
            restore_caller_state(ctx->dpy, &ctx->batch_saved);
            pthread_mutex_unlock(&ctx->lock);
            return -1;
        }
        ctx->batch_quad_bound = false;
    }
    ctx->batch_depth++;
    return 0;
}

void glisp_egl_end_batch(glisp_egl_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->batch_depth == 0) return;
    ctx->batch_depth--;
    if (ctx->batch_depth == 0) {
        if (ctx->batch_quad_bound) {
            glDisableVertexAttribArray(0);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            ctx->batch_quad_bound = false;
        }
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        restore_caller_state(ctx->dpy, &ctx->batch_saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

/* --------------------------------------------------------------------------
 * Shader Compilation, Program Binary Cache & Destruction
 * -------------------------------------------------------------------------- */
uint32_t glisp_egl_compile(glisp_egl_ctx_t *ctx, const char *frag_glsl,
                           char *err_buf, uint32_t err_cap) {
    if (!ctx) {
        write_err(err_buf, err_cap, "NULL glisp EGL context");
        return 0;
    }
    if (!frag_glsl || !frag_glsl[0]) {
        write_err(err_buf, err_cap, "Empty fragment shader source");
        return 0;
    }

    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (!egl_enter(ctx, &saved)) {
        pthread_mutex_unlock(&ctx->lock);
        write_err(err_buf, err_cap, "eglMakeCurrent failed");
        return 0;
    }

    const char *vert_src = frag_wants_es300(frag_glsl) ? k_vert_es300 : k_vert_es100;
    GLuint vs = compile_stage(GL_VERTEX_SHADER, vert_src, err_buf, err_cap);
    GLuint fs = 0;
    GLuint prog = 0;

    if (vs != 0) {
        fs = compile_stage(GL_FRAGMENT_SHADER, frag_glsl, err_buf, err_cap);
    }
    if (vs != 0 && fs != 0) {
        prog = glCreateProgram();
        if (prog == 0) {
            write_err(err_buf, err_cap, "glCreateProgram failed");
        } else {
            glAttachShader(prog, vs);
            glAttachShader(prog, fs);
            glBindAttribLocation(prog, 0, "a_pos");
            glLinkProgram(prog);
            GLint linked = GL_FALSE;
            glGetProgramiv(prog, GL_LINK_STATUS, &linked);
            if (linked != GL_TRUE) {
                if (err_buf && err_cap > 0) {
                    GLsizei written = 0;
                    glGetProgramInfoLog(prog, (GLsizei)err_cap, &written, err_buf);
                    if (written == 0) {
                        write_err(err_buf, err_cap, "shader program link failed");
                    }
                }
                glDeleteProgram(prog);
                prog = 0;
            } else {
                prog_cache_register(ctx, prog);
                write_err(err_buf, err_cap, "");
            }
        }
    }
    if (vs != 0) glDeleteShader(vs);
    if (fs != 0) glDeleteShader(fs);

    egl_leave(ctx, &saved);
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)prog;
}

void glisp_egl_program_destroy(glisp_egl_ctx_t *ctx, uint32_t prog_id) {
    if (!ctx || prog_id == 0) return;
    pthread_mutex_lock(&ctx->lock);
    prog_cache_remove(ctx, (GLuint)prog_id);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glDeleteProgram((GLuint)prog_id);
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

int glisp_egl_get_program_binary(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                 uint32_t *out_format,
                                 uint8_t *out_buf, uint32_t buf_cap) {
    if (!ctx || prog_id == 0 || !ctx->has_program_binary || !ctx->fn_get_program_binary) {
        return -1;
    }
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLint bin_len = 0;
        glGetProgramiv((GLuint)prog_id, GL_PROGRAM_BINARY_LENGTH, &bin_len);
        if (bin_len > 0) {
            if (!out_buf || buf_cap == 0) {
                rc = (int)bin_len;
            } else if ((uint32_t)bin_len <= buf_cap) {
                GLsizei written = 0;
                GLenum fmt = 0;
                ctx->fn_get_program_binary((GLuint)prog_id, (GLsizei)buf_cap,
                                           &written, &fmt, out_buf);
                if (written > 0) {
                    if (out_format) *out_format = (uint32_t)fmt;
                    rc = (int)written;
                }
            }
        }
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

uint32_t glisp_egl_load_program_binary(glisp_egl_ctx_t *ctx, uint32_t format,
                                       const uint8_t *bin, uint32_t bin_len) {
    if (!ctx || !bin || bin_len == 0 || !ctx->has_program_binary || !ctx->fn_program_binary) {
        return 0;
    }
    GLuint prog = 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        prog = glCreateProgram();
        if (prog != 0) {
            ctx->fn_program_binary(prog, (GLenum)format, bin, (GLsizei)bin_len);
            GLint linked = GL_FALSE;
            glGetProgramiv(prog, GL_LINK_STATUS, &linked);
            if (linked == GL_TRUE) {
                prog_cache_register(ctx, prog);
            } else {
                glDeleteProgram(prog);
                prog = 0;
            }
        }
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)prog;
}

/* --------------------------------------------------------------------------
 * Reusable Textures (8-bit & Float32/Float16, In-Place glTexSubImage2D)
 * -------------------------------------------------------------------------- */
uint32_t glisp_egl_create_texture_ex(glisp_egl_ctx_t *ctx,
                                     uint32_t width, uint32_t height,
                                     uint32_t filter, uint32_t format) {
    if (!ctx || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM) {
        return 0;
    }
    GLint internal_fmt = 0;
    GLenum gl_fmt = 0, gl_type = 0;
    if (!resolve_tex_format(ctx, format, &internal_fmt, &gl_fmt, &gl_type)) {
        return 0;
    }
    GLuint tex = 0;
    GLint gl_filter = filter_to_gl(filter);
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glGenTextures(1, &tex);
        if (tex != 0) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, tex);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, gl_filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, gl_filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, (GLsizei)width, (GLsizei)height, 0,
                         gl_fmt, gl_type, NULL);
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)tex;
}

uint32_t glisp_egl_create_texture(glisp_egl_ctx_t *ctx,
                                  uint32_t width, uint32_t height,
                                  uint32_t filter) {
    return glisp_egl_create_texture_ex(ctx, width, height, filter, GLISP_FMT_RGBA8);
}

static int update_texture_internal(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                   uint32_t width, uint32_t height,
                                   const uint8_t *pixels, uint32_t stride,
                                   bool is_bgra) {
    if (!ctx || tex_id == 0 || !pixels || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM || stride < width * 4u) {
        return -1;
    }
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    const uint8_t *upload_ptr = prepare_rgba_upload(ctx, width, height, pixels, stride, is_bgra);
    if (upload_ptr) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, (GLuint)tex_id);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)width, (GLsizei)height,
                            GL_RGBA, GL_UNSIGNED_BYTE, upload_ptr);
            glBindTexture(GL_TEXTURE_2D, 0);
            egl_leave(ctx, &saved);
            rc = 0;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_update_texture_bgra(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                  uint32_t width, uint32_t height,
                                  const uint8_t *bgra_premul, uint32_t stride) {
    return update_texture_internal(ctx, tex_id, width, height, bgra_premul, stride, true);
}

int glisp_egl_update_texture_rgba(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                  uint32_t width, uint32_t height,
                                  const uint8_t *rgba, uint32_t stride) {
    return update_texture_internal(ctx, tex_id, width, height, rgba, stride, false);
}

int glisp_egl_update_texture_f32(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                 uint32_t width, uint32_t height,
                                 uint32_t format, const float *data) {
    if (!ctx || tex_id == 0 || !data || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM || format == GLISP_FMT_RGBA8) {
        return -1;
    }
    GLint internal_fmt = 0;
    GLenum gl_fmt = 0, gl_type = 0;
    if (!resolve_tex_format(ctx, format, &internal_fmt, &gl_fmt, &gl_type)) {
        return -1;
    }
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, (GLuint)tex_id);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)width, (GLsizei)height,
                        gl_fmt, GL_FLOAT, data);
        glBindTexture(GL_TEXTURE_2D, 0);
        egl_leave(ctx, &saved);
        rc = 0;
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

void glisp_egl_texture_set_filter(glisp_egl_ctx_t *ctx, uint32_t tex_id, uint32_t filter) {
    if (!ctx || tex_id == 0) return;
    GLint gl_filter = filter_to_gl(filter);
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, (GLuint)tex_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, gl_filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, gl_filter);
        glBindTexture(GL_TEXTURE_2D, 0);
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

static uint32_t upload_texture_internal(glisp_egl_ctx_t *ctx,
                                        uint32_t width, uint32_t height,
                                        const uint8_t *pixels, uint32_t stride,
                                        bool is_bgra) {
    if (!ctx || !pixels || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM || stride < width * 4u) {
        return 0;
    }
    GLuint tex = 0;
    pthread_mutex_lock(&ctx->lock);
    const uint8_t *upload_ptr = prepare_rgba_upload(ctx, width, height, pixels, stride, is_bgra);
    if (upload_ptr) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glGenTextures(1, &tex);
            if (tex != 0) {
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, tex);
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)width, (GLsizei)height, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, upload_ptr);
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            egl_leave(ctx, &saved);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)tex;
}

uint32_t glisp_egl_upload_texture_bgra(glisp_egl_ctx_t *ctx,
                                       uint32_t width, uint32_t height,
                                       const uint8_t *bgra_premul, uint32_t stride) {
    return upload_texture_internal(ctx, width, height, bgra_premul, stride, true);
}

uint32_t glisp_egl_upload_texture_rgba(glisp_egl_ctx_t *ctx,
                                       uint32_t width, uint32_t height,
                                       const uint8_t *rgba, uint32_t stride) {
    return upload_texture_internal(ctx, width, height, rgba, stride, false);
}

void glisp_egl_texture_destroy(glisp_egl_ctx_t *ctx, uint32_t tex_id) {
    if (!ctx || tex_id == 0) return;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLuint t = (GLuint)tex_id;
        glDeleteTextures(1, &t);
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

/* --------------------------------------------------------------------------
 * Explicit Offscreen FBO Targets (Float, MRT, Mipmaps, Async PBO, DMA-BUF)
 * -------------------------------------------------------------------------- */
static glisp_fbo_target_t *find_target(glisp_egl_ctx_t *ctx, uint32_t target_id) {
    if (!ctx || target_id == 0 || target_id > GLISP_MAX_TARGETS) return NULL;
    glisp_fbo_target_t *t = &ctx->targets[target_id - 1u];
    return t->in_use ? t : NULL;
}

uint32_t glisp_egl_target_create_ex(glisp_egl_ctx_t *ctx,
                                    uint32_t width, uint32_t height,
                                    uint32_t filter, uint32_t format,
                                    uint32_t mipmaps, uint32_t num_attachments) {
    if (!ctx || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM) {
        return 0;
    }
    if (num_attachments == 0) num_attachments = 1;
    if (num_attachments > GLISP_MAX_MRT) return 0;
    if (num_attachments > 1 && (!ctx->is_gles3 || !ctx->fn_draw_buffers)) return 0;

    GLint internal_fmt = 0;
    GLenum gl_fmt = 0, gl_type = 0;
    if (!resolve_tex_format(ctx, format, &internal_fmt, &gl_fmt, &gl_type)) {
        return 0;
    }
    if (format != GLISP_FMT_RGBA8) {
        bool ok_float = (format == GLISP_FMT_RGBA16F || format == GLISP_FMT_RG16F)
            ? ctx->has_half_float_targets
            : ctx->has_float_targets;
        if (!ok_float) return 0;
    }

    uint32_t out_id = 0;
    GLint gl_mag = filter_to_gl(filter);
    GLint gl_min = mipmaps
        ? (filter == GLISP_FILTER_NEAREST ? GL_NEAREST_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_LINEAR)
        : gl_mag;

    pthread_mutex_lock(&ctx->lock);
    int free_idx = -1;
    for (uint32_t i = 0; i < GLISP_MAX_TARGETS; i++) {
        if (!ctx->targets[i].in_use) {
            free_idx = (int)i;
            break;
        }
    }
    if (free_idx >= 0) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            GLuint fbo = 0;
            GLuint texs[GLISP_MAX_MRT] = {0, 0, 0, 0};
            glGenFramebuffers(1, &fbo);
            glGenTextures((GLsizei)num_attachments, texs);
            bool all_ok = (fbo != 0);
            for (uint32_t a = 0; a < num_attachments; a++) {
                if (texs[a] == 0) all_ok = false;
            }
            if (all_ok) {
                static const GLenum k_attachments[GLISP_MAX_MRT] = {
                    GL_COLOR_ATTACHMENT0,
                    GL_COLOR_ATTACHMENT1,
                    GL_COLOR_ATTACHMENT2,
                    GL_COLOR_ATTACHMENT3
                };
                glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                glActiveTexture(GL_TEXTURE0);
                for (uint32_t a = 0; a < num_attachments; a++) {
                    glBindTexture(GL_TEXTURE_2D, texs[a]);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, gl_min);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, gl_mag);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                    glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt,
                                 (GLsizei)width, (GLsizei)height, 0,
                                 gl_fmt, gl_type, NULL);
                    if (mipmaps) {
                        glGenerateMipmap(GL_TEXTURE_2D);
                    }
                    glFramebufferTexture2D(GL_FRAMEBUFFER, k_attachments[a],
                                           GL_TEXTURE_2D, texs[a], 0);
                }
                glBindTexture(GL_TEXTURE_2D, 0);
                if (num_attachments > 1 && ctx->fn_draw_buffers) {
                    ctx->fn_draw_buffers((GLsizei)num_attachments, k_attachments);
                }
                GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
                if (status == GL_FRAMEBUFFER_COMPLETE) {
                    glViewport(0, 0, (GLsizei)width, (GLsizei)height);
                    glDisable(GL_SCISSOR_TEST);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);

                    glisp_fbo_target_t *t = &ctx->targets[free_idx];
                    memset(t, 0, sizeof(*t));
                    t->in_use          = true;
                    t->fbo             = fbo;
                    t->num_attachments = num_attachments;
                    t->width           = width;
                    t->height          = height;
                    t->format          = format;
                    t->mipmaps         = (mipmaps != 0);
                    for (uint32_t a = 0; a < num_attachments; a++) {
                        t->tex[a] = texs[a];
                    }
                    out_id = (uint32_t)(free_idx + 1);
                } else {
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    glDeleteFramebuffers(1, &fbo);
                    glDeleteTextures((GLsizei)num_attachments, texs);
                }
            } else {
                if (fbo != 0) glDeleteFramebuffers(1, &fbo);
                for (uint32_t a = 0; a < num_attachments; a++) {
                    if (texs[a] != 0) glDeleteTextures(1, &texs[a]);
                }
            }
            egl_leave(ctx, &saved);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return out_id;
}

uint32_t glisp_egl_target_create(glisp_egl_ctx_t *ctx,
                                 uint32_t width, uint32_t height,
                                 uint32_t filter) {
    return glisp_egl_target_create_ex(ctx, width, height, filter, GLISP_FMT_RGBA8, 0, 1);
}

void glisp_egl_target_destroy(glisp_egl_ctx_t *ctx, uint32_t target_id) {
    if (!ctx || target_id == 0) return;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t) {
        GLuint fbo = t->fbo;
        GLuint texs[GLISP_MAX_MRT];
        GLuint pbos[2] = { t->pbos[0], t->pbos[1] };
        uint32_t n_att = t->num_attachments;
        memcpy(texs, t->tex, sizeof(texs));
        memset(t, 0, sizeof(*t));
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            if (pbos[0] || pbos[1]) glDeleteBuffers(2, pbos);
            if (fbo != 0) glDeleteFramebuffers(1, &fbo);
            for (uint32_t a = 0; a < n_att; a++) {
                if (texs[a] != 0) glDeleteTextures(1, &texs[a]);
            }
            egl_leave(ctx, &saved);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
}

uint32_t glisp_egl_target_texture_at(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                     uint32_t attachment_idx) {
    if (!ctx || target_id == 0 || attachment_idx >= GLISP_MAX_MRT) return 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    uint32_t tex = (t && attachment_idx < t->num_attachments)
        ? (uint32_t)t->tex[attachment_idx] : 0u;
    pthread_mutex_unlock(&ctx->lock);
    return tex;
}

uint32_t glisp_egl_target_texture(glisp_egl_ctx_t *ctx, uint32_t target_id) {
    return glisp_egl_target_texture_at(ctx, target_id, 0);
}

int glisp_egl_target_generate_mipmaps(glisp_egl_ctx_t *ctx, uint32_t target_id) {
    if (!ctx || target_id == 0) return -1;
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t && t->mipmaps) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glActiveTexture(GL_TEXTURE0);
            for (uint32_t a = 0; a < t->num_attachments; a++) {
                glBindTexture(GL_TEXTURE_2D, t->tex[a]);
                glGenerateMipmap(GL_TEXTURE_2D);
            }
            glBindTexture(GL_TEXTURE_2D, 0);
            egl_leave(ctx, &saved);
            rc = 0;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_target_export_dmabuf(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                   uint32_t attachment_idx,
                                   glisp_dmabuf_info_t *out_info) {
    if (!ctx || target_id == 0 || attachment_idx >= GLISP_MAX_MRT || !out_info ||
        !ctx->has_dmabuf_export) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->fd = -1;
    int rc = -1;

    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t && attachment_idx < t->num_attachments && t->tex[attachment_idx] != 0) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glFlush();
            static const EGLint img_attrs[] = {
                EGL_IMAGE_PRESERVED_KHR, EGL_TRUE,
                EGL_NONE
            };
            EGLImageKHR img = ctx->fn_create_image_khr(
                ctx->dpy, ctx->egl_ctx, EGL_GL_TEXTURE_2D_KHR,
                (EGLClientBuffer)(uintptr_t)t->tex[attachment_idx], img_attrs);
            if (img != EGL_NO_IMAGE_KHR) {
                int fourcc = 0, num_planes = 0;
                EGLuint64KHR modifiers[4] = {0, 0, 0, 0};
                if (ctx->fn_export_dmabuf_query(ctx->dpy, img, &fourcc, &num_planes, modifiers) == EGL_TRUE &&
                    num_planes >= 1) {
                    int fds[4] = {-1, -1, -1, -1};
                    EGLint strides[4] = {0, 0, 0, 0};
                    EGLint offsets[4] = {0, 0, 0, 0};
                    if (ctx->fn_export_dmabuf(ctx->dpy, img, fds, strides, offsets) == EGL_TRUE &&
                        fds[0] >= 0) {
                        out_info->fd       = fds[0];
                        out_info->fourcc   = fourcc;
                        out_info->stride   = strides[0];
                        out_info->offset   = offsets[0];
                        out_info->modifier = (uint64_t)modifiers[0];
                        out_info->width    = t->width;
                        out_info->height   = t->height;
                        rc = 0;
                    }
                }
                ctx->fn_destroy_image_khr(ctx->dpy, img);
            }
            egl_leave(ctx, &saved);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_render_to_target(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                               uint32_t target_id,
                               float time_sec, float scale,
                               const glisp_uniform_t *uniforms,
                               uint32_t uniform_count) {
    if (!ctx || prog_id == 0 || target_id == 0) return -1;
    if (uniform_count > 0 && !uniforms) return -1;

    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
            draw_program_into_bound_fbo(ctx, (GLuint)prog_id, t->width, t->height,
                                        time_sec, scale, uniforms, uniform_count);
            if (ctx->batch_depth == 0) {
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
            egl_leave(ctx, &saved);
            rc = 0;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

static int readback_target_internal(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                    uint8_t *out_pixels, uint32_t out_stride,
                                    bool swizzle_bgra) {
    if (!ctx || target_id == 0 || !out_pixels) return -1;

    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t && out_stride >= t->width * 4u) {
        size_t needed = (size_t)t->width * (size_t)t->height * 4u;
        if (ensure_read_buf(ctx, needed)) {
            glisp_saved_state_t saved;
            if (egl_enter(ctx, &saved)) {
                glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
                if (t->num_attachments > 1 && ctx->fn_read_buffer) {
                    ctx->fn_read_buffer(GL_COLOR_ATTACHMENT0);
                }
                readback_bound_fbo(ctx, t->width, t->height, out_pixels, out_stride, swizzle_bgra);
                if (ctx->batch_depth == 0) {
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                }
                egl_leave(ctx, &saved);
                rc = 0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_readback_target_bgra(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                   uint8_t *out_bgra, uint32_t out_stride) {
    return readback_target_internal(ctx, target_id, out_bgra, out_stride, true);
}

int glisp_egl_readback_target_rgba(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                   uint8_t *out_rgba, uint32_t out_stride) {
    return readback_target_internal(ctx, target_id, out_rgba, out_stride, false);
}

static int readback_target_async_internal(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                          uint8_t *out_pixels, uint32_t out_stride,
                                          bool swizzle_bgra) {
    if (!ctx || target_id == 0 || !out_pixels) return -1;
    if (!ctx->is_gles3 || !ctx->fn_map_buffer_range || !ctx->fn_unmap_buffer) {
        return readback_target_internal(ctx, target_id, out_pixels, out_stride, swizzle_bgra);
    }

    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t && out_stride >= t->width * 4u) {
        size_t bytes = (size_t)t->width * (size_t)t->height * 4u;
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            if (t->pbos[0] == 0) {
                glGenBuffers(2, t->pbos);
                for (int k = 0; k < 2; k++) {
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, t->pbos[k]);
                    glBufferData(GL_PIXEL_PACK_BUFFER, (GLsizeiptr)bytes, NULL, GL_STREAM_READ);
                }
                glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
                t->pbo_idx = 0;
                t->pbo_primed = false;
            }
            if (t->pbos[0] != 0 && t->pbos[1] != 0) {
                uint32_t cur = t->pbo_idx;
                uint32_t prev = 1u - cur;

                glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
                if (t->num_attachments > 1 && ctx->fn_read_buffer) {
                    ctx->fn_read_buffer(GL_COLOR_ATTACHMENT0);
                }
                glPixelStorei(GL_PACK_ALIGNMENT, 1);

                /* Kick async DMA pack of current frame into pbos[cur]. */
                glBindBuffer(GL_PIXEL_PACK_BUFFER, t->pbos[cur]);
                glReadPixels(0, 0, (GLsizei)t->width, (GLsizei)t->height,
                             GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);

                /* Read back the previous frame (or current frame on frame 0) from PBO. */
                uint32_t map_idx = t->pbo_primed ? prev : cur;
                glBindBuffer(GL_PIXEL_PACK_BUFFER, t->pbos[map_idx]);
                const uint8_t *mapped = (const uint8_t *)ctx->fn_map_buffer_range(
                    GL_PIXEL_PACK_BUFFER, 0, (GLsizeiptr)bytes, GL_MAP_READ_BIT);
                if (mapped) {
                    copy_rgba_to_out(mapped, t->width, t->height, out_pixels, out_stride, swizzle_bgra);
                    ctx->fn_unmap_buffer(GL_PIXEL_PACK_BUFFER);
                    rc = 0;
                }
                glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
                if (ctx->batch_depth == 0) {
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                }
                t->pbo_primed = true;
                t->pbo_idx = prev;
            }
            egl_leave(ctx, &saved);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_readback_target_async_bgra(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                         uint8_t *out_bgra, uint32_t out_stride) {
    return readback_target_async_internal(ctx, target_id, out_bgra, out_stride, true);
}

int glisp_egl_readback_target_async_rgba(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                         uint8_t *out_rgba, uint32_t out_stride) {
    return readback_target_async_internal(ctx, target_id, out_rgba, out_stride, false);
}

int glisp_egl_readback_target_f32(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                  uint32_t attachment_idx,
                                  float *out_rgba_f32, uint32_t out_floats) {
    if (!ctx || target_id == 0 || attachment_idx >= GLISP_MAX_MRT || !out_rgba_f32) {
        return -1;
    }
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t && attachment_idx < t->num_attachments &&
        out_floats >= t->width * t->height * 4u) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            static const GLenum k_attachments[GLISP_MAX_MRT] = {
                GL_COLOR_ATTACHMENT0,
                GL_COLOR_ATTACHMENT1,
                GL_COLOR_ATTACHMENT2,
                GL_COLOR_ATTACHMENT3
            };
            glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
            if (ctx->fn_read_buffer) {
                ctx->fn_read_buffer(k_attachments[attachment_idx]);
            }
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glReadPixels(0, 0, (GLsizei)t->width, (GLsizei)t->height,
                         GL_RGBA, GL_FLOAT, out_rgba_f32);
            if (ctx->fn_read_buffer && attachment_idx != 0) {
                ctx->fn_read_buffer(GL_COLOR_ATTACHMENT0);
            }
            if (ctx->batch_depth == 0) {
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
            egl_leave(ctx, &saved);
            rc = 0;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

/* --------------------------------------------------------------------------
 * Single-Pass Convenience Render + Readback
 * -------------------------------------------------------------------------- */
static int render_internal(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                           uint32_t width, uint32_t height,
                           float time_sec, float scale,
                           const glisp_uniform_t *uniforms,
                           uint32_t uniform_count,
                           uint8_t *out_pixels, uint32_t out_stride,
                           bool swizzle_bgra) {
    if (!ctx || prog_id == 0 || !out_pixels || width == 0 || height == 0 ||
        width > GLISP_MAX_DIM || height > GLISP_MAX_DIM || out_stride < width * 4u) {
        return -1;
    }
    if (uniform_count > 0 && !uniforms) return -1;

    size_t needed = (size_t)width * (size_t)height * 4u;
    int rc = -1;

    pthread_mutex_lock(&ctx->lock);
    if (!ensure_read_buf(ctx, needed)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }

    glisp_saved_state_t saved;
    if (!egl_enter(ctx, &saved)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }

    if (ensure_fbo(ctx, width, height)) {
        glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo);
        draw_program_into_bound_fbo(ctx, (GLuint)prog_id, width, height,
                                    time_sec, scale, uniforms, uniform_count);
        readback_bound_fbo(ctx, width, height, out_pixels, out_stride, swizzle_bgra);
        if (ctx->batch_depth == 0) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }
        rc = 0;
    }

    egl_leave(ctx, &saved);
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_render_bgra(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                          uint32_t width, uint32_t height,
                          float time_sec, float scale,
                          const glisp_uniform_t *uniforms,
                          uint32_t uniform_count,
                          uint8_t *out_bgra, uint32_t out_stride) {
    return render_internal(ctx, prog_id, width, height, time_sec, scale,
                           uniforms, uniform_count, out_bgra, out_stride, true);
}

int glisp_egl_render_rgba(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                          uint32_t width, uint32_t height,
                          float time_sec, float scale,
                          const glisp_uniform_t *uniforms,
                          uint32_t uniform_count,
                          uint8_t *out_rgba, uint32_t out_stride) {
    return render_internal(ctx, prog_id, width, height, time_sec, scale,
                           uniforms, uniform_count, out_rgba, out_stride, false);
}

/* --------------------------------------------------------------------------
 * Custom Vertex+Fragment Pipeline & Compute Shader Compilation
 * -------------------------------------------------------------------------- */
uint32_t glisp_egl_compile_pipeline(glisp_egl_ctx_t *ctx,
                                    const char *vert_glsl, const char *frag_glsl,
                                    char *err_buf, uint32_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!ctx || !vert_glsl || !vert_glsl[0] || !frag_glsl || !frag_glsl[0]) {
        write_err(err_buf, err_cap, "Invalid context or empty vertex/fragment shader source");
        return 0;
    }

    uint32_t prog_out = 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (!egl_enter(ctx, &saved)) {
        write_err(err_buf, err_cap, "eglMakeCurrent failed in glisp_egl_compile_pipeline");
        pthread_mutex_unlock(&ctx->lock);
        return 0;
    }

    GLuint vs = compile_stage(GL_VERTEX_SHADER, vert_glsl, err_buf, err_cap);
    GLuint fs = vs ? compile_stage(GL_FRAGMENT_SHADER, frag_glsl, err_buf, err_cap) : 0;
    if (vs && fs) {
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        GLint linked = GL_FALSE;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (!linked) {
            char log[2048];
            GLsizei len = 0;
            glGetProgramInfoLog(prog, (GLsizei)sizeof(log) - 1, &len, log);
            log[len > 0 ? len : 0] = '\0';
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "Pipeline link error: %s", log);
            }
            glDeleteProgram(prog);
        } else {
            prog_cache_register(ctx, prog);
            prog_out = (uint32_t)prog;
        }
    }
    if (vs) glDeleteShader(vs);
    if (fs) glDeleteShader(fs);

    egl_leave(ctx, &saved);
    pthread_mutex_unlock(&ctx->lock);
    return prog_out;
}

uint32_t glisp_egl_compile_compute(glisp_egl_ctx_t *ctx, const char *comp_glsl,
                                   char *err_buf, uint32_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!ctx || !comp_glsl || !comp_glsl[0]) {
        write_err(err_buf, err_cap, "Invalid context or empty compute shader source");
        return 0;
    }
    if (!ctx->has_compute) {
        write_err(err_buf, err_cap, "Compute shaders require OpenGL ES 3.1+");
        return 0;
    }

    uint32_t prog_out = 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (!egl_enter(ctx, &saved)) {
        write_err(err_buf, err_cap, "eglMakeCurrent failed in glisp_egl_compile_compute");
        pthread_mutex_unlock(&ctx->lock);
        return 0;
    }

    GLuint cs = compile_stage(GL_COMPUTE_SHADER, comp_glsl, err_buf, err_cap);
    if (cs) {
        GLuint prog = glCreateProgram();
        glAttachShader(prog, cs);
        glLinkProgram(prog);
        GLint linked = GL_FALSE;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (!linked) {
            char log[2048];
            GLsizei len = 0;
            glGetProgramInfoLog(prog, (GLsizei)sizeof(log) - 1, &len, log);
            log[len > 0 ? len : 0] = '\0';
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "Compute link error: %s", log);
            }
            glDeleteProgram(prog);
        } else {
            prog_cache_register(ctx, prog);
            prog_out = (uint32_t)prog;
        }
        glDeleteShader(cs);
    }

    egl_leave(ctx, &saved);
    pthread_mutex_unlock(&ctx->lock);
    return prog_out;
}

/* --------------------------------------------------------------------------
 * GPU Buffers (SSBO / VBO), Compute Dispatch & Instanced Mesh Drawing
 * -------------------------------------------------------------------------- */
uint32_t glisp_egl_create_ssbo(glisp_egl_ctx_t *ctx, uint32_t byte_size,
                               const void *initial_data) {
    if (!ctx || byte_size == 0) return 0;
    GLuint buf = 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLenum target = ctx->has_compute ? GL_SHADER_STORAGE_BUFFER : GL_ARRAY_BUFFER;
        glGenBuffers(1, &buf);
        if (buf != 0) {
            glBindBuffer(target, buf);
            glBufferData(target, (GLsizeiptr)byte_size, initial_data, GL_DYNAMIC_DRAW);
            glBindBuffer(target, 0);
            if (target == GL_ARRAY_BUFFER) ctx->batch_quad_bound = false;
        }
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)buf;
}

int glisp_egl_upload_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id,
                          uint32_t byte_offset, uint32_t byte_size,
                          const void *data) {
    if (!ctx || ssbo_id == 0 || byte_size == 0 || !data) return -1;
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLenum target = ctx->has_compute ? GL_SHADER_STORAGE_BUFFER : GL_ARRAY_BUFFER;
        glBindBuffer(target, (GLuint)ssbo_id);
        glBufferSubData(target, (GLintptr)byte_offset, (GLsizeiptr)byte_size, data);
        glBindBuffer(target, 0);
        if (target == GL_ARRAY_BUFFER) ctx->batch_quad_bound = false;
        egl_leave(ctx, &saved);
        rc = 0;
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int glisp_egl_read_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id,
                        uint32_t byte_offset, uint32_t byte_size,
                        void *out_data) {
    if (!ctx || ssbo_id == 0 || byte_size == 0 || !out_data ||
        !ctx->fn_map_buffer_range || !ctx->fn_unmap_buffer) {
        return -1;
    }
    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLenum target = ctx->has_compute ? GL_SHADER_STORAGE_BUFFER : GL_ARRAY_BUFFER;
        glBindBuffer(target, (GLuint)ssbo_id);
        const void *mapped = ctx->fn_map_buffer_range(
            target, (GLintptr)byte_offset, (GLsizeiptr)byte_size, GL_MAP_READ_BIT);
        if (mapped) {
            memcpy(out_data, mapped, (size_t)byte_size);
            ctx->fn_unmap_buffer(target);
            rc = 0;
        }
        glBindBuffer(target, 0);
        if (target == GL_ARRAY_BUFFER) ctx->batch_quad_bound = false;
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

void glisp_egl_destroy_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id) {
    if (!ctx || ssbo_id == 0) return;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLuint b = (GLuint)ssbo_id;
        glDeleteBuffers(1, &b);
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

int glisp_egl_dispatch_compute(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                               uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                               const uint32_t *ssbo_ids, const uint32_t *bindings,
                               uint32_t ssbo_count,
                               float time_sec, float scale,
                               const glisp_uniform_t *uniforms,
                               uint32_t uniform_count) {
    if (!ctx || !ctx->has_compute || prog_id == 0 ||
        groups_x == 0 || groups_y == 0 || groups_z == 0) {
        return -1;
    }
    if (ssbo_count > 0 && (!ssbo_ids || !bindings)) return -1;
    if (uniform_count > 0 && !uniforms) return -1;

    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glUseProgram((GLuint)prog_id);
        uint32_t tex_unit = bind_program_uniforms(ctx, (GLuint)prog_id, 0, 0,
                                                  time_sec, scale, uniforms, uniform_count);
        for (uint32_t i = 0; i < ssbo_count; i++) {
            ctx->fn_bind_buffer_base(GL_SHADER_STORAGE_BUFFER, bindings[i], (GLuint)ssbo_ids[i]);
        }
        ctx->fn_dispatch_compute(groups_x, groups_y, groups_z);
        ctx->fn_memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT |
                               GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                               GL_BUFFER_UPDATE_BARRIER_BIT);
        for (uint32_t i = 0; i < ssbo_count; i++) {
            ctx->fn_bind_buffer_base(GL_SHADER_STORAGE_BUFFER, bindings[i], 0);
        }
        for (uint32_t u = 0; u < tex_unit; u++) {
            glActiveTexture((GLenum)(GL_TEXTURE0 + u));
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        if (tex_unit > 0) glActiveTexture(GL_TEXTURE0);
        egl_leave(ctx, &saved);
        rc = 0;
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

uint32_t glisp_egl_mesh_create(glisp_egl_ctx_t *ctx,
                               const glisp_mesh_attr_t *attrs, uint32_t attr_count) {
    if (!ctx || !ctx->has_instancing || !attrs || attr_count == 0) return 0;
    GLuint vao = 0;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        ctx->fn_gen_vaos(1, &vao);
        if (vao != 0) {
            ctx->fn_bind_vao(vao);
            for (uint32_t i = 0; i < attr_count; i++) {
                const glisp_mesh_attr_t *a = &attrs[i];
                if (a->buffer_id == 0 || a->components < 1 || a->components > 4) continue;
                glBindBuffer(GL_ARRAY_BUFFER, (GLuint)a->buffer_id);
                glEnableVertexAttribArray(a->location);
                glVertexAttribPointer(a->location, (GLint)a->components, GL_FLOAT, GL_FALSE,
                                      (GLsizei)a->stride, (const void *)(uintptr_t)a->offset);
                ctx->fn_attrib_divisor(a->location, a->divisor);
            }
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            ctx->fn_bind_vao(0);
            ctx->batch_quad_bound = false;
        }
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
    return (uint32_t)vao;
}

void glisp_egl_mesh_destroy(glisp_egl_ctx_t *ctx, uint32_t vao_id) {
    if (!ctx || !ctx->has_instancing || vao_id == 0) return;
    pthread_mutex_lock(&ctx->lock);
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        GLuint v = (GLuint)vao_id;
        ctx->fn_delete_vaos(1, &v);
        egl_leave(ctx, &saved);
    }
    pthread_mutex_unlock(&ctx->lock);
}

int glisp_egl_draw_instanced(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                             uint32_t vao_id, uint32_t target_id,
                             uint32_t prim_mode, uint32_t vertex_count,
                             uint32_t instance_count,
                             float time_sec, float scale,
                             const glisp_uniform_t *uniforms,
                             uint32_t uniform_count,
                             uint32_t clear_flag,
                             float clear_r, float clear_g, float clear_b, float clear_a,
                             uint32_t blend_mode) {
    if (!ctx || !ctx->has_instancing || prog_id == 0 || vao_id == 0 || target_id == 0 ||
        vertex_count == 0 || instance_count == 0) {
        return -1;
    }
    if (uniform_count > 0 && !uniforms) return -1;

    GLenum gl_mode = GL_TRIANGLES;
    switch (prim_mode) {
    case GLISP_PRIM_TRIANGLES:      gl_mode = GL_TRIANGLES; break;
    case GLISP_PRIM_TRIANGLE_STRIP: gl_mode = GL_TRIANGLE_STRIP; break;
    case GLISP_PRIM_LINES:          gl_mode = GL_LINES; break;
    case GLISP_PRIM_POINTS:         gl_mode = GL_POINTS; break;
    default: return -1;
    }

    int rc = -1;
    pthread_mutex_lock(&ctx->lock);
    glisp_fbo_target_t *t = find_target(ctx, target_id);
    if (t) {
        glisp_saved_state_t saved;
        if (egl_enter(ctx, &saved)) {
            glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
            glViewport(0, 0, (GLsizei)t->width, (GLsizei)t->height);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_CULL_FACE);
            glDisable(GL_DEPTH_TEST);

            if (clear_flag) {
                glClearColor(clear_r, clear_g, clear_b, clear_a);
                glClear(GL_COLOR_BUFFER_BIT);
            }

            if (blend_mode == GLISP_BLEND_ALPHA) {
                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            } else if (blend_mode == GLISP_BLEND_ADDITIVE) {
                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE);
            } else {
                glDisable(GL_BLEND);
            }

            glUseProgram((GLuint)prog_id);
            uint32_t tex_unit = bind_program_uniforms(ctx, (GLuint)prog_id, t->width, t->height,
                                                      time_sec, scale, uniforms, uniform_count);

            ctx->fn_bind_vao((GLuint)vao_id);
            ctx->fn_draw_instanced(gl_mode, 0, (GLsizei)vertex_count, (GLsizei)instance_count);
            ctx->fn_bind_vao(0);
            ctx->batch_quad_bound = false;

            if (blend_mode != GLISP_BLEND_NONE) {
                glDisable(GL_BLEND);
            }
            for (uint32_t u = 0; u < tex_unit; u++) {
                glActiveTexture((GLenum)(GL_TEXTURE0 + u));
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            if (tex_unit > 0) glActiveTexture(GL_TEXTURE0);
            if (ctx->batch_depth == 0) {
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
            egl_leave(ctx, &saved);
            rc = 0;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}
