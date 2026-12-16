#define _POSIX_C_SOURCE 200809L
#define EGL_NO_X11
#define EGL_NO_PLATFORM_SPECIFIC_TYPES

#include "glisp_egl.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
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

#define GLISP_MAX_TEX_UNITS 8u
#define GLISP_MAX_DIM       16384u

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
    "attribute vec2 a_pos;\n"
    "varying vec2 v_uv;\n"
    "void main() {\n"
    "    v_uv = a_pos * 0.5 + 0.5;\n"
    "    gl_Position = vec4(a_pos, 0.0, 1.0);\n"
    "}\n";

struct glisp_egl_ctx {
    pthread_mutex_t lock;
    EGLDisplay      dpy;
    EGLContext      egl_ctx;
    EGLSurface      surf;
    bool            owns_display;
    bool            is_gles3;
    char            info_str[256];

    GLuint          quad_vbo;
    GLuint          fbo;
    GLuint          fbo_tex;
    uint32_t        fbo_w;
    uint32_t        fbo_h;

    uint8_t        *read_buf;
    size_t          read_cap;
};

typedef struct glisp_saved_state {
    fenv_t     fenv;
    EGLDisplay dpy;
    EGLSurface draw;
    EGLSurface read;
    EGLContext ctx;
} glisp_saved_state_t;

static void write_err(char *buf, uint32_t cap, const char *msg) {
    if (!buf || cap == 0) return;
    snprintf(buf, cap, "%s", msg ? msg : "");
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
    save_caller_state(st);
    if (eglMakeCurrent(ctx->dpy, ctx->surf, ctx->surf, ctx->egl_ctx) != EGL_TRUE) {
        restore_caller_state(ctx->dpy, st);
        return false;
    }
    return true;
}

static void egl_leave(glisp_egl_ctx_t *ctx, const glisp_saved_state_t *st) {
    restore_caller_state(ctx->dpy, st);
}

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

glisp_egl_ctx_t *glisp_egl_create(char *err_buf, uint32_t err_cap) {
    glisp_saved_state_t saved;
    save_caller_state(&saved);

    glisp_egl_ctx_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        restore_caller_state(EGL_NO_DISPLAY, &saved);
        write_err(err_buf, err_cap, "Out of memory allocating glisp EGL context");
        return NULL;
    }
    pthread_mutex_init(&ctx->lock, NULL);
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
    snprintf(ctx->info_str, sizeof(ctx->info_str), "%s | %s",
             renderer ? renderer : "unknown-renderer",
             version  ? version  : "unknown-version");
    ctx->is_gles3 = (version != NULL && strstr(version, "OpenGL ES 3.") != NULL);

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
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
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
    glisp_saved_state_t saved;
    if (egl_enter(ctx, &saved)) {
        glDeleteProgram((GLuint)prog_id);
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

    const uint8_t *upload_ptr = pixels;
    uint8_t *tmp = NULL;
    size_t tight_stride = (size_t)width * 4u;

    if (is_bgra || stride != tight_stride) {
        size_t rgba_bytes = tight_stride * (size_t)height;
        tmp = malloc(rgba_bytes);
        if (!tmp) return 0;

        if (is_bgra) {
            for (uint32_t y = 0; y < height; y++) {
                const uint8_t *src = pixels + (size_t)y * (size_t)stride;
                uint8_t *dst = tmp + (size_t)y * tight_stride;
                for (uint32_t x = 0; x < width; x++) {
                    uint32_t o = x * 4u;
                    dst[o + 0] = src[o + 2]; /* R */
                    dst[o + 1] = src[o + 1]; /* G */
                    dst[o + 2] = src[o + 0]; /* B */
                    dst[o + 3] = src[o + 3]; /* A */
                }
            }
        } else {
            for (uint32_t y = 0; y < height; y++) {
                const uint8_t *src = pixels + (size_t)y * (size_t)stride;
                uint8_t *dst = tmp + (size_t)y * tight_stride;
                memcpy(dst, src, tight_stride);
            }
        }
        upload_ptr = tmp;
    }

    GLuint tex = 0;
    pthread_mutex_lock(&ctx->lock);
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
    pthread_mutex_unlock(&ctx->lock);
    free(tmp);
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

    size_t tight_stride = (size_t)width * 4u;
    size_t needed = tight_stride * (size_t)height;
    int rc = -1;

    pthread_mutex_lock(&ctx->lock);
    if (needed > ctx->read_cap) {
        uint8_t *nb = realloc(ctx->read_buf, needed);
        if (!nb) {
            pthread_mutex_unlock(&ctx->lock);
            return -1;
        }
        ctx->read_buf = nb;
        ctx->read_cap = needed;
    }

    glisp_saved_state_t saved;
    if (!egl_enter(ctx, &saved)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }

    if (ensure_fbo(ctx, width, height)) {
        glBindFramebuffer(GL_FRAMEBUFFER, ctx->fbo);
        glViewport(0, 0, (GLsizei)width, (GLsizei)height);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_DEPTH_TEST);

        GLuint prog = (GLuint)prog_id;
        glUseProgram(prog);

        GLint loc_res = glGetUniformLocation(prog, "u_resolution");
        if (loc_res >= 0) glUniform2f(loc_res, (float)width, (float)height);
        GLint loc_time = glGetUniformLocation(prog, "u_time");
        if (loc_time >= 0) glUniform1f(loc_time, time_sec);
        GLint loc_scale = glGetUniformLocation(prog, "u_scale");
        if (loc_scale >= 0) glUniform1f(loc_scale, scale);

        uint32_t tex_unit = 0;
        for (uint32_t i = 0; i < uniform_count; i++) {
            const glisp_uniform_t *u = &uniforms[i];
            if (!u->name || !u->name[0]) continue;
            GLint loc = glGetUniformLocation(prog, u->name);
            if (loc < 0) continue;
            switch (u->kind) {
            case GLISP_UNIFORM_FLOAT:
                glUniform1f(loc, u->v.f[0]);
                break;
            case GLISP_UNIFORM_INT:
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

        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, (GLsizei)width, (GLsizei)height, GL_RGBA, GL_UNSIGNED_BYTE, ctx->read_buf);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        if (swizzle_bgra) {
            for (uint32_t y = 0; y < height; y++) {
                const uint8_t *src = ctx->read_buf + (size_t)y * tight_stride;
                uint8_t *dst = out_pixels + (size_t)y * (size_t)out_stride;
                for (uint32_t x = 0; x < width; x++) {
                    uint32_t o = x * 4u;
                    dst[o + 0] = src[o + 2]; /* B */
                    dst[o + 1] = src[o + 1]; /* G */
                    dst[o + 2] = src[o + 0]; /* R */
                    dst[o + 3] = src[o + 3]; /* A */
                }
            }
        } else {
            for (uint32_t y = 0; y < height; y++) {
                const uint8_t *src = ctx->read_buf + (size_t)y * tight_stride;
                uint8_t *dst = out_pixels + (size_t)y * (size_t)out_stride;
                memcpy(dst, src, tight_stride);
            }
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
