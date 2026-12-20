#ifndef GLISP_EGL_H
#define GLISP_EGL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum glisp_uniform_kind {
    GLISP_UNIFORM_FLOAT = 1,
    GLISP_UNIFORM_INT   = 2,
    GLISP_UNIFORM_VEC2  = 3,
    GLISP_UNIFORM_VEC3  = 4,
    GLISP_UNIFORM_VEC4  = 5,
    GLISP_UNIFORM_TEX   = 6,
    GLISP_UNIFORM_BOOL  = 7,
    GLISP_UNIFORM_IVEC2 = 8,
    GLISP_UNIFORM_IVEC3 = 9,
    GLISP_UNIFORM_IVEC4 = 10
} glisp_uniform_kind_t;

typedef enum glisp_tex_filter {
    GLISP_FILTER_NEAREST = 0,
    GLISP_FILTER_LINEAR  = 1
} glisp_tex_filter_t;

/* Fixed 32-byte uniform descriptor matching the SBCL FFI packing layout. */
typedef struct glisp_uniform {
    const char *name;      /* offset 0  */
    uint32_t    kind;      /* offset 8  */
    uint32_t    pad;       /* offset 12 */
    union {
        float    f[4];
        int32_t  i[4];
        uint64_t tex_handle;
    } v;                   /* offset 16..31 */
} glisp_uniform_t;

#if !defined(__cplusplus)
_Static_assert(sizeof(glisp_uniform_t) == 32, "glisp_uniform_t must be 32 bytes");
_Static_assert(offsetof(glisp_uniform_t, kind) == 8, "glisp_uniform_t.kind offset must be 8");
_Static_assert(offsetof(glisp_uniform_t, v) == 16, "glisp_uniform_t.v offset must be 16");
#endif

typedef struct glisp_egl_ctx glisp_egl_ctx_t;

glisp_egl_ctx_t *glisp_egl_create(char *err_buf, uint32_t err_cap);
void             glisp_egl_destroy(glisp_egl_ctx_t *ctx);
int              glisp_egl_info(glisp_egl_ctx_t *ctx, char *out_buf, uint32_t cap);
int              glisp_egl_is_gles3(glisp_egl_ctx_t *ctx);

uint32_t         glisp_egl_compile(glisp_egl_ctx_t *ctx, const char *frag_glsl,
                                   char *err_buf, uint32_t err_cap);
void             glisp_egl_program_destroy(glisp_egl_ctx_t *ctx, uint32_t prog_id);

uint32_t         glisp_egl_create_texture(glisp_egl_ctx_t *ctx,
                                          uint32_t width, uint32_t height,
                                          uint32_t filter);
int              glisp_egl_update_texture_bgra(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *bgra_premul, uint32_t stride);
int              glisp_egl_update_texture_rgba(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *rgba, uint32_t stride);
void             glisp_egl_texture_set_filter(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                              uint32_t filter);
uint32_t         glisp_egl_upload_texture_bgra(glisp_egl_ctx_t *ctx,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *bgra_premul, uint32_t stride);
uint32_t         glisp_egl_upload_texture_rgba(glisp_egl_ctx_t *ctx,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *rgba, uint32_t stride);
void             glisp_egl_texture_destroy(glisp_egl_ctx_t *ctx, uint32_t tex_id);

/* Explicit offscreen FBO targets for multi-pass and ping-pong feedback pipelines. */
uint32_t         glisp_egl_target_create(glisp_egl_ctx_t *ctx,
                                         uint32_t width, uint32_t height,
                                         uint32_t filter);
void             glisp_egl_target_destroy(glisp_egl_ctx_t *ctx, uint32_t target_id);
uint32_t         glisp_egl_target_texture(glisp_egl_ctx_t *ctx, uint32_t target_id);
int              glisp_egl_render_to_target(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                            uint32_t target_id,
                                            float time_sec, float scale,
                                            const glisp_uniform_t *uniforms,
                                            uint32_t uniform_count);
int              glisp_egl_readback_target_bgra(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                uint8_t *out_bgra, uint32_t out_stride);
int              glisp_egl_readback_target_rgba(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                uint8_t *out_rgba, uint32_t out_stride);

/* Single-pass convenience render + readback (reuses internal scratch FBO). */
int              glisp_egl_render_bgra(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                       uint32_t width, uint32_t height,
                                       float time_sec, float scale,
                                       const glisp_uniform_t *uniforms,
                                       uint32_t uniform_count,
                                       uint8_t *out_bgra, uint32_t out_stride);
int              glisp_egl_render_rgba(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                       uint32_t width, uint32_t height,
                                       float time_sec, float scale,
                                       const glisp_uniform_t *uniforms,
                                       uint32_t uniform_count,
                                       uint8_t *out_rgba, uint32_t out_stride);

#ifdef __cplusplus
}
#endif

#endif /* GLISP_EGL_H */
