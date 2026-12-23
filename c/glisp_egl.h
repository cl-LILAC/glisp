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
    GLISP_UNIFORM_IVEC4 = 10,
    GLISP_UNIFORM_UINT  = 11,
    GLISP_UNIFORM_UVEC2 = 12,
    GLISP_UNIFORM_UVEC3 = 13,
    GLISP_UNIFORM_UVEC4 = 14
} glisp_uniform_kind_t;

typedef enum glisp_tex_filter {
    GLISP_FILTER_NEAREST = 0,
    GLISP_FILTER_LINEAR  = 1
} glisp_tex_filter_t;

typedef enum glisp_tex_format {
    GLISP_FMT_RGBA8   = 0,
    GLISP_FMT_RGBA16F = 1,
    GLISP_FMT_RGBA32F = 2,
    GLISP_FMT_R32F    = 3,
    GLISP_FMT_RG16F   = 4
} glisp_tex_format_t;

/* Fixed 32-byte uniform descriptor matching the SBCL FFI packing layout. */
typedef struct glisp_uniform {
    const char *name;      /* offset 0  */
    uint32_t    kind;      /* offset 8  */
    uint32_t    pad;       /* offset 12 */
    union {
        float    f[4];
        int32_t  i[4];
        uint32_t u[4];
        uint64_t tex_handle;
    } v;                   /* offset 16..31 */
} glisp_uniform_t;

/* Fixed 32-byte DMA-BUF export descriptor for zero-copy compositor/Wayland handoff. */
typedef struct glisp_dmabuf_info {
    int32_t  fd;           /* offset 0  (caller owns fd; close() when finished) */
    int32_t  fourcc;       /* offset 4  */
    int32_t  stride;       /* offset 8  */
    int32_t  offset;       /* offset 12 */
    uint64_t modifier;     /* offset 16 */
    uint32_t width;        /* offset 24 */
    uint32_t height;       /* offset 28 */
} glisp_dmabuf_info_t;

typedef enum glisp_prim_mode {
    GLISP_PRIM_TRIANGLES      = 0,
    GLISP_PRIM_TRIANGLE_STRIP = 1,
    GLISP_PRIM_LINES          = 2,
    GLISP_PRIM_POINTS         = 3
} glisp_prim_mode_t;

typedef enum glisp_blend_mode {
    GLISP_BLEND_NONE     = 0,
    GLISP_BLEND_ALPHA    = 1,
    GLISP_BLEND_ADDITIVE = 2
} glisp_blend_mode_t;

/* Fixed 24-byte vertex/instance attribute binding descriptor for VAO meshes. */
typedef struct glisp_mesh_attr {
    uint32_t location;     /* offset 0  */
    uint32_t components;   /* offset 4  (1..4 floats) */
    uint32_t stride;       /* offset 8  (bytes, 0 = tightly packed) */
    uint32_t offset;       /* offset 12 (byte offset into buffer_id) */
    uint32_t divisor;      /* offset 16 (0=per-vertex, 1+=per-instance) */
    uint32_t buffer_id;    /* offset 20 (GL buffer ID from glisp_egl_create_ssbo) */
} glisp_mesh_attr_t;

#if !defined(__cplusplus)
_Static_assert(sizeof(glisp_uniform_t) == 32, "glisp_uniform_t must be 32 bytes");
_Static_assert(offsetof(glisp_uniform_t, kind) == 8, "glisp_uniform_t.kind offset must be 8");
_Static_assert(offsetof(glisp_uniform_t, v) == 16, "glisp_uniform_t.v offset must be 16");
_Static_assert(sizeof(glisp_dmabuf_info_t) == 32, "glisp_dmabuf_info_t must be 32 bytes");
_Static_assert(offsetof(glisp_dmabuf_info_t, modifier) == 16, "glisp_dmabuf_info_t.modifier offset must be 16");
_Static_assert(sizeof(glisp_mesh_attr_t) == 24, "glisp_mesh_attr_t must be 24 bytes");
_Static_assert(offsetof(glisp_mesh_attr_t, buffer_id) == 20, "glisp_mesh_attr_t.buffer_id offset must be 20");
#endif

typedef struct glisp_egl_ctx glisp_egl_ctx_t;

/* Lifecycle & capability queries */
glisp_egl_ctx_t *glisp_egl_create(char *err_buf, uint32_t err_cap);
void             glisp_egl_destroy(glisp_egl_ctx_t *ctx);
int              glisp_egl_info(glisp_egl_ctx_t *ctx, char *out_buf, uint32_t cap);
int              glisp_egl_is_gles3(glisp_egl_ctx_t *ctx);
int              glisp_egl_has_float_targets(glisp_egl_ctx_t *ctx);
int              glisp_egl_has_dmabuf_export(glisp_egl_ctx_t *ctx);
int              glisp_egl_has_program_binary(glisp_egl_ctx_t *ctx);
int              glisp_egl_has_instancing(glisp_egl_ctx_t *ctx);
int              glisp_egl_has_compute(glisp_egl_ctx_t *ctx);

/* Nestable batch scope: holds EGL context & FP guard across multi-pass frames. */
int              glisp_egl_begin_batch(glisp_egl_ctx_t *ctx);
void             glisp_egl_end_batch(glisp_egl_ctx_t *ctx);

/* Shader compilation (fragment, custom vertex+fragment, compute) & program binary cache */
uint32_t         glisp_egl_compile(glisp_egl_ctx_t *ctx, const char *frag_glsl,
                                   char *err_buf, uint32_t err_cap);
uint32_t         glisp_egl_compile_pipeline(glisp_egl_ctx_t *ctx,
                                            const char *vert_glsl, const char *frag_glsl,
                                            char *err_buf, uint32_t err_cap);
uint32_t         glisp_egl_compile_compute(glisp_egl_ctx_t *ctx, const char *comp_glsl,
                                           char *err_buf, uint32_t err_cap);
void             glisp_egl_program_destroy(glisp_egl_ctx_t *ctx, uint32_t prog_id);
int              glisp_egl_get_program_binary(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                              uint32_t *out_format,
                                              uint8_t *out_buf, uint32_t buf_cap);
uint32_t         glisp_egl_load_program_binary(glisp_egl_ctx_t *ctx, uint32_t format,
                                               const uint8_t *bin, uint32_t bin_len);

/* Persistent & float textures */
uint32_t         glisp_egl_create_texture(glisp_egl_ctx_t *ctx,
                                          uint32_t width, uint32_t height,
                                          uint32_t filter);
uint32_t         glisp_egl_create_texture_ex(glisp_egl_ctx_t *ctx,
                                             uint32_t width, uint32_t height,
                                             uint32_t filter, uint32_t format);
int              glisp_egl_update_texture_bgra(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *bgra_premul, uint32_t stride);
int              glisp_egl_update_texture_rgba(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *rgba, uint32_t stride);
int              glisp_egl_update_texture_f32(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                              uint32_t width, uint32_t height,
                                              uint32_t format, const float *data);
void             glisp_egl_texture_set_filter(glisp_egl_ctx_t *ctx, uint32_t tex_id,
                                              uint32_t filter);
uint32_t         glisp_egl_upload_texture_bgra(glisp_egl_ctx_t *ctx,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *bgra_premul, uint32_t stride);
uint32_t         glisp_egl_upload_texture_rgba(glisp_egl_ctx_t *ctx,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *rgba, uint32_t stride);
void             glisp_egl_texture_destroy(glisp_egl_ctx_t *ctx, uint32_t tex_id);

/* Explicit offscreen FBO targets (multi-pass, ping-pong, float FBOs, MRT, mipmaps) */
uint32_t         glisp_egl_target_create(glisp_egl_ctx_t *ctx,
                                         uint32_t width, uint32_t height,
                                         uint32_t filter);
uint32_t         glisp_egl_target_create_ex(glisp_egl_ctx_t *ctx,
                                            uint32_t width, uint32_t height,
                                            uint32_t filter, uint32_t format,
                                            uint32_t mipmaps, uint32_t num_attachments);
void             glisp_egl_target_destroy(glisp_egl_ctx_t *ctx, uint32_t target_id);
uint32_t         glisp_egl_target_texture(glisp_egl_ctx_t *ctx, uint32_t target_id);
uint32_t         glisp_egl_target_texture_at(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                             uint32_t attachment_idx);
int              glisp_egl_target_generate_mipmaps(glisp_egl_ctx_t *ctx, uint32_t target_id);
int              glisp_egl_target_export_dmabuf(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                uint32_t attachment_idx,
                                                glisp_dmabuf_info_t *out_info);
int              glisp_egl_render_to_target(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                            uint32_t target_id,
                                            float time_sec, float scale,
                                            const glisp_uniform_t *uniforms,
                                            uint32_t uniform_count);

/* Synchronous, async PBO, and float32 target readbacks */
int              glisp_egl_readback_target_bgra(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                uint8_t *out_bgra, uint32_t out_stride);
int              glisp_egl_readback_target_rgba(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                uint8_t *out_rgba, uint32_t out_stride);
int              glisp_egl_readback_target_async_bgra(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                      uint8_t *out_bgra, uint32_t out_stride);
int              glisp_egl_readback_target_async_rgba(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                                      uint8_t *out_rgba, uint32_t out_stride);
int              glisp_egl_readback_target_f32(glisp_egl_ctx_t *ctx, uint32_t target_id,
                                               uint32_t attachment_idx,
                                               float *out_rgba_f32, uint32_t out_floats);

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

/* GPU Buffers (VBO / SSBO), Compute Dispatch & Instanced Mesh Drawing */
uint32_t         glisp_egl_create_ssbo(glisp_egl_ctx_t *ctx, uint32_t byte_size,
                                       const void *initial_data);
int              glisp_egl_upload_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id,
                                       uint32_t byte_offset, uint32_t byte_size,
                                       const void *data);
int              glisp_egl_read_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id,
                                     uint32_t byte_offset, uint32_t byte_size,
                                     void *out_data);
void             glisp_egl_destroy_ssbo(glisp_egl_ctx_t *ctx, uint32_t ssbo_id);
int              glisp_egl_dispatch_compute(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                            uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                            const uint32_t *ssbo_ids, const uint32_t *bindings,
                                            uint32_t ssbo_count,
                                            float time_sec, float scale,
                                            const glisp_uniform_t *uniforms,
                                            uint32_t uniform_count);

uint32_t         glisp_egl_mesh_create(glisp_egl_ctx_t *ctx,
                                       const glisp_mesh_attr_t *attrs, uint32_t attr_count);
void             glisp_egl_mesh_destroy(glisp_egl_ctx_t *ctx, uint32_t vao_id);
int              glisp_egl_draw_instanced(glisp_egl_ctx_t *ctx, uint32_t prog_id,
                                          uint32_t vao_id, uint32_t target_id,
                                          uint32_t prim_mode, uint32_t vertex_count,
                                          uint32_t instance_count,
                                          float time_sec, float scale,
                                          const glisp_uniform_t *uniforms,
                                          uint32_t uniform_count,
                                          uint32_t clear_flag,
                                          float clear_r, float clear_g, float clear_b, float clear_a,
                                          uint32_t blend_mode);

#ifdef __cplusplus
}
#endif

#endif /* GLISP_EGL_H */
