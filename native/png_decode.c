/* A small RGB decoder wrapper around the pinned Wuffs release. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define WUFFS_IMPLEMENTATION
#define WUFFS_CONFIG__STATIC_FUNCTIONS
#define WUFFS_CONFIG__MODULES
#define WUFFS_CONFIG__MODULE__BASE
#define WUFFS_CONFIG__MODULE__ADLER32
#define WUFFS_CONFIG__MODULE__CRC32
#define WUFFS_CONFIG__MODULE__DEFLATE
#define WUFFS_CONFIG__MODULE__PNG
#define WUFFS_CONFIG__MODULE__ZLIB
#include "vendor/wuffs.c"

__attribute__((visibility("default")))
int ug04_decode_rgb_png(const uint8_t* input, size_t length,
                        uint8_t* output, size_t capacity,
                        uint32_t width, uint32_t height) {
    if (!input || !output || !width || !height ||
        (uint64_t)width * height > 16000000 ||
        (uint64_t)width * height * 3 != capacity) {
        return 0;
    }

    wuffs_png__decoder decoder;
    wuffs_base__status status = wuffs_png__decoder__initialize(
        &decoder, sizeof decoder, WUFFS_VERSION,
        WUFFS_INITIALIZE__LEAVE_INTERNAL_BUFFERS_UNINITIALIZED);
    if (status.repr) {
        return 0;
    }
    wuffs_base__io_buffer source = wuffs_base__ptr_u8__reader((uint8_t*)input, length, true);
    wuffs_base__image_config image = {0};
    status = wuffs_png__decoder__decode_image_config(&decoder, &image, &source);
    if (status.repr || wuffs_base__pixel_config__width(&image.pixcfg) != width ||
        wuffs_base__pixel_config__height(&image.pixcfg) != height) {
        return 0;
    }

    wuffs_base__pixel_config__set(&image.pixcfg, WUFFS_BASE__PIXEL_FORMAT__RGB,
                                 WUFFS_BASE__PIXEL_SUBSAMPLING__NONE, width, height);
    wuffs_base__pixel_buffer pixels = {0};
    status = wuffs_base__pixel_buffer__set_from_slice(
        &pixels, &image.pixcfg, wuffs_base__make_slice_u8(output, capacity));
    if (status.repr) {
        return 0;
    }
    uint64_t needed = wuffs_png__decoder__workbuf_len(&decoder).max_incl;
    if (needed > (uint64_t)capacity + 65536) {
        return 0;
    }
    uint8_t* work = (uint8_t*)malloc(needed ? (size_t)needed : 1);
    if (!work) {
        return 0;
    }
    status = wuffs_png__decoder__decode_frame(&decoder, &pixels, &source,
                                             WUFFS_BASE__PIXEL_BLEND__SRC,
                                             wuffs_base__make_slice_u8(work, (size_t)needed), NULL);
    free(work);
    return status.repr == NULL;
}
