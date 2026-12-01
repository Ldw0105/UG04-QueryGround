/* Whole-stream inflate for non-interlaced RGB8 PNGs. Other formats use Pillow. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "libdeflate.h"
#include "vendor/spng.c"
#if defined(__x86_64__) && !defined(UG04_SCALAR_ROWS)
#include "png_rows_avx2.h"
#endif

static uint32_t read_be32(const uint8_t *p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

/* Only the simple IHDR / IDAT... / IEND grammar is accepted by this path. */
static int compressed_data(const uint8_t *src, size_t len, uint32_t w, uint32_t h,
                           const uint8_t **data, size_t *size, uint8_t **owned) {
    static const uint8_t signature[] = {137,80,78,71,13,10,26,10};
    if (len < 57 || len > (128U << 20) || memcmp(src, signature, 8) ||
        read_be32(src+8) != 13 || memcmp(src+12, "IHDR", 4) ||
        read_be32(src+16) != w || read_be32(src+20) != h ||
        memcmp(src+24, "\x08\x02\0\0\0", 5) ||
        libdeflate_crc32(0, src+12, 17) != read_be32(src+29)) return 0;
    size_t offset = 33, total = 0, chunks = 0;
    const uint8_t *first = NULL;
    while (offset <= len-12) {
        const uint32_t n = read_be32(src+offset);
        const uint8_t *type = src+offset+4;
        if (n > len-offset-12) return 0;
        if (libdeflate_crc32(0, type, (size_t)n+4) != read_be32(type+4+n)) return 0;
        if (!memcmp(type, "IEND", 4)) {
            if (n || offset+12 != len || !chunks || !total) return 0;
            if (chunks == 1) {
                *data = first;
            } else {
                *owned = malloc(total);
                if (!*owned) return 0;
                size_t p = 33, copied = 0;
                while (p < offset) {
                    size_t count = read_be32(src+p);
                    memcpy(*owned+copied, src+p+8, count);
                    copied += count;
                    p += 12+count;
                }
                *data = *owned;
            }
            *size = total;
            return 1;
        }
        if (memcmp(type, "IDAT", 4)) return 0;
        if (!first) first=type+4;
        total += n;
        ++chunks;
        offset += (size_t)n+12;
    }
    return 0;
}

__attribute__((visibility("default")))
int ug04_decode_rgb_png(const uint8_t *src, size_t len, uint8_t *rgb, size_t capacity,
                        uint32_t width, uint32_t height) {
    if (!src || !rgb || !width || !height || (uint64_t)width*height > 16000000 ||
        capacity != (uint64_t)width*height*3) return 0;
    const uint8_t *input = NULL;
    uint8_t *owned = NULL;
    size_t compressed = 0;
    if (!compressed_data(src,len,width,height,&input,&compressed,&owned)) return 0;
    const size_t stride = (size_t)width*3, bytes = capacity+height;
    uint8_t *rows = malloc(bytes+16);
    uint8_t *zero = calloc(stride+16,1);
    struct libdeflate_decompressor *decoder = libdeflate_alloc_decompressor();
    size_t actual = 0, consumed = 0;
    int ok = rows && zero && decoder &&
        libdeflate_zlib_decompress_ex(decoder,input,compressed,rows,bytes,&consumed,&actual)==LIBDEFLATE_SUCCESS &&
        actual==bytes && consumed==compressed;
    if (ok) {
#if defined(__x86_64__) && !defined(UG04_SCALAR_ROWS)
        if (width>=96 && __builtin_cpu_supports("avx2")) {
            ok=unfilter_eight(rows,rgb,width,height);
        } else
#endif
        {
        const uint8_t *prev = zero;
        for (uint32_t y=0; y<height; ++y) {
            uint8_t *p = rows + y*(stride+1);
            if (defilter_scanline(prev,p+1,stride+1,3,p[0])) { ok=0; break; }
            memcpy(rgb+y*stride,p+1,stride);
            prev=p+1;
        }
        }
    }
    libdeflate_free_decompressor(decoder);
    free(rows);
    free(zero);
    free(owned);
    return ok;
}
