/* Decode RGB scanlines eight at a time on staggered columns. Dependencies
   for the pixel above and the pixel to the left then both lie one step back. */
#include <immintrin.h>

static inline uint32_t rgb24(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16;
}

__attribute__((target("avx2"))) static inline __m256i distance8(__m256i a, __m256i b) {
    return _mm256_or_si256(_mm256_subs_epu8(a,b),_mm256_subs_epu8(b,a));
}

__attribute__((target("avx2"))) static inline __m256i paeth8(__m256i a, __m256i b, __m256i c) {
    const __m256i pa=distance8(b,c), pb=distance8(a,c);
    const __m256i nearest=_mm256_min_epu8(pa,pb);
    __m256i result=_mm256_blendv_epi8(b,a,_mm256_cmpeq_epi8(nearest,pa));
    // Outside [min(a,b),max(a,b)], pc is at least both other distances.
    __m256i lo=_mm256_min_epu8(a,b), hi=_mm256_max_epu8(a,b);
    __m256i between=_mm256_cmpeq_epi8(c,_mm256_min_epu8(hi,_mm256_max_epu8(lo,c)));
    __m256i pc=distance8(pa,pb);
    __m256i choose_c=_mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_min_epu8(pc,nearest),nearest),between);
    return _mm256_blendv_epi8(result,c,choose_c);
}

__attribute__((target("avx2")))
static int unfilter_eight(const uint8_t *filtered, uint8_t *rgb, unsigned width, unsigned height) {
    const size_t stride=(size_t)width*3, span=stride+1;
    const size_t words=((size_t)width+7)*8;
    uint32_t *buf=calloc(words,sizeof(uint32_t));
    if (!buf) return 0;
    const __m256i zero=_mm256_setzero_si256(), one=_mm256_set1_epi8(1);
    const __m256i previous=_mm256_setr_epi32(0,0,1,2,3,4,5,6);
    for (unsigned start=0; start<height; start+=8) {
        const unsigned n=height-start < 8 ? height-start : 8;
        uint32_t filters[8]={0};
        unsigned kinds=0;
        for (unsigned r=0;r<n;r++) {
            const uint8_t *p=filtered+(start+r)*span;
            if (p[0]>4) { free(buf); return 0; }
            filters[r]=p[0]*0x01010101u;
            kinds |= 1u<<p[0];
            // Reset the left halo. Inactive lanes at the right never feed an
            // in-bounds pixel on later scanlines.
            for (unsigned j=0;j<r;j++) buf[j*8+r]=0;
            for (unsigned x=0;x<width;x++) buf[(x+r)*8+r]=rgb24(p+1+3*x);
        }
        __m256i f=_mm256_loadu_si256((const __m256i *)filters);
        __m256i is_sub=_mm256_cmpeq_epi8(f,one);
        __m256i is_up=_mm256_cmpeq_epi8(f,_mm256_set1_epi8(2));
        __m256i is_avg=_mm256_cmpeq_epi8(f,_mm256_set1_epi8(3));
        __m256i is_paeth=_mm256_cmpeq_epi8(f,_mm256_set1_epi8(4));
        __m256i a=zero,c=zero;
        const uint8_t *above=start ? rgb+(start-1)*stride : NULL;
        for (unsigned step=0;step<width+n-1;step++) {
            uint32_t top=(above && step<width) ? rgb24(above+3*step) : 0;
            __m256i b=_mm256_blend_epi32(_mm256_permutevar8x32_epi32(a,previous),
                                _mm256_castsi128_si256(_mm_cvtsi32_si128((int)top)),1);
            __m256i predictor=_mm256_or_si256(_mm256_and_si256(is_sub,a),_mm256_and_si256(is_up,b));
            if (kinds & 8u) {
                __m256i avg=_mm256_sub_epi8(_mm256_avg_epu8(a,b),_mm256_and_si256(one,_mm256_xor_si256(a,b)));
                predictor=_mm256_or_si256(predictor,_mm256_and_si256(is_avg,avg));
            }
            if (kinds & 16u)
                predictor=_mm256_or_si256(predictor,_mm256_and_si256(is_paeth,paeth8(a,b,c)));
            __m256i *slot=(__m256i *)(buf+8*step);
            a=_mm256_add_epi8(predictor,_mm256_loadu_si256(slot));
            _mm256_storeu_si256(slot,a);
            c=b;
        }
        for (unsigned r=0;r<n;r++) {
            uint8_t *p=rgb+(start+r)*stride;
            for (unsigned x=0;x<width;x++) {
                uint32_t v=buf[(x+r)*8+r];
                p[3*x]=(uint8_t)v; p[3*x+1]=(uint8_t)(v>>8); p[3*x+2]=(uint8_t)(v>>16);
            }
        }
    }
    free(buf);
    return 1;
}
