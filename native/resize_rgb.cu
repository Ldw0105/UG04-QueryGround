// Four crop-and-resize views. The two passes use 22-bit bilinear weights
// and round to an 8-bit sample between axes, as in Pillow's RGB resampler.
extern "C" __global__ void horizontal(
    const unsigned char *rgb, unsigned char *rows, const int *start,
    const int *weights, int w, int h, int side, int stride) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int view = blockIdx.z;
    if (column >= 3 * side || row >= h) return;
    const int x = column / 3;
    const int c = column % 3;
    const int index = view * side + x;
    const int *coef = weights + index * stride;
    const int taps = start[2 * index + 1];
    const int first = start[2 * index];
    const unsigned char *source = rgb + (row * w + first) * 3 + c;
    int sum = 1 << 21;
    for (int k = 0; k < taps; ++k) sum += coef[k] * source[3 * k];
    rows[(view * h + row) * (3 * side) + column] = sum >> 22;
}

extern "C" __global__ void vertical(
    const unsigned char *rows, unsigned char *views, const int *start,
    const int *weights, int h, int side, int stride) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int view = blockIdx.z;
    if (column >= 3 * side || y >= side) return;
    const int index = view * side + y;
    const int *coef = weights + index * stride;
    const int taps = start[2 * index + 1];
    const int first = start[2 * index];
    const unsigned char *source = rows + (view * h + first) * (3 * side) + column;
    int sum = 1 << 21;
    for (int k = 0; k < taps; ++k) sum += coef[k] * source[k * 3 * side];
    views[(view * side + y) * (3 * side) + column] = sum >> 22;
}
