#include <iostream>
#include <vector>
#include <cfloat>

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

using namespace cv;
using std::vector;

static inline void cudaCheck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::cerr << msg << ": " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
}

// -------------------- MIN/MAX STAGE 1 (per-block) --------------------
__global__ void minmax_stage1(const float* d_Y,
                              float* d_blockMin,
                              float* d_blockMax,
                              int numRows, int numCols)
{
    extern __shared__ float s_Y[]; // size = 2 * blockSize floats
    float* sMin = s_Y;
    float* sMax = s_Y + (blockDim.x * blockDim.y);   // FIX: must be float*

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int blockSize = blockDim.x * blockDim.y;

    // Identity for invalid threads
    if (x < numCols && y < numRows) {
        int idx = y * numCols + x;
        float v = d_Y[idx];
        sMin[tid] = v;
        sMax[tid] = v;
    } else {
        sMin[tid] =  FLT_MAX;
        sMax[tid] = -FLT_MAX;
    }
    __syncthreads();

    // Reduce within block (assumes blockSize power-of-two, e.g., 32x32=1024)
    for (int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sMin[tid] = fminf(sMin[tid], sMin[tid + s]);
            sMax[tid] = fmaxf(sMax[tid], sMax[tid + s]); // FIX: fmaxf
        }
        __syncthreads();
    }

    if (tid == 0) {
        int b = blockIdx.y * gridDim.x + blockIdx.x;
        d_blockMin[b] = sMin[0];
        d_blockMax[b] = sMax[0];
    }
}

// -------------------- MIN/MAX STAGE 2 (reduce arrays) --------------------
__global__ void minmax_stage2(const float* d_inMin,
                              const float* d_inMax,
                              float* d_outMin,
                              float* d_outMax,
                              int n)
{
    extern __shared__ float sdata[]; // size = 2 * blockDim.x floats
    float* sMin = sdata;
    float* sMax = sdata + blockDim.x;

    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    float mn = (i < n) ? d_inMin[i] :  FLT_MAX;
    float mx = (i < n) ? d_inMax[i] : -FLT_MAX;

    sMin[tid] = mn;
    sMax[tid] = mx;

    __syncthreads(); // FIX: typo was __synthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sMin[tid] = fminf(sMin[tid], sMin[tid + s]);
            sMax[tid] = fmaxf(sMax[tid], sMax[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_outMin[blockIdx.x] = sMin[0]; // FIX: was sMin[1]
        d_outMax[blockIdx.x] = sMax[0];
    }
}

// -------------------- HISTOGRAM --------------------
__global__ void lumHistogram(unsigned int* d_bins,
                             const float* d_lums,
                             float lumMin,
                             float lumRange,
                             int numBins,
                             int numPixels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPixels) return;

    float v = d_lums[idx];
    float norm = (v - lumMin) / lumRange;

    int bin = (int)(norm * numBins);
    if (bin < 0) bin = 0;
    if (bin >= numBins) bin = numBins - 1;

    atomicAdd(&d_bins[bin], 1);
}

// -------------------- BLELLOCH EXCLUSIVE SCAN --------------------
__global__ void cdf_blelloch_exclusive(const unsigned int* d_bins,
                                       unsigned int* d_cdf,
                                       int numBins)
{
    extern __shared__ unsigned int s[]; // FIX: type must be provided
    int tid = threadIdx.x;

    if (tid < numBins) s[tid] = d_bins[tid];
    __syncthreads();

    // Upsweep
    for (int d = 1; d < numBins; d <<= 1) {
        int idx = (tid + 1) * (2 * d) - 1;
        if (idx < numBins) {
            s[idx] += s[idx - d];
        }
        __syncthreads();
    }

    // Root to identity
    if (tid == 0) s[numBins - 1] = 0;
    __syncthreads();

    // Downsweep (use signed d to avoid unsigned underflow)
    for (int d = numBins >> 1; d >= 1; d >>= 1) {
        int idx = (tid + 1) * (2 * d) - 1;
        if (idx < numBins) {
            unsigned int t = s[idx - d];
            s[idx - d] = s[idx];
            s[idx] += t;
        }
        __syncthreads();
    }

    if (tid < numBins) d_cdf[tid] = s[tid];
}

// -------------------- TONE MAP --------------------
__global__ void toneMapY(const float* d_logY,
                         unsigned char* d_Y_out,          // 8-bit Y output
                         const unsigned int* d_cdf,
                         float lumMin,
                         float lumRange,
                         int numBins,
                         int numPixels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPixels) return;

    float v = d_logY[idx];
    float norm = (v - lumMin) / lumRange;     // ideally in [0,1]

    int bin = (int)(norm * numBins);
    if (bin < 0) bin = 0;
    if (bin >= numBins) bin = numBins - 1;

    // Exclusive CDF gives #pixels strictly below this bin
    float y_tm = (float)d_cdf[bin] / (float)numPixels; // in [0,1)

    int y8 = (int)(y_tm * 255.0f + 0.5f);
    if (y8 < 0) y8 = 0;
    if (y8 > 255) y8 = 255;

    d_Y_out[idx] = (unsigned char)y8;
}

// -------------------- HOST: compute min/max --------------------
void compute_minmax_cuda(const float* d_Y, int numRows, int numCols, float& hMin, float& hMax) {
    constexpr int BW = 32; // 32x32 = 1024 threads, power-of-two
    dim3 block(BW, BW);
    dim3 grid((numCols + BW - 1) / BW, (numRows + BW - 1) / BW);

    int numBlocks = grid.x * grid.y;

    float *d_blockMin = nullptr, *d_blockMax = nullptr;
    cudaCheck(cudaMalloc(&d_blockMin, numBlocks * sizeof(float)), "cudaMalloc d_blockMin");
    cudaCheck(cudaMalloc(&d_blockMax, numBlocks * sizeof(float)), "cudaMalloc d_blockMax");

    size_t shmem1 = 2 * (block.x * block.y) * sizeof(float);
    minmax_stage1<<<grid, block, shmem1>>>(d_Y, d_blockMin, d_blockMax, numRows, numCols);
    cudaCheck(cudaGetLastError(), "minmax_stage1 launch");

    // Stage-2 iterative reduction
    int n = numBlocks;

    float* d_inMin = d_blockMin; // FIX: initialize to stage1 outputs
    float* d_inMax = d_blockMax;

    float *d_outMin = nullptr, *d_outMax = nullptr;

    constexpr int REDUCE_BLOCK = 256; // power-of-two
    while (n > 1) {
        int outN = (n + REDUCE_BLOCK - 1) / REDUCE_BLOCK;

        cudaCheck(cudaMalloc(&d_outMin, outN * sizeof(float)), "cudaMalloc d_outMin");
        cudaCheck(cudaMalloc(&d_outMax, outN * sizeof(float)), "cudaMalloc d_outMax");

        size_t shmem2 = 2 * REDUCE_BLOCK * sizeof(float);
        minmax_stage2<<<outN, REDUCE_BLOCK, shmem2>>>(d_inMin, d_inMax, d_outMin, d_outMax, n);
        cudaCheck(cudaGetLastError(), "minmax_stage2 launch");

        if (d_inMin != d_blockMin) cudaCheck(cudaFree(d_inMin), "cudaFree d_inMin");
        if (d_inMax != d_blockMax) cudaCheck(cudaFree(d_inMax), "cudaFree d_inMax");

        d_inMin = d_outMin;
        d_inMax = d_outMax;
        d_outMin = d_outMax = nullptr;
        n = outN;
    }

    cudaCheck(cudaMemcpy(&hMin, d_inMin, sizeof(float), cudaMemcpyDeviceToHost), "Memcpy hMin");
    cudaCheck(cudaMemcpy(&hMax, d_inMax, sizeof(float), cudaMemcpyDeviceToHost), "Memcpy hMax");

    if (d_inMin != d_blockMin) cudaCheck(cudaFree(d_inMin), "cudaFree final d_inMin");
    if (d_inMax != d_blockMax) cudaCheck(cudaFree(d_inMax), "cudaFree final d_inMax");
    cudaCheck(cudaFree(d_blockMin), "cudaFree d_blockMin");
    cudaCheck(cudaFree(d_blockMax), "cudaFree d_blockMax");
}

int main() {
    Mat bgr = imread("memorial_raw_large.png", IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Failed to read image.\n";
        return 1;
    }

    Mat ycrcb;
    cvtColor(bgr, ycrcb, COLOR_BGR2YCrCb);

    vector<Mat> ch(3);
    split(ycrcb, ch);

    Mat Y = ch[0];

    Mat Yf;
    Y.convertTo(Yf, CV_32F, 1.0 / 255.0);

    constexpr float epsilon = 1e-6f;
    Yf = Yf + epsilon;

    Mat Ylog;
    log(Yf, Ylog);

    int width  = Ylog.cols;
    int height = Ylog.rows;
    int numPixels = width * height;

    // Ensure contiguous before copying
    if (!Ylog.isContinuous()) Ylog = Ylog.clone();

    float* d_Ylog = nullptr;
    cudaCheck(cudaMalloc(&d_Ylog, numPixels * sizeof(float)), "cudaMalloc d_Ylog");
    cudaCheck(cudaMemcpy(d_Ylog, Ylog.ptr<float>(), numPixels * sizeof(float), cudaMemcpyHostToDevice),
              "cudaMemcpy Ylog -> d_Ylog");

    float hMin = 0.f, hMax = 0.f;
    compute_minmax_cuda(d_Ylog, height, width, hMin, hMax);
    float hRange = hMax - hMin;

    // Histogram
    constexpr int numBins = 1024; // FIX: power-of-two
    unsigned int* d_bins = nullptr;
    cudaCheck(cudaMalloc(&d_bins, numBins * sizeof(unsigned int)), "cudaMalloc d_bins");
    cudaCheck(cudaMemset(d_bins, 0, numBins * sizeof(unsigned int)), "cudaMemset d_bins");

    int threads = 256;
    int blocks  = (numPixels + threads - 1) / threads;
    lumHistogram<<<blocks, threads>>>(d_bins, d_Ylog, hMin, hRange, numBins, numPixels);
    cudaCheck(cudaGetLastError(), "lumHistogram launch");

    // CDF (exclusive scan)
    unsigned int* d_cdf = nullptr;
    cudaCheck(cudaMalloc(&d_cdf, numBins * sizeof(unsigned int)), "cudaMalloc d_cdf");

    size_t shmem = numBins * sizeof(unsigned int);
    // 1 block, threads >= numBins
    cdf_blelloch_exclusive<<<1, numBins, shmem>>>(d_bins, d_cdf, numBins);
    cudaCheck(cudaGetLastError(), "cdf scan launch");

    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy back
    vector<unsigned int> h_cdf(numBins);
    cudaCheck(cudaMemcpy(h_cdf.data(), d_cdf, numBins * sizeof(unsigned int), cudaMemcpyDeviceToHost),
              "Memcpy d_cdf -> h_cdf");

    // --- Build final tone-mapped image ---
    // We keep Cr/Cb from the original YCrCb image, but replace Y with tone-mapped Y.

    Mat ycrcb = ycrcb_image;              // from your earlier cvtColor
    if (!ycrcb.isContinuous()) ycrcb = ycrcb.clone();

    int numPixels = width * height;

    // Allocate output Y channel on GPU (8-bit)
    unsigned char* d_Y_tm = nullptr;
    cudaCheck(cudaMalloc(&d_Y_tm, numPixels * sizeof(unsigned char)), "cudaMalloc d_Y_tm");

    // Launch tone-mapping kernel
    int threads = 256;
    int blocks  = (numPixels + threads - 1) / threads;
    toneMapY<<<blocks, threads>>>(d_Ylog, d_Y_tm, d_cdf, hMin, hRange, numBins, numPixels);
    cudaCheck(cudaGetLastError(), "toneMapY launch");
    cudaCheck(cudaDeviceSynchronize(), "toneMapY sync");

    // Copy tone-mapped Y back to host
    Mat Y_tm(height, width, CV_8U);
    cudaCheck(cudaMemcpy(Y_tm.data, d_Y_tm, numPixels * sizeof(unsigned char),
                         cudaMemcpyDeviceToHost),
              "Memcpy d_Y_tm -> Y_tm");

    // Replace Y channel in YCrCb and convert back to BGR
    vector<Mat> ch(3);
    split(ycrcb, ch);
    ch[0] = Y_tm;               // replace brightness channel
    Mat ycrcb_tm;
    merge(ch, ycrcb_tm);

    Mat bgr_tm;
    cvtColor(ycrcb_tm, bgr_tm, COLOR_YCrCb2BGR);

    // Save result
    imwrite("tone_mapped.png", bgr_tm);

    // Cleanup
    cudaCheck(cudaFree(d_Y_tm), "cudaFree d_Y_tm");
    cudaCheck(cudaFree(d_bins), "cudaFree d_bins");
    cudaCheck(cudaFree(d_cdf), "cudaFree d_cdf");
    cudaCheck(cudaFree(d_Ylog), "cudaFree d_Ylog");

    std::cout << "min=" << hMin << " max=" << hMax << " range=" << hRange << "\n";
    std::cout << "cdf[0]=" << h_cdf[0] << " cdf[last]=" << h_cdf[numBins - 1] << "\n";
    return 0;
}