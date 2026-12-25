#include <algorithm>
#include <cstdint>
#include <cublasLt.h>
#define TRY(x)                                                                                               \
  do {                                                                                                       \
    if ((x) != CUBLAS_STATUS_SUCCESS)                                                                        \
      return -__LINE__;                                                                                      \
  } while (0)
extern "C" int inspect_gemm(void *x, void *w, void *bias, void *y, void *workspace, void *stream, int m,
                            int k, int n, int transpose, int choice, int *report) {
  static cublasLtHandle_t handle = nullptr;
  if (!handle)
    TRY(cublasLtCreate(&handle));
  cublasLtMatmulDesc_t operation;
  cublasLtMatrixLayout_t a, b, d;
  cublasLtMatmulPreference_t pref;
  TRY(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t op = transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
  TRY(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
  if (bias) {
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    TRY(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
    TRY(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  TRY(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, transpose ? k : n, transpose ? n : k, transpose ? k : n));
  TRY(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
  TRY(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, n, m, n));
  TRY(cublasLtMatmulPreferenceCreate(&pref));
  uint64_t cap = 32u << 20;
  TRY(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap,
                                           sizeof(cap)));
  constexpr int limit = 24;
  cublasLtMatmulHeuristicResult_t candidates[limit];
  int count = 0;
  TRY(cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, d, d, pref, limit, candidates, &count));
  if (!count)
    return -1000;
  int select = choice < 0 ? 0 : choice % count;
  for (int i = 0; i < count; i++) {
    int parts = 0, algo = 0, red = 0;
    TRY(cublasLtMatmulAlgoConfigGetAttribute(&candidates[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo,
                                             sizeof(algo), nullptr));
    TRY(cublasLtMatmulAlgoConfigGetAttribute(&candidates[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &parts,
                                             sizeof(parts), nullptr));
    TRY(cublasLtMatmulAlgoConfigGetAttribute(&candidates[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red,
                                             sizeof(red), nullptr));
    report[3 * i] = algo;
    report[3 * i + 1] = parts;
    report[3 * i + 2] = red;
    if (choice == -1 && parts > 1 && select == 0)
      select = i;
  }
  if (choice < 0) {
    int ids[256], ids_count = 0;
    TRY(cublasLtMatmulAlgoGetIds(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                 CUDA_R_16BF, CUDA_R_16BF, 256, ids, &ids_count));
    auto pick = [&]() {
      for (int i = 0; i < ids_count + count; i++) {
        cublasLtMatmulAlgo_t candidate;
        if (i < count)
          candidate = candidates[i].algo;
        else if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                        CUDA_R_16BF, CUDA_R_16BF, ids[i - count], &candidate))
          continue;
        int parts = 2;
        int support = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&candidate, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &support,
                                              sizeof(support), nullptr) ||
            !support)
          continue;
        size_t bytes = 0;
        cublasLtMatmulAlgoCapGetAttribute(&candidate, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &bytes);
        int tiles[512] = {0};
        if (bytes > sizeof(tiles))
          continue;
        if (bytes)
          cublasLtMatmulAlgoCapGetAttribute(&candidate, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles),
                                            &bytes);
        for (int tile = -1; tile < int(bytes / sizeof(int)); tile++) {
          if (tile >= 0 && cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                                &tiles[tile], sizeof(int)))
            continue;
          for (int red : {4, 2, 1}) {
            if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &parts,
                                                     sizeof(parts)))
              continue;
            if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red,
                                                     sizeof(red)))
              continue;
            cublasLtMatmulHeuristicResult_t test;
            if (cublasLtMatmulAlgoCheck(handle, operation, a, b, d, d, &candidate, &test) !=
                    CUBLAS_STATUS_SUCCESS ||
                test.state || test.workspaceSize > std::min(cap, uint64_t(-choice) * 1024))
              continue;
            select = 0;
            candidates[0].algo = candidate;
            report[0] = i;
            report[1] = parts;
            report[2] = test.workspaceSize;
            return;
          }
        }
      }
    };
    pick();
  }
  float alpha = 1, beta = 0;
  TRY(cublasLtMatmul(handle, operation, &alpha, w, a, x, b, &beta, y, d, y, d, &candidates[select].algo,
                     workspace, cap, (cudaStream_t)stream));
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(d);
  cublasLtMatrixLayoutDestroy(a);
  cublasLtMatrixLayoutDestroy(b);
  cublasLtMatmulDescDestroy(operation);
  return count;
}
