/*
 * CPU-only build of the backend interface: reports zero CUDA devices so the
 * public API transparently runs the reference path.
 */
#include "vmx_cuda_backend.h"

#if !defined(VMXCUDA_WITH_CUDA)

namespace vmx {

std::unique_ptr<CudaBackend> createCudaBackend(Codec&, int, int, int) { return nullptr; }
int cudaDeviceCount() { return 0; }
void* cudaHostAllocate(size_t) { return nullptr; }
void cudaHostRelease(void*) {}

} // namespace vmx

#endif
