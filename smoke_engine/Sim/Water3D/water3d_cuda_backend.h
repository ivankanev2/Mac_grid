#pragma once

#include "../mac_water3d.h"

// Opaque CUDA backend state (defined in water3d_cuda_backend.cu).
struct MACWater3DCudaBackend;

#if SMOKE_ENABLE_CUDA
MACWater3DCudaBackend* water3dCreateCudaBackend();
void water3dDestroyCudaBackend(MACWater3DCudaBackend* backend);

// False once the backend has hit an unrecoverable device error, or when the
// current grid could not be allocated on the device.  The facade then runs
// the CPU implementation instead.
bool water3dCudaIsHealthy(const MACWater3DCudaBackend* backend);

// Uploads the host state for the sim's current grid.  Returns false (and
// leaves the host state untouched) when the device cannot hold the grid.
bool water3dCudaReset(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaSetParams(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaSetVoxelSolids(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaSetFaceOpenFractions(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaAddWaterSourceSphere(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                     const MACWater3D::Vec3& center, float radius,
                                     const MACWater3D::Vec3& velocity);
void water3dCudaAddAirSourceSphere(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                   const MACWater3D::Vec3& center, float radius,
                                   const MACWater3D::Vec3& velocity);
void water3dCudaAddParticlesDirect(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                   const std::vector<MACWater3D::Vec3>& positions,
                                   const std::vector<MACWater3D::Vec3>& velocities);
// Emitter particles: ready records (phase, APIC matrix) appended as they are.
void water3dCudaAddParticlesRaw(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                const std::vector<MACWater3D::Particle>& added, bool liquid);
// Solid changes: the host particle set (edited after a download) replaces the device's.
void water3dCudaReplaceParticles(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaStep(MACWater3DCudaBackend* backend, MACWater3D& sim);
// MACWater3D::setWaitHook: the hook runs while the card is waited for (set for the length of a step; null: none).
void water3dCudaSetWaitHook(MACWater3DCudaBackend* backend, void (*hook)(void*), void* user);
void water3dCudaDownloadHostAll(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaDownloadHostVolume(MACWater3DCudaBackend* backend, MACWater3D& sim);
void water3dCudaDownloadHostParticles(MACWater3DCudaBackend* backend, MACWater3D& sim);
// MACWater3D::lookOnlyState (2026-12-02): u, v, w, solid into the host arrays; live particles x y z phase u v w age into posVel
bool water3dCudaLookOnlyState(MACWater3DCudaBackend* backend, MACWater3D& sim, std::vector<float>& posVel);
void water3dCudaDownloadHostDebugField(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                      MACWater3D::DebugField field);
// CUDA-OpenGL interop for the viewer: writes the display raster (R16F 3D
// texture) and the solid mask (R8) straight into the given textures, no
// host round trip, and returns the inclusive bounds of the cells holding
// water as {minI, minJ, minK, maxI, maxJ, maxK} (maxI < minI = none).
// Must be called with the OpenGL context current.  False when interop is
// unavailable; the caller then uploads the host copy.
bool water3dCudaBlitVolumeToGL(MACWater3DCudaBackend* backend, MACWater3D& sim,
                               unsigned int volumeTex, unsigned int solidTex, int bounds[6]);
// Display only: MACWater3D::sparseDisplayParticles on the device (the liquid
// particles the display raster does not show).  -1 when it cannot answer.
int water3dCudaSparseParticles(MACWater3DCudaBackend* backend, MACWater3D& sim, float iso, const float* eye,
                               int cap, std::vector<float>& out);
// Display only: MACWater3D::inkDisplayParticles on the device (the inked liquid particles in a z range, x y z
// colour each).  -1 when it cannot answer.
int water3dCudaInkParticles(MACWater3DCudaBackend* backend, MACWater3D& sim, float zLo, float zHi, int cap,
                            std::vector<float>& out);
// Dye (2026-11-27, Water3D/water3d_cuda_dye.cuh): one dye step with the velocity this step kept; the field to the
// host (MACWater3D::dyeC); the dye inside and the value range, reduced on the card; the slab image for the display.
// False when it cannot answer (the caller then uses the host path).
// Plan step 30 (2026-12-02, water3d_cuda_levelset.cuh): the single-phase level set of the current particles (phi,
// curvature, gradient at the cell centres; its build time and its volume under the zero level).  false on failure.
bool water3dCudaLevelSetSnapshot(MACWater3DCudaBackend* backend, MACWater3D& sim, std::vector<float>* phi,
                                 std::vector<float>* kappa, std::vector<float>* grad, float* buildMs, double* volumeM3,
                                 std::vector<float>* rawPhi = nullptr);
bool water3dCudaDyeStep(MACWater3DCudaBackend* backend, MACWater3D& sim, float dt);
bool water3dCudaDyeDownload(MACWater3DCudaBackend* backend, MACWater3D& sim);
bool water3dCudaDyeTotals(MACWater3DCudaBackend* backend, MACWater3D& sim, double inside[3], float lo[3], float hi[3], float* sumHi);
bool water3dCudaDyeSlab(MACWater3DCudaBackend* backend, MACWater3D& sim, float zLo, float zHi, std::vector<float>& out);
// Tracer scheme (2026-11-28): the card's tracers to MACWater3D::dyeTr (when the backend changes or the host steps).
bool water3dCudaDyeTracersDownload(MACWater3DCudaBackend* backend, MACWater3D& sim);
// Display (2026-11-28): the counted dye into an OpenGL 3D texture (RGBA8, the dye grid's size): red, green, white
// x 127.5 and 255 where the cell is water (MACWater3D::dyeBlitToGL).  The OpenGL context must be current.  False
// without interop.  occupancy (optional): one byte per block of occBlock^3 dye cells, 255 where the block or a cell
// within two cells of it holds dye, dims[3] its size (x fastest): the viewer's ray-march passes over the other
// blocks in one stride.
bool water3dCudaDyeBlitToGL(MACWater3DCudaBackend* backend, MACWater3D& sim, unsigned int texture,
                            std::vector<unsigned char>* occupancy, int occBlock, int dims[3]);
#else
inline MACWater3DCudaBackend* water3dCreateCudaBackend() { return nullptr; }
inline void water3dDestroyCudaBackend(MACWater3DCudaBackend*) {}
inline bool water3dCudaIsHealthy(const MACWater3DCudaBackend*) { return false; }
inline bool water3dCudaReset(MACWater3DCudaBackend*, MACWater3D&) { return false; }
inline void water3dCudaSetParams(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaSetVoxelSolids(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaSetFaceOpenFractions(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaAddWaterSourceSphere(MACWater3DCudaBackend*, MACWater3D&,
                                            const MACWater3D::Vec3&, float,
                                            const MACWater3D::Vec3&) {}
inline void water3dCudaAddAirSourceSphere(MACWater3DCudaBackend*, MACWater3D&,
                                          const MACWater3D::Vec3&, float,
                                          const MACWater3D::Vec3&) {}
inline void water3dCudaAddParticlesDirect(MACWater3DCudaBackend*, MACWater3D&,
                                          const std::vector<MACWater3D::Vec3>&,
                                          const std::vector<MACWater3D::Vec3>&) {}
inline void water3dCudaAddParticlesRaw(MACWater3DCudaBackend*, MACWater3D&,
                                       const std::vector<MACWater3D::Particle>&, bool) {}
inline void water3dCudaReplaceParticles(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaStep(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaSetWaitHook(MACWater3DCudaBackend*, void (*)(void*), void*) {}
inline void water3dCudaDownloadHostAll(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaDownloadHostVolume(MACWater3DCudaBackend*, MACWater3D&) {}
inline void water3dCudaDownloadHostParticles(MACWater3DCudaBackend*, MACWater3D&) {}
inline bool water3dCudaLookOnlyState(MACWater3DCudaBackend*, MACWater3D&, std::vector<float>&) { return false; }
inline void water3dCudaDownloadHostDebugField(MACWater3DCudaBackend*, MACWater3D&,
                                              MACWater3D::DebugField) {}
inline bool water3dCudaBlitVolumeToGL(MACWater3DCudaBackend*, MACWater3D&, unsigned int, unsigned int, int*) { return false; }
inline int water3dCudaSparseParticles(MACWater3DCudaBackend*, MACWater3D&, float, const float*, int, std::vector<float>&) { return -1; }
inline int water3dCudaInkParticles(MACWater3DCudaBackend*, MACWater3D&, float, float, int, std::vector<float>&) { return -1; }
inline bool water3dCudaLevelSetSnapshot(MACWater3DCudaBackend*, MACWater3D&, std::vector<float>*, std::vector<float>*,
                                        std::vector<float>*, float*, double*, std::vector<float>* = nullptr) { return false; }
inline bool water3dCudaDyeStep(MACWater3DCudaBackend*, MACWater3D&, float) { return false; }
inline bool water3dCudaDyeDownload(MACWater3DCudaBackend*, MACWater3D&) { return false; }
inline bool water3dCudaDyeTotals(MACWater3DCudaBackend*, MACWater3D&, double*, float*, float*, float*) { return false; }
inline bool water3dCudaDyeSlab(MACWater3DCudaBackend*, MACWater3D&, float, float, std::vector<float>&) { return false; }
inline bool water3dCudaDyeTracersDownload(MACWater3DCudaBackend*, MACWater3D&) { return false; }
inline bool water3dCudaDyeBlitToGL(MACWater3DCudaBackend*, MACWater3D&, unsigned int, std::vector<unsigned char>*, int, int*) { return false; }
#endif
