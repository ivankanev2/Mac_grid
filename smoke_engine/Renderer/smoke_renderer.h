#pragma once
#include <vector>
#include <cstdint>

struct MAC2D;
struct MACWater;
struct MACSmoke3D;

struct SmokeRenderSettings {
    bool useColor = false;
    // When true the texture background is fully transparent (alpha=0) and
    // only smoke pixels carry alpha, so the image can be composited as an
    // overlay on top of another render (e.g. a 3D pipe mesh).
    bool transparentBackground = false;

    float alphaGamma   = 0.70f;
    float alphaScale   = 1.00f;
    float tempStrength = 0.75f;
    float ageGray      = 0.65f;
    float ageDarken    = 0.55f;
    float coreDark     = 0.75f;
    int   themeMode    = 0;
};

struct WaterRenderSettings {
    float alpha = 0.85f;
    int   themeMode = 0;
};

// A 3D water volume the simulation has already written into the renderer's
// textures (CUDA-OpenGL interop): the ray-marcher skips the host upload and
// takes the active bounds (inclusive cell indices) from here.
struct WaterVolumeExternal {
    bool hasData = false;
    int i0 = 0, j0 = 0, k0 = 0, i1 = 0, j1 = 0, k1 = 0;
};

struct OverlaySettings {
    bool showDiv  = false;
    bool showVort = false;
    float divScale  = 8.0f;
    float divAlpha  = 0.75f;
    float vortScale = 8.0f;
    float vortAlpha = 0.75f;
};

struct MACCoupledSim;

class SmokeRenderer {
public:
    SmokeRenderer(int w, int h);
    ~SmokeRenderer();

    void resize(int w, int h);

    void updateFromSim(const MAC2D& sim,
                       const SmokeRenderSettings& smoke,
                       const OverlaySettings& ov);

    void updateWaterFromSim(const MACWater& sim,
                            const WaterRenderSettings& water);
    
    void updateFromSim(const MACCoupledSim& sim,
                       const SmokeRenderSettings& smoke,
                       const OverlaySettings& ov);

    void updateWaterFromSim(const MACCoupledSim& sim,
                            const WaterRenderSettings& water);

    void updateSmokeFromSlice(const std::vector<float>& values,
                              const std::vector<uint8_t>& solid,
                              int width,
                              int height,
                              int fieldMode,
                              const SmokeRenderSettings& smoke);

    void updateSmokeFromVolume(const std::vector<float>& smokeValues,
                               const std::vector<float>& tempValues,
                               const std::vector<uint8_t>& solid,
                               int nx,
                               int ny,
                               int nz,
                               float yawDeg,
                               float pitchDeg,
                               float zoom,
                               float densityScale,
                               const SmokeRenderSettings& smoke);

    void updateWaterFromSlice(const std::vector<float>& values,
                              const std::vector<uint8_t>& solid,
                              int width,
                              int height,
                              const WaterRenderSettings& water);

    void updateWaterFromVolume(const std::vector<float>& values,
                               const std::vector<uint8_t>& solid,
                               int nx,
                               int ny,
                               int nz,
                               int viewMode,
                               float yawDeg,
                               float pitchDeg,
                               float zoom,
                               float densityScale,
                               float surfaceThreshold,
                               const WaterRenderSettings& water);

    // Device-side volume path: allocates the renderer's 3D textures for the
    // grid (R16F water, R8 solid) and hands back their ids so the simulation
    // can write them directly; then renders from them without any upload.
    // Both return false when the GPU ray-marcher is unavailable.
    bool prepareWaterVolumeTextures(int nx, int ny, int nz, unsigned int& volumeTex, unsigned int& solidTex);
    bool updateWaterFromDeviceVolume(int nx, int ny, int nz, int viewMode,
                                     float yawDeg, float pitchDeg, float zoom,
                                     float densityScale, float surfaceThreshold,
                                     const WaterRenderSettings& water,
                                     const WaterVolumeExternal& external);

    // SDF solids of the 3D water view (plan row 5, MACWater3D::solidNodePhi): the solids' signed
    // distance in metres at the grid nodes ((nx+1)(ny+1)(nz+1), negative inside), drawn as a translucent
    // surface; water inside it is hidden.  Uploaded when `version` or the grid changes; empty: none.
    // border > 0: the tank's solid border in cells (and whether the top is open); the solid is drawn inside the tank only
    void setWaterSolidSdf(const std::vector<float>& nodePhi, int nx, int ny, int nz, float dx, unsigned version,
                          int border = 0, bool openTop = false);

    unsigned int smokeTex() const { return m_smokeTex; }
    unsigned int divTex()   const { return m_divTex; }
    unsigned int vortTex()  const { return m_vortTex; }
    unsigned int waterTex() const { return m_waterTex; }
    int width() const { return m_w; }
    int height() const { return m_h; }

    // True when the last 3D water view was ray-marched on the GPU.
    bool waterVolumeOnGpu() const { return m_gpuWater.ok; }

private:
    int m_w = 0, m_h = 0;
    unsigned int m_smokeTex = 0;
    unsigned int m_divTex = 0;
    unsigned int m_vortTex = 0;
    unsigned int m_waterTex = 0;
    // Reused temporary RGBA buffer for CPU image generation paths.
    std::vector<uint8_t> m_rgbaScratch;

    // GPU ray-marcher for the 3D water view (Renderer/water_volume_gpu.cpp).
    // The CPU path in updateWaterFromVolume stays as the fallback.
    struct GpuWaterState {
        bool tried = false;
        bool ok = false;
        unsigned int program = 0;
        unsigned int vao = 0;
        unsigned int fbo = 0;
        unsigned int volumeTex = 0;
        unsigned int solidTex = 0;
        int nx = 0, ny = 0, nz = 0;
        int locResolution = -1, locBoxHalf = -1, locCam = -1, locYawPitch = -1;
        int locActiveMin = -1, locActiveMax = -1, locStep = -1, locIso = -1;
        int locSigmaScale = -1, locAlpha = -1, locMode = -1, locBgA = -1, locBgB = -1;
        int locVolume = -1, locSolid = -1;
        // SDF solids (setWaterSolidSdf): node distances in cells, R16F, linear.
        unsigned int sdfTex = 0;
        bool hasSdf = false;
        unsigned sdfVersion = 0;
        int sdfNx = 0, sdfNy = 0, sdfNz = 0;
        int sdfI0 = 0, sdfJ0 = 0, sdfK0 = 0, sdfI1 = -1, sdfJ1 = -1, sdfK1 = -1;   // cells the solids touch
        int locSdf = -1, locHasSdf = -1;
        int sdfBorder = 0;            // the tank's solid border in cells: SDF solids are drawn inside it only
        bool sdfOpenTop = false;
        int locSolidClipMin = -1, locSolidClipMax = -1;
    };
    GpuWaterState m_gpuWater;

    bool initGpuWaterRenderer();
    void destroyGpuWaterRenderer();
    bool ensureWaterVolumeTextures(int nx, int ny, int nz);
    bool renderWaterVolumeGpu(const std::vector<float>& values,
                              const std::vector<uint8_t>& solid,
                              int nx, int ny, int nz,
                              int viewMode,
                              float yawDeg, float pitchDeg, float zoom,
                              float densityScale, float surfaceThreshold,
                              const WaterRenderSettings& water,
                              const WaterVolumeExternal* external);

    unsigned int makeTexture(int w, int h);
    void uploadSmokeRGBA(const std::vector<float>& smoke,
                         const std::vector<float>& temp,
                         const std::vector<float>& age,
                         const std::vector<uint8_t>& solid,
                         const SmokeRenderSettings& s);
    void uploadWaterRGBA(const std::vector<float>& water,
                         const std::vector<uint8_t>& solid,
                         const WaterRenderSettings& w);
    void uploadDivOverlay(const std::vector<float>& div,
                          const std::vector<uint8_t>& solid,
                          float scale, float alpha);
    void uploadVortOverlay(const std::vector<float>& omega,
                           const std::vector<uint8_t>& solid,
                           float scale, float alpha);
};
