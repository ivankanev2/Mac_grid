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

// The Water 3D channel's dye and solids as a volume (2026-11-28, Renderer/dye_volume_gpu.cpp): one view of it.
struct DyeVolumeView {
    int nx = 0, ny = 0, nz = 0;      // the water grid's cells (walls included)
    int border = 0;                  // wall cells on every side (the tank's interior is what is drawn)
    bool openTop = false;
    bool hasDye = false;             // the dye texture holds a field (else only the solids are drawn)
    float yawDeg = 0.0f, pitchDeg = 0.0f, zoom = 1.0f;
    // slab: only the part of the depth between slabLo and slabHi is drawn (fractions of the grid's depth, 0..1),
    // the solids cut at its faces: a slice, like a light sheet
    bool slab = false;
    float slabLo = 0.0f, slabHi = 1.0f;
    // opacity: of a slab full of dye (slab), or of `opacityLength` metres of full dye along the line of sight
    float opacity = 0.7f;
    float opacityLength = 0.01f;     // m
    float boxLength = 1.0f;          // m, the grid's longest side
    bool shade = true;               // the dye lit from above (volume only)
    bool dark = true;                // dark theme
    float colour[3][3] = {{0.92f, 0.19f, 0.16f}, {0.25f, 0.85f, 0.35f}, {1.0f, 0.96f, 0.81f}};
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
    // The Water 3D channel's dye picture (2026-11-27): uploads an RGBA8 image of w x h (rows top first) into its own
    // texture, created or resized as needed, linear filtering; returns the texture id (0 when nothing was given).
    unsigned int uploadDyeImage(const std::vector<uint8_t>& rgba, int w, int h);
    // The dye as a volume (2026-11-28, Renderer/dye_volume_gpu.cpp).  prepareDyeVolumeTexture: the 3D texture of the
    // dye grid's size (RGBA8: the three colours x 0.5 and 1 where the cell is water, MACWater3D::dyeBlitToGL writes
    // it on the card); 0 when the GPU pass is not available.  uploadDyeVolume: the same from a host copy
    // (MACWater3D::dyeDisplayVolume).  renderDyeVolume: marches the dye and the SDF solids (setWaterSolidSdf) into
    // dyeViewTex(), a picture of the view's size with an alpha channel to draw over the water image; false when
    // the pass is not available (the caller then draws the flat picture of 2026-11-27).
    unsigned int prepareDyeVolumeTexture(int fx, int fy, int fz);
    bool uploadDyeVolume(const std::vector<unsigned char>& rgba, int fx, int fy, int fz);
    // uploadDyeOccupancy: one byte per block of blockCells^3 dye cells, 255 where the block (or a cell within two
    // cells of it) holds dye (MACWater3D::dyeBlitToGL): the march passes over the other blocks in whole steps, which
    // gives the same picture for a fraction of the work where most of the tank is clear water.  An empty vector
    // (or uploadDyeVolume, which does not know it) switches it off.
    void uploadDyeOccupancy(const std::vector<unsigned char>& occ, int ox, int oy, int oz, int blockCells);
    bool renderDyeVolume(const DyeVolumeView& view);
    // Ink points over the dye picture (2026-11-28): the inked particles as discs, drawn on the graphics card by
    // renderDyeVolume with the picture's own camera; a point with a drawn solid between it and the camera is left
    // out.  xyzc: x, y, z in grid metres and the colour (0 red, 1 green) per point, gridSize the grid's extent in
    // metres, radiusPx the disc's radius (from 2.2 px a dark rim of 1 px is added, as the points drawn by the
    // panel).  count 0 removes them.  False when the pass is not available (the panel then draws the points itself).
    bool setDyeViewInk(const float* xyzc, int count, const float gridSize[3], float radiusPx);
    unsigned dyeViewInkVersion() const { return m_gpuDye.inkVersion; }
    unsigned int dyeViewTex() const { return m_gpuDye.viewTex; }
    // VIZIOR_GPU_TIMING=1 (checks): the graphics card's time for the last water and dye pictures, in ms, measured
    // by waiting for the card before and after the pass (which itself costs time: off otherwise, and then 0).
    float lastWaterGpuMs() const { return m_lastWaterGpuMs; }
    float lastDyeGpuMs() const { return m_lastDyeGpuMs; }
    // The water's own ray-marcher leaves the SDF solids out (they are drawn by renderDyeVolume instead).
    void setWaterSolidsHidden(bool hidden) { m_waterSolidsHidden = hidden; }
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
    unsigned int m_dyeTex = 0;
    int m_dyeW = 0, m_dyeH = 0;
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
        int locSolidAlpha = -1;
    };
    GpuWaterState m_gpuWater;
    bool m_waterSolidsHidden = false;

    // GPU ray-marcher for the channel's dye and solids (Renderer/dye_volume_gpu.cpp).
    struct GpuDyeState {
        bool tried = false;
        bool ok = false;
        unsigned int program = 0, vao = 0, fbo = 0;
        unsigned int dyeTex = 0;         // RGBA8 3D, the dye grid
        int fx = 0, fy = 0, fz = 0;
        unsigned int viewTex = 0;        // RGBA8 2D, the view
        int viewW = 0, viewH = 0;
        int locResolution = -1, locBoxHalf = -1, locCam = -1, locYawPitch = -1, locClipMin = -1, locClipMax = -1;
        int locGridCells = -1, locStep = -1, locSigma = -1, locColour[3] = {-1, -1, -1}, locMode = -1;
        int locHasSdf = -1, locDark = -1, locDye = -1, locSdf = -1;
        // ink points drawn over the picture (setDyeViewInk)
        unsigned int inkProgram = 0, inkVao = 0, inkVbo = 0;
        bool inkTried = false, inkOk = false;
        int inkCount = 0;
        float inkInv[3] = {1.0f, 1.0f, 1.0f};
        float inkPx = 1.5f;
        unsigned inkVersion = 0;
        int locInkInv = -1, locInkBoxHalf = -1, locInkCam = -1, locInkYawPitch = -1, locInkRes = -1, locInkClipMin = -1, locInkClipMax = -1;
        int locInkCells = -1, locInkHasSdf = -1, locInkSdf = -1, locInkSize = -1, locInkRim = -1;
        unsigned int occTex = 0;         // R8 3D: which blocks of the dye grid hold dye (uploadDyeOccupancy)
        int ox = 0, oy = 0, oz = 0, occBlock = 0;   // its size and the dye cells per block; occBlock 0: none
        int locOcc = -1, locOccBlock = -1;
    };
    GpuDyeState m_gpuDye;
    float m_lastWaterGpuMs = 0.0f, m_lastDyeGpuMs = 0.0f;
    bool initGpuDyeRenderer();
    void destroyGpuDyeRenderer();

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
