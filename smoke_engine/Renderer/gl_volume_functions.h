#pragma once

// Minimal OpenGL 3.2 entry-point loader for the GPU volume renderer.
//
// The rest of SmokeRenderer only uses OpenGL 1.1 calls, which every platform
// exports directly.  The ray-marching path needs shaders, VAOs, framebuffers
// and 3D textures; those are fetched from the live context through GLFW so
// the same code works on Linux, macOS and Windows without a loader library.
// Every function is called through the `gl3` table below.

#include <cstddef>
#include <cstdint>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace smoke_gl3 {

typedef unsigned int GLenum_t;
typedef unsigned int GLuint_t;
typedef int GLint_t;
typedef int GLsizei_t;
typedef float GLfloat_t;
typedef char GLchar_t;
typedef unsigned char GLboolean_t;
typedef std::ptrdiff_t GLsizeiptr_t;

constexpr GLenum_t FRAGMENT_SHADER = 0x8B30;
constexpr GLenum_t VERTEX_SHADER = 0x8B31;
constexpr GLenum_t COMPILE_STATUS = 0x8B81;
constexpr GLenum_t LINK_STATUS = 0x8B82;
constexpr GLenum_t ARRAY_BUFFER = 0x8892;
constexpr GLenum_t STATIC_DRAW = 0x88E4;
constexpr GLenum_t FRAMEBUFFER = 0x8D40;
constexpr GLenum_t COLOR_ATTACHMENT0 = 0x8CE0;
constexpr GLenum_t FRAMEBUFFER_COMPLETE = 0x8CD5;
constexpr GLenum_t TEXTURE_3D = 0x806F;
constexpr GLenum_t TEXTURE_WRAP_R = 0x8072;
constexpr GLenum_t TEXTURE0 = 0x84C0;
constexpr GLenum_t R16F = 0x822D;
constexpr GLenum_t R8 = 0x8229;
constexpr GLenum_t RED = 0x1903;
constexpr GLenum_t FLOAT_ = 0x1406;
constexpr GLenum_t UNSIGNED_BYTE_ = 0x1401;
constexpr GLenum_t FRAMEBUFFER_BINDING = 0x8CA6;

struct Functions {
    GLuint_t (*CreateShader)(GLenum_t) = nullptr;
    void (*ShaderSource)(GLuint_t, GLsizei_t, const GLchar_t* const*, const GLint_t*) = nullptr;
    void (*CompileShader)(GLuint_t) = nullptr;
    void (*GetShaderiv)(GLuint_t, GLenum_t, GLint_t*) = nullptr;
    void (*GetShaderInfoLog)(GLuint_t, GLsizei_t, GLsizei_t*, GLchar_t*) = nullptr;
    void (*DeleteShader)(GLuint_t) = nullptr;
    GLuint_t (*CreateProgram)() = nullptr;
    void (*AttachShader)(GLuint_t, GLuint_t) = nullptr;
    void (*LinkProgram)(GLuint_t) = nullptr;
    void (*GetProgramiv)(GLuint_t, GLenum_t, GLint_t*) = nullptr;
    void (*GetProgramInfoLog)(GLuint_t, GLsizei_t, GLsizei_t*, GLchar_t*) = nullptr;
    void (*DeleteProgram)(GLuint_t) = nullptr;
    void (*UseProgram)(GLuint_t) = nullptr;
    GLint_t (*GetUniformLocation)(GLuint_t, const GLchar_t*) = nullptr;
    void (*Uniform1i)(GLint_t, GLint_t) = nullptr;
    void (*Uniform1f)(GLint_t, GLfloat_t) = nullptr;
    void (*Uniform2f)(GLint_t, GLfloat_t, GLfloat_t) = nullptr;
    void (*Uniform3f)(GLint_t, GLfloat_t, GLfloat_t, GLfloat_t) = nullptr;
    void (*Uniform3i)(GLint_t, GLint_t, GLint_t, GLint_t) = nullptr;
    void (*GenVertexArrays)(GLsizei_t, GLuint_t*) = nullptr;
    void (*BindVertexArray)(GLuint_t) = nullptr;
    void (*DeleteVertexArrays)(GLsizei_t, const GLuint_t*) = nullptr;
    void (*GenBuffers)(GLsizei_t, GLuint_t*) = nullptr;
    void (*BindBuffer)(GLenum_t, GLuint_t) = nullptr;
    void (*BufferData)(GLenum_t, GLsizeiptr_t, const void*, GLenum_t) = nullptr;
    void (*DeleteBuffers)(GLsizei_t, const GLuint_t*) = nullptr;
    void (*VertexAttribPointer)(GLuint_t, GLint_t, GLenum_t, GLboolean_t, GLsizei_t, const void*) = nullptr;
    void (*EnableVertexAttribArray)(GLuint_t) = nullptr;
    void (*GenFramebuffers)(GLsizei_t, GLuint_t*) = nullptr;
    void (*BindFramebuffer)(GLenum_t, GLuint_t) = nullptr;
    void (*FramebufferTexture2D)(GLenum_t, GLenum_t, GLenum_t, GLuint_t, GLint_t) = nullptr;
    GLenum_t (*CheckFramebufferStatus)(GLenum_t) = nullptr;
    void (*DeleteFramebuffers)(GLsizei_t, const GLuint_t*) = nullptr;
    void (*TexImage3D)(GLenum_t, GLint_t, GLint_t, GLsizei_t, GLsizei_t, GLsizei_t, GLint_t, GLenum_t, GLenum_t, const void*) = nullptr;
    void (*TexSubImage3D)(GLenum_t, GLint_t, GLint_t, GLint_t, GLint_t, GLsizei_t, GLsizei_t, GLsizei_t, GLenum_t, GLenum_t, const void*) = nullptr;
    void (*ActiveTexture)(GLenum_t) = nullptr;

    bool loaded = false;
    bool failed = false;
    const char* missing = nullptr;
};

inline Functions& table() {
    static Functions fns;
    return fns;
}

template <typename T>
inline bool loadOne(T& dst, const char* name) {
    dst = reinterpret_cast<T>(glfwGetProcAddress(name));
    if (dst == nullptr) {
        if (table().missing == nullptr) table().missing = name;
        return false;
    }
    return true;
}

// Returns true when every entry point is available in the current context.
inline bool ensureLoaded() {
    Functions& f = table();
    if (f.loaded) return true;
    if (f.failed) return false;
    bool ok = true;
    ok = loadOne(f.CreateShader, "glCreateShader") && ok;
    ok = loadOne(f.ShaderSource, "glShaderSource") && ok;
    ok = loadOne(f.CompileShader, "glCompileShader") && ok;
    ok = loadOne(f.GetShaderiv, "glGetShaderiv") && ok;
    ok = loadOne(f.GetShaderInfoLog, "glGetShaderInfoLog") && ok;
    ok = loadOne(f.DeleteShader, "glDeleteShader") && ok;
    ok = loadOne(f.CreateProgram, "glCreateProgram") && ok;
    ok = loadOne(f.AttachShader, "glAttachShader") && ok;
    ok = loadOne(f.LinkProgram, "glLinkProgram") && ok;
    ok = loadOne(f.GetProgramiv, "glGetProgramiv") && ok;
    ok = loadOne(f.GetProgramInfoLog, "glGetProgramInfoLog") && ok;
    ok = loadOne(f.DeleteProgram, "glDeleteProgram") && ok;
    ok = loadOne(f.UseProgram, "glUseProgram") && ok;
    ok = loadOne(f.GetUniformLocation, "glGetUniformLocation") && ok;
    ok = loadOne(f.Uniform1i, "glUniform1i") && ok;
    ok = loadOne(f.Uniform1f, "glUniform1f") && ok;
    ok = loadOne(f.Uniform2f, "glUniform2f") && ok;
    ok = loadOne(f.Uniform3f, "glUniform3f") && ok;
    ok = loadOne(f.Uniform3i, "glUniform3i") && ok;
    ok = loadOne(f.GenVertexArrays, "glGenVertexArrays") && ok;
    ok = loadOne(f.BindVertexArray, "glBindVertexArray") && ok;
    ok = loadOne(f.DeleteVertexArrays, "glDeleteVertexArrays") && ok;
    ok = loadOne(f.GenBuffers, "glGenBuffers") && ok;
    ok = loadOne(f.BindBuffer, "glBindBuffer") && ok;
    ok = loadOne(f.BufferData, "glBufferData") && ok;
    ok = loadOne(f.DeleteBuffers, "glDeleteBuffers") && ok;
    ok = loadOne(f.VertexAttribPointer, "glVertexAttribPointer") && ok;
    ok = loadOne(f.EnableVertexAttribArray, "glEnableVertexAttribArray") && ok;
    ok = loadOne(f.GenFramebuffers, "glGenFramebuffers") && ok;
    ok = loadOne(f.BindFramebuffer, "glBindFramebuffer") && ok;
    ok = loadOne(f.FramebufferTexture2D, "glFramebufferTexture2D") && ok;
    ok = loadOne(f.CheckFramebufferStatus, "glCheckFramebufferStatus") && ok;
    ok = loadOne(f.DeleteFramebuffers, "glDeleteFramebuffers") && ok;
    ok = loadOne(f.TexImage3D, "glTexImage3D") && ok;
    ok = loadOne(f.TexSubImage3D, "glTexSubImage3D") && ok;
    ok = loadOne(f.ActiveTexture, "glActiveTexture") && ok;
    f.loaded = ok;
    f.failed = !ok;
    return ok;
}

}  // namespace smoke_gl3
