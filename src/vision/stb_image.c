// Same decoder as llama.cpp's tools/mtmd/mtmd-helper.cpp (MIT).
#include <stddef.h>
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
// In decode.rs: malloc, realloc and free that stop at a budget per image (#1503).
void *legion_stb_malloc(size_t size);
void *legion_stb_realloc(void *ptr, size_t size);
void legion_stb_free(void *ptr);
#define STBI_MALLOC(size) legion_stb_malloc(size)
#define STBI_REALLOC(ptr, size) legion_stb_realloc(ptr, size)
#define STBI_FREE(ptr) legion_stb_free(ptr)
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
